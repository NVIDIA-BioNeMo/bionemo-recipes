# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Apache2
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trace the checkpoint's actual template through DNA scatter, option scoring and adapter reload."""

import os
from dataclasses import replace
from pathlib import Path

import pytest
import torch

# The shared causal examples image predates Decision. The dedicated image must have it.
if "DECISION_BASE" not in os.environ:
    pytest.importorskip("nemo_automodel.components.models.nemotron_decision")

from decision_genomics import DNA_TOKEN_ID, DNAPrompt, prepare_dna_prompt, score_options
from nemo_automodel.components.models.nemotron_decision import DecisionContract, prepare_question
from train_dna import QUESTION, encode_dna, load_model, tokenizer_checksums, train
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from bionemo_stitch.projector.artifact import load_projector_artifact, save_projector_artifact

Template = tuple[PreTrainedTokenizerBase, DecisionContract]


@pytest.fixture(scope="module")
def base() -> Path:
    """Use the pinned tokenizer and contract for CPU checks and the same donor for the GPU tests."""
    if "DECISION_BASE" not in os.environ:
        pytest.skip("mount the pinned checkpoint as DECISION_BASE")
    return Path(os.environ["DECISION_BASE"])


@pytest.fixture(scope="module")
def template(base: Path) -> Template:
    """Resolve the two checkpoint files that determine prompt and option order."""
    return AutoTokenizer.from_pretrained(base), DecisionContract.from_pretrained(base)


@pytest.fixture
def prompts(template: Template) -> list[DNAPrompt]:
    """Different lengths put the two answer masks in different batch columns."""
    return [prepare_dna_prompt(*template, QUESTION, encode_dna(seq)[0], 100) for seq in ("TAA", "GCGCG")]


def test_only_the_state_slot_changes(template: Template) -> None:
    """A literal zero in the question must survive and the answer mask must occur once."""
    tokenizer, contract = template
    question = dict(QUESTION, instructions="Which pair occurs more than 0 times?")
    text = prepare_question(tokenizer, contract, {"DNA": 0}, "dna", question, mask_token_id=100)
    prompt = prepare_dna_prompt(tokenizer, contract, question, torch.eye(4), 100)
    (zero,) = tokenizer.encode("0", add_special_tokens=False)
    slot = text.input_ids[: text.state_length].index(zero)
    assert text.input_ids.count(zero) == 2
    assert prompt.input_ids.tolist() == [
        *text.input_ids[:slot],
        *([DNA_TOKEN_ID] * 4),
        *text.input_ids[slot + 1 :],
        100,
    ]
    assert prompt.code_token_ids == text.code_token_ids
    assert prompt.labels == text.labels == ("GC", "AT")


def test_span_limits_include_the_mask(template: Template) -> None:
    """A missing feature, wrong readout or one extra position must fail before inference."""
    tokenizer, contract = template
    with pytest.raises(ValueError, match="nonempty"):
        prepare_dna_prompt(*template, QUESTION, torch.empty(0, 4), 100)
    with pytest.raises(ValueError, match="readout_token_id"):
        prepare_dna_prompt(*template, QUESTION, torch.eye(4), 101)
    length = len(prepare_dna_prompt(*template, QUESTION, torch.eye(4), 100).input_ids)
    bounded = replace(contract, max_input_tokens=length)
    prepare_dna_prompt(tokenizer, bounded, QUESTION, torch.eye(4), 100)
    with pytest.raises(ValueError, match="context"):
        prepare_dna_prompt(tokenizer, bounded, QUESTION, torch.ones(5, 4), 100)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the 8B model needs one GPU")
@torch.no_grad()
def test_padded_scores_match_the_native_head(base: Path, prompts: list[DNAPrompt]) -> None:
    """Compare padded scores with manual DNA insertion and the full head on each unpadded sequence."""
    model = load_model(base, lora=False).eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for prompt, scores in zip(prompts, score_options(model, prompts), strict=True):
            ids = prompt.input_ids[None].to(model.device)
            embeddings = model.get_input_embeddings()(ids)
            dna = model.mm_projector.projectors["dna"](prompt.features.to(model.device))
            embeddings[ids == DNA_TOKEN_ID] = dna.to(embeddings.dtype)
            logits = model(inputs_embeds=embeddings).logits
            torch.testing.assert_close(scores, logits[0, -1, list(prompt.code_token_ids)].float())
    swapped = [replace(p, features=q.features) for p, q in zip(prompts, reversed(prompts), strict=True)]
    with pytest.raises(ValueError, match="slot count"):
        score_options(model, swapped)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the 8B adapter check needs one GPU")
def test_joint_training_and_reload(base: Path, prompts: list[DNAPrompt], tmp_path: Path) -> None:
    """Check zero initial LoRA effect, both updates, frozen base weights and a complete reload."""
    frozen = load_model(base, lora=False)
    assert not any(p.requires_grad for p in frozen.parameters())
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        initial = torch.stack(score_options(frozen, prompts))
    del frozen
    model = load_model(base, lora=True)
    adapter = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert len(adapter) == 34 * 7 * 2 and all(".lora_" in name for name in adapter)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.testing.assert_close(torch.stack(score_options(model, prompts)), initial, rtol=0, atol=0)
    train(model, prompts, torch.tensor([1, 0], device=model.device))
    assert any(p.grad.abs().sum() > 0 for p in model.mm_projector.parameters())
    assert any(p.grad.abs().sum() > 0 for p in adapter.values())
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = torch.stack(score_options(model.eval(), prompts))
    provenance = {"base": "decision", "tokenizer": tokenizer_checksums(base)}
    save_projector_artifact(model, tmp_path, provenance=provenance, extra_state=adapter)
    del model, adapter
    restored = load_model(base, lora=True)
    with pytest.raises(ValueError, match="provenance"):
        load_projector_artifact(restored, tmp_path, expected={"base": "other"})
    # Keep the checkpoint read-only and change only the vocabulary in a separate directory.
    changed = tmp_path / "changed_tokenizer"
    changed.mkdir()
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        (changed / name).symlink_to((base / name).resolve())
    (changed / "tokenizer.json").write_text('{"model":{"vocab":{"A":1,"B":2}}}')
    with pytest.raises(ValueError, match=r"provenance\.tokenizer\.tokenizer\.json"):
        load_projector_artifact(restored, tmp_path, expected=dict(provenance, tokenizer=tokenizer_checksums(changed)))
    load_projector_artifact(restored, tmp_path, expected=provenance, extra_patterns=(".lora_",))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        actual = torch.stack(score_options(restored.eval(), prompts))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_synthetic_labels() -> None:
    """ACGT is the feature order and equal counts are ambiguous."""
    features, answer = encode_dna("CATCC")
    assert features.argmax(-1).tolist() == [1, 0, 3, 1, 1]
    assert answer == "GC"
    with pytest.raises(ValueError, match="majority"):
        encode_dna("CATG")
