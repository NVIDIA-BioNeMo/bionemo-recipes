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

"""Train a DNA projector alone or jointly with LoRA, then score synthetic sequences on one GPU."""

import argparse
import json
from pathlib import Path

import torch
from decision_genomics import DNA_TOKEN_ID, DNADecision, DNAPrompt, prepare_dna_prompt, score_options
from nemo_automodel import NeMoAutoModelForCausalLM
from nemo_automodel.components.models.nemotron_decision import (
    DecisionContract,
    NemotronForDecision,
    require_decision_config,
)
from nemo_automodel.components.models.nemotron_decision.export import checkpoint_fingerprint
from nemo_automodel.shared.peft_config import PeftConfig
from transformers import AutoConfig, AutoTokenizer

from bionemo_stitch.automodel.model import materialize_mm_projector
from bionemo_stitch.automodel.registry import register_models
from bionemo_stitch.projector.artifact import load_projector_artifact, save_projector_artifact
from bionemo_stitch.projector.trainability import TrainabilityPolicy, configure_trainable_parameters
from bionemo_stitch.provenance import sha256_file

QUESTION = {
    "type": "choice",
    "instructions": "Which pair of bases occurs more often in this DNA sequence?",
    "criteria": {"GC": "G and C together", "AT": "A and T together"},
}
LORA = {
    "target_modules": [f"*.{name}_proj" for name in ("q", "k", "v", "o", "gate", "up", "down")],
    "dim": 32,
    "alpha": 64,
    "dropout": 0.0,
}


def tokenizer_checksums(base: Path) -> dict[str, str]:
    """Bind the DNA slots and option codes to the pinned checkpoint's tokenizer.

    AutoModel fingerprints the weights and Decision template separately. The same
    text can select different vocabulary rows if any of these tokenizer files change.
    """
    return {
        name: sha256_file(base / name)
        for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
    }


def encode_dna(sequence: str) -> tuple[torch.Tensor, str]:
    """Produce frozen [T, 4] one-hot features in ACGT order and a separate target label."""
    indices = torch.tensor(["ACGT".index(base) for base in sequence])
    gc = sequence.count("G") + sequence.count("C")
    if 2 * gc == len(sequence):
        raise ValueError("a decision requires a strict majority")
    return torch.nn.functional.one_hot(indices, 4).float(), "GC" if 2 * gc > len(sequence) else "AT"


def load_model(base: Path, *, lora: bool) -> NemotronForDecision:
    """Load the same bidirectional checkpoint for both runs and add a fresh DNA projector.

    AutoModel selects the registered class from architectures. Stitch keeps the new projector
    outside the base state dict, so loading the text checkpoint only requires text weights.
    """
    # Validate the donor before replacing its architecture name with the Stitch host.
    config = AutoConfig.from_pretrained(base)
    require_decision_config(config)
    register_models("DNADecision", DNADecision)
    torch.manual_seed(42)
    model = NeMoAutoModelForCausalLM.from_pretrained(
        str(base),
        architectures=["DNADecision"],
        mm_projectors=[dict(name="dna", kind="mlp2x_gelu_norm", mm_hidden_size=4, hidden_size=config.hidden_size)],
        mm_placeholder_token_ids={"dna": DNA_TOKEN_ID},
        peft_config=PeftConfig(**LORA, lora_dtype=torch.float32) if lora else None,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        use_liger_kernel=False,
        use_sdpa_patching=False,
    )
    # Give both runs the same initial projector and match the scale of Decision's text embeddings.
    torch.manual_seed(104)
    materialize_mm_projector(model, dtype=torch.float32)
    torch.nn.init.constant_(model.mm_projector.projectors["dna"].norm.weight, 0.0112)
    # Stitch's stage selects the trainable families. Joint training starts at the first update.
    configure_trainable_parameters(
        model, stage=2 if lora else 1, policy=TrainabilityPolicy(sidecar_attribute="mm_projector")
    )
    return model


def train(model: NemotronForDecision, prompts: list[DNAPrompt], targets: torch.Tensor) -> None:
    """Take twelve full-batch steps on the allowed option codes, with one target per sequence."""
    # Sidecar parameters live outside model.parameters(). Only LoRA can be trainable inside it.
    projector = list(model.mm_projector.parameters())
    adapter = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": projector, "lr": 3e-4}]
    if adapter:
        groups.append({"params": adapter, "lr": 1e-4})
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.95), weight_decay=0)
    model.train()
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.25, total_iters=3)
    for _ in range(12):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = torch.stack(score_options(model, prompts))
            loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(projector + adapter, 1.0, error_if_nonfinite=True)
        optimizer.step()
        warmup.step()
        print(f"Training loss {loss.item():.4f}")


def main() -> None:
    """Train from the original checkpoint or reload the saved DNA weights and evaluate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lora", action="store_true", help="Train rank-32 adapters alongside the projector")
    parser.add_argument("--eval-only", action="store_true", help="Restore the matching run from --output")
    args = parser.parse_args()
    data = Path(__file__).with_name("data.json")
    splits = json.loads(data.read_text())
    if set(splits["train"]) & set(splits["test"]):
        raise ValueError("a sequence occurs in both splits")
    provenance = dict(
        base=checkpoint_fingerprint(args.base),
        tokenizer=tokenizer_checksums(args.base),
        data=sha256_file(data),
        encoder="one-hot-ACGT",
        question=QUESTION,
        adapter=LORA if args.lora else None,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    contract = DecisionContract.from_pretrained(args.base)
    model = load_model(args.base, lora=args.lora)

    def batch(split: str) -> tuple[list[DNAPrompt], torch.Tensor]:
        """Use the prompt's label order to construct targets. Gold labels never enter the state."""
        prompts, targets = [], []
        for sequence in splits[split]:
            features, answer = encode_dna(sequence)
            prompt = prepare_dna_prompt(tokenizer, contract, QUESTION, features, model.config.mask_token_id)
            prompts.append(prompt)
            targets.append(prompt.labels.index(answer))
        return prompts, torch.tensor(targets, device=model.device)

    if args.eval_only:
        load_projector_artifact(model, args.output, expected=provenance, extra_patterns=(".lora_",))
    else:
        args.output.mkdir(parents=True)
        train(model, *batch("train"))
        # Keep any learned adapter tensors in the same checksummed artifact as the projector.
        adapter = {name: p for name, p in model.named_parameters() if p.requires_grad}
        save_projector_artifact(model, args.output, provenance=provenance, extra_state=adapter)

    model.eval()
    prompts, targets = batch("test")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        logits = torch.stack(score_options(model, prompts))
        predicted = logits.argmax(dim=1)
        print(f"Synthetic accuracy {int((predicted == targets).sum())}/{len(targets)}")
        for sequence, prompt, index in zip(splits["test"], prompts, predicted.tolist(), strict=True):
            print(sequence, prompt.labels[index])


if __name__ == "__main__":
    main()
