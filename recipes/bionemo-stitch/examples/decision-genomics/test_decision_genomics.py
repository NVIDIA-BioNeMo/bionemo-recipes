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

"""Exercise the real Decision template with a tiny CPU backbone in the example image."""

import os
from pathlib import Path

import pytest
import torch

# The shared causal examples image predates the Decision architecture.
pytest.importorskip("nemo_automodel.components.models.nemotron_decision")

from decision_genomics import DNADecision, prepare_read
from nemo_automodel.components.models.nemotron_decision import DecisionContract, NemotronForDecision
from train_dna import QUESTION, encode_dna
from transformers import AutoTokenizer, Ministral3Config

from bionemo_stitch.projector.artifact import load_projector_artifact, save_projector_artifact


@pytest.fixture
def dna_batch():
    """Use the donor's tokenizer and mask IDs, without loading its 8B weights."""
    if "DECISION_BASE" not in os.environ:
        pytest.skip("mount the Decision tokenizer as DECISION_BASE")
    base = Path(os.environ["DECISION_BASE"])
    tokenizer = AutoTokenizer.from_pretrained(base)
    contract = DecisionContract.from_pretrained(base)
    config = Ministral3Config.from_pretrained(
        base,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
    )
    model = DNADecision(NemotronForDecision(config), 4)
    features = [encode_dna(sequence)[0] for sequence in ("TAA", "GCGCG")]
    reads = [prepare_read(tokenizer, contract, QUESTION, len(x), config.mask_token_id) for x in features]
    return model, reads, features


def test_only_dna_slots_are_replaced_and_padding_does_not_change_logits(dna_batch):
    """Compare two different lengths together and apart, including an invalid same-total swap."""
    model, reads, features = dna_batch
    model.eval()
    with torch.no_grad():
        logits = model(reads, features)
        for read, x, batched in zip(reads, features, logits, strict=True):
            assert read.labels == ("GC", "AT")
            assert read.ids.tolist().count(32) == len(x)
            assert read.ids[-1] == 100 and read.ids.tolist().count(100) == 1
            torch.testing.assert_close(batched, model([read], [x])[0])
        with pytest.raises(ValueError, match="token count"):
            model(reads, features[::-1])


def test_alignment_handoff_and_backbone_gradients(dna_batch, tmp_path):
    """The sidecar must match its base. Only the second backward should reach encoder layers."""
    model, reads, features = dna_batch
    for stage in (1, 2):
        model.set_stage(stage)
        model.zero_grad(set_to_none=True)
        model(reads, features)[0].log_softmax(0)[0].backward()
        assert next(model.mm_projector.parameters()).grad.abs().sum() > 0
        assert (next(model.backbone.encoder.layers.parameters()).grad is not None) == (stage == 2)
        assert model.backbone.get_input_embeddings().weight.grad is None
        assert model.backbone.get_output_embeddings().weight.grad is None
        if stage == 1:
            save_projector_artifact(model, tmp_path, provenance={"base": "tiny"}, stage=1)
            with pytest.raises(ValueError, match="provenance"):
                load_projector_artifact(model, tmp_path, expected={"base": "other"})
            load_projector_artifact(model, tmp_path, expected={"base": "tiny"})


def test_synthetic_labels():
    """ACGT is the feature order and equal counts are ambiguous."""
    features, answer = encode_dna("CATCC")
    assert features.argmax(-1).tolist() == [1, 0, 3, 1, 1]
    assert answer == "GC"
    with pytest.raises(ValueError, match="majority"):
        encode_dna("CATG")
