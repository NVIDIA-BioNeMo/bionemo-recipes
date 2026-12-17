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

"""Read DNA soft tokens with Nemotron 3.5 Decision's bidirectional attention and frozen option head."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
from nemo_automodel.components.models.nemotron_decision import (
    DecisionContract,
    NemotronForDecision,
    prepare_question,
    require_decision_config,
)
from nemo_automodel.components.models.nemotron_decision.export import export_full_checkpoint
from nemo_automodel.components.models.nemotron_decision.scorer import full_finetune_trainable, gather_head_rows
from safetensors.torch import save_file
from torch import nn
from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase

from bionemo_stitch.projector import MultimodalProjector


@dataclass(frozen=True)
class DNARead:
    """One question with a DNA span in its state and exactly one trailing answer mask."""

    ids: torch.Tensor
    codes: tuple[int, ...]
    labels: tuple[str, ...]
    count: int


def prepare_read(
    tokenizer: PreTrainedTokenizerBase,
    contract: DecisionContract,
    question: dict,
    count: int,
    mask_id: int,
) -> DNARead:
    """Expand a numeric state value to one reserved token per feature, leaving option text untouched."""
    contract.check_readout(mask_id)
    read = prepare_question(tokenizer, contract, {"DNA": 0}, "dna", question, mask_token_id=mask_id)
    (zero,) = tokenizer.encode("0", add_special_tokens=False)
    state = read.input_ids[: read.state_length]
    if not read.state_length or state.count(zero) != 1 or count <= 0:
        raise ValueError("expected a unique DNA slot before the state separator and a nonempty feature span")
    if len(read.input_ids) + count > contract.max_input_tokens:
        raise ValueError("DNA and question exceed the Decision context")
    slot = state.index(zero)
    # The tokenizer escapes user control tokens. Insert the reserved ID only after templating.
    if tokenizer.convert_ids_to_tokens(32) != "<SPECIAL_32>" or 32 in read.input_ids or mask_id == 32:
        raise ValueError("the DNA placeholder must be reserved exclusively for soft tokens")
    ids = (*read.input_ids[:slot], *([32] * count), *read.input_ids[slot + 1 :], mask_id)
    return DNARead(torch.tensor(ids), read.code_token_ids, read.labels, count)


class DNADecision(nn.Module):
    """Feed Stitch embeddings directly to the Decision encoder. The causal LM loss is never used."""

    def __init__(self, backbone: NemotronForDecision, feature_width: int):
        super().__init__()
        require_decision_config(backbone.config)
        self.backbone = backbone
        self.config = backbone.config
        self.config.mm_projectors = [
            dict(name="dna", kind="mlp2x_gelu_norm", mm_hidden_size=feature_width, hidden_size=self.config.hidden_size)
        ]
        self.mm_projector = MultimodalProjector.from_config(
            self.config.mm_projectors, self.config.hidden_size, projector_ownership="module"
        ).float()
        self.feature_width = feature_width
        self.set_stage(1)

    def set_stage(self, stage: int) -> None:
        """Keep the projector trainable throughout. Stage two also updates all layers and the final norm."""
        if stage not in (1, 2):
            raise ValueError("expected alignment (1) or backbone fine-tuning (2)")
        for name, param in self.backbone.named_parameters():
            param.requires_grad_(stage == 2 and full_finetune_trainable(name))

    def shard(self, device: torch.device) -> None:
        """Shard FP32 master weights one layer at a time. Frozen embedding tables stay replicated in BF16."""
        policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
        if not self.backbone.encoder.norm.weight.requires_grad:
            self.backbone.to(device)
            fully_shard(self.mm_projector.to(device), mp_policy=policy)
            return
        for layer in self.backbone.encoder.layers:
            fully_shard(layer.float().to(device), mp_policy=policy)
        fully_shard(self.backbone.encoder.norm.float().to(device), mp_policy=policy)
        fully_shard(self.mm_projector.to(device), mp_policy=policy)
        self.backbone.to(device)

    def forward(self, reads: list[DNARead], features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Return one logit vector per read. Validate each [T,F] before flattening across the batch."""
        for read, feature in zip(reads, features, strict=True):
            if feature.shape != (read.count, self.feature_width):
                raise ValueError("DNA features must match each read's token count and encoder width")
        embedding = self.backbone.get_input_embeddings()
        device = embedding.weight.device
        ids = pad_sequence([read.ids for read in reads], batch_first=True).to(device)
        lengths = torch.tensor([len(read.ids) for read in reads], device=device)
        valid = torch.arange(ids.size(1), device=device)[None, :] < lengths[:, None]
        embeds = self.mm_projector(
            ids, embedding(ids), {"dna": torch.cat(features).to(device)}, placeholder_token_ids={"dna": 32}
        )
        hidden = self.backbone(
            inputs_embeds=embeds, attention_mask=valid, output_last_hidden_states_only=True
        ).last_hidden_state
        # A right-padded read ends at its own mask. Score only its allowed codes, in template order.
        masks = hidden[torch.arange(len(reads), device=device), lengths - 1]
        return [
            (gather_head_rows(self.backbone, read.codes) @ vector).float()
            for read, vector in zip(reads, masks, strict=True)
        ]


def export_backbone(model: DNADecision, base: Path, output: Path) -> None:
    """Consolidate the trained encoder on rank zero. AutoModel restores the base key layout and dtype."""
    state = get_model_state_dict(model.backbone, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
    if dist.get_rank() == 0:
        with TemporaryDirectory() as tmp:
            save_file({k: v.bfloat16().contiguous() for k, v in state.items()}, Path(tmp) / "model.safetensors")
            export_full_checkpoint(base, tmp, output)
    dist.barrier()
