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

"""Give Nemotron Decision DNA evidence while retaining its native question template and option head."""

from dataclasses import dataclass

import torch
from nemo_automodel.components.models.nemotron_decision import DecisionContract, NemotronForDecision, prepare_question
from nemo_automodel.components.models.nemotron_decision.scorer import gather_head_rows
from torch.nn.utils.rnn import pad_sequence
from transformers import PreTrainedTokenizerBase

from bionemo_stitch.automodel.model import build_multimodal_host

# Stitch adds the mm_features__dna input to the existing bidirectional model.
DNADecision = build_multimodal_host(NemotronForDecision, architecture="DNADecision", projector_ownership="sidecar")
DNA_TOKEN_ID = 32  # <SPECIAL_32> is unused by this checkpoint's Decision template.


@dataclass(frozen=True)
class DNAPrompt:
    """Keep a [T, F] feature matrix with its tokenized question and ordered answer vocabulary.

    Each row of features fills one DNA slot in input_ids. The last ID is the answer mask.
    For option i, code_token_ids[i] selects a vocabulary row and labels[i] names the answer.
    """

    input_ids: torch.Tensor
    features: torch.Tensor
    code_token_ids: tuple[int, ...]
    labels: tuple[str, ...]


def prepare_dna_prompt(
    tokenizer: PreTrainedTokenizerBase,
    contract: DecisionContract,
    question: dict,
    features: torch.Tensor,
    mask_token_id: int,
) -> DNAPrompt:
    """Reserve one prompt position per DNA vector. Projection happens later, inside the model.

    AutoModel renders the state, question and option codes, then strips the trailing mask.
    A JSON number marks the insertion point because the tokenizer escapes control tokens
    in user text. Search only the state so a zero in a question or option stays intact.
    """
    if features.ndim != 2 or not len(features):
        raise ValueError("expected nonempty DNA features with shape [T, F]")
    contract.check_readout(mask_token_id)
    prompt = prepare_question(tokenizer, contract, {"DNA": 0}, "dna", question, mask_token_id=mask_token_id)
    ids = prompt.input_ids
    state = ids[: prompt.state_length]
    zero_ids = tokenizer.encode("0", add_special_tokens=False)
    if not prompt.state_length or len(zero_ids) != 1 or state.count(zero_ids[0]) != 1:
        raise ValueError("expected one unambiguous DNA slot before the state separator")
    if tokenizer.convert_ids_to_tokens(DNA_TOKEN_ID) != "<SPECIAL_32>":
        raise ValueError("expected the Decision tokenizer to reserve <SPECIAL_32>")
    if DNA_TOKEN_ID in ids or mask_token_id == DNA_TOKEN_ID:
        raise ValueError("the DNA token must be reserved exclusively for feature positions")

    # {"DNA": 0} becomes {"DNA": <DNA> ... <DNA>} in token space. Restore the mask exactly once.
    slot = state.index(zero_ids[0])
    dna_ids = (DNA_TOKEN_ID,) * len(features)
    input_ids = (*ids[:slot], *dna_ids, *ids[slot + 1 :], mask_token_id)
    if len(input_ids) > contract.max_input_tokens:
        raise ValueError("DNA and question exceed the Decision context")
    return DNAPrompt(torch.tensor(input_ids), features, prompt.code_token_ids, prompt.labels)


def score_options(model: NemotronForDecision, prompts: list[DNAPrompt]) -> list[torch.Tensor]:
    """Return one vector of option logits per question, in the checkpoint's label order.

    The text scorer accepts token IDs alone. Here Stitch also needs the flat DNA features.
    Check alignment per sequence before concatenation, since a batch total can hide swapped spans.
    """
    width = model.config.mm_projectors[0]["mm_hidden_size"]
    for prompt in prompts:
        num_slots = int((prompt.input_ids == DNA_TOKEN_ID).sum())
        if prompt.features.shape != (num_slots, width):
            raise ValueError("DNA features must match the slot count and encoder width for each prompt")
    ids = pad_sequence([p.input_ids for p in prompts], batch_first=True).to(model.device)
    lengths = torch.tensor([len(p.input_ids) for p in prompts], device=model.device)
    valid = torch.arange(ids.size(1), device=model.device)[None, :] < lengths[:, None]
    hidden = model(
        input_ids=ids,
        attention_mask=valid,
        mm_features__dna=torch.cat([p.features for p in prompts]).to(model.device),
        output_last_hidden_states_only=True,
    ).last_hidden_state

    # Each prompt ends at its own mask, before right padding. Only the allowed codes compete.
    masks = hidden[torch.arange(len(prompts), device=model.device), lengths - 1]
    return [
        (gather_head_rows(model, prompt.code_token_ids) @ vector).float()
        for prompt, vector in zip(prompts, masks, strict=True)
    ]
