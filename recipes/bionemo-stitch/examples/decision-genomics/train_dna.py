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

"""Compare projector alignment with backbone fine-tuning on synthetic DNA decisions."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from decision_genomics import DNADecision, export_backbone, prepare_read
from nemo_automodel.components.models.nemotron_decision import DecisionContract, NemotronForDecision
from nemo_automodel.components.models.nemotron_decision.export import checkpoint_fingerprint
from transformers import AutoTokenizer

from bionemo_stitch.projector.artifact import load_projector_artifact, save_projector_artifact
from bionemo_stitch.provenance import sha256_file

QUESTION = {
    "type": "choice",
    "instructions": "Which pair of bases occurs more often in this DNA sequence?",
    "criteria": {"GC": "G and C together", "AT": "A and T together"},
}


def encode_dna(sequence: str) -> tuple[torch.Tensor, str]:
    """One frozen [T,4] one-hot feature matrix and a separate label. Reject ties and ambiguous bases."""
    indices = torch.tensor(["ACGT".index(base) for base in sequence])
    gc = sequence.count("G") + sequence.count("C")
    if 2 * gc == len(sequence):
        raise ValueError("a decision requires a strict majority")
    return torch.nn.functional.one_hot(indices, 4).float(), "GC" if 2 * gc > len(sequence) else "AT"


def main() -> None:
    """Run one stage. Each of eight ranks trains on one example and scores one held-out example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=int, choices=[1, 2])
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    torch.manual_seed(42)
    rank = dist.get_rank()
    data = Path(__file__).with_name("data.json")
    splits = json.loads(data.read_text())
    if dist.get_world_size() != 8 or any(len(splits[k]) != 8 for k in ("train", "test")):
        raise ValueError("run the eight examples with eight ranks")
    if set(splits["train"]) & set(splits["test"]):
        raise ValueError("a sequence occurs in both splits")

    output = args.output / f"stage{args.stage}"
    if rank == 0:
        output.mkdir(parents=True)
    fingerprint = [checkpoint_fingerprint(args.base) if rank == 0 else None]
    dist.broadcast_object_list(fingerprint)
    provenance = dict(base=fingerprint[0], data=sha256_file(data), encoder="one-hot-ACGT")
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    contract = DecisionContract.from_pretrained(args.base)
    backbone, info = NemotronForDecision.from_pretrained(
        args.base, dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True
    )
    if any(info.values()):
        raise ValueError(f"unexpected checkpoint load report {info}")
    model = DNADecision(backbone, feature_width=4)
    if args.stage == 2:
        load_projector_artifact(model, args.output / "stage1/projector", expected=dict(provenance, stage=1))
    model.set_stage(args.stage)
    model.shard(device)

    def predict(split: str) -> tuple[torch.Tensor, int]:
        """Keep the gold label out of the template and map it to the checkpoint's option order."""
        features, answer = encode_dna(splits[split][rank])
        read = prepare_read(tokenizer, contract, QUESTION, len(features), backbone.config.mask_token_id)
        return model([read], [features])[0], read.labels.index(answer)

    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-3 if args.stage == 1 else 1e-6,
        betas=(0.9, 0.95),
        weight_decay=0,
    )
    for _ in range(4):
        optimizer.zero_grad(set_to_none=True)
        logits, target = predict("train")
        loss = -logits.log_softmax(0)[target]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    save_projector_artifact(
        model, output / "projector", provenance=dict(provenance, stage=args.stage), stage=args.stage
    )
    if args.stage == 2:
        export_backbone(model, args.base, output / "backbone")
    model.eval()
    with torch.no_grad():
        logits, target = predict("test")
        correct = (logits.argmax() == target).float()
        dist.all_reduce(correct, op=dist.ReduceOp.AVG)
    if rank == 0:
        print(f"Stage {args.stage} synthetic accuracy: {correct.item():.3f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
