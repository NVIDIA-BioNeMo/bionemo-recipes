# Chemistry: SMILES features into Nemotron

This example connects a KERMT molecular encoder to Nemotron. Start with the
eight [sample questions](data/sanity.jsonl). One asks for the total number of
heavy atoms across two molecules, so you can follow how both inputs reach the
model and check the answer by hand.

## Setup

The documented alignment run uses eight GPUs. You also need a KERMT service
that returns unpooled `molecule_fingerprint`, `atom_concat`, `bond_from_atom`,
and `bond_from_bond` features.

1. [Launch the public KERMT image](../README.md#kermt-for-chemistry) or connect to an existing service.
   Set `KERMT_URL` and, if required, `KERMT_TOKEN`.
2. [Build the training image](../README.md#build-the-training-environment).
   It includes RDKit for converting SMILES strings to the atom and bond indices
   used during preparation.
3. [Open the training shell](../README.md#prepare-and-train) with
   `example=chemistry` and download the pinned Lightning checkpoint there.
4. Run the preparation command below from `examples/chemistry` inside the
   container. Once it saves the features, you can release any GPU you allocated
   to the encoder.
5. [Create the repeated sanity manifest](../README.md#bundled-data-sanity-run),
   then continue to [alignment](#1-alignment) and [SFT](#2-sft). You can
   [try inference](#4-inference) with the SFT model or continue training with
   [GRPO](#3-grpo).

```bash
python prepare.py
```

## 1. Alignment

For the bundled data, create the [repeated sanity manifest](../README.md#bundled-data-sanity-run)
before launching on eight GPUs. The command runs three updates and writes
the trained projector artifact under `outputs/alignment/projector/`.

```bash
torchrun --nproc-per-node 8 -m nemo_automodel.cli.app configs/alignment.yaml \
  --dataset.manifest_path=artifacts/data/manifest-sanity.jsonl \
  --step_scheduler.max_steps=3 --step_scheduler.num_epochs=1000 \
  --step_scheduler.ckpt_every_steps=3 --step_scheduler.save_checkpoint_every_epoch=false
```

## 2. SFT

SFT loads the aligned projector and trains it with the decoder. Use the same
sanity manifest. The final consolidated decoder is under
`outputs/sft/checkpoints/LATEST/model/consolidated/`, and the updated
projector artifact is under `outputs/sft/projector/`.

```bash
torchrun --nproc-per-node 8 -m nemo_automodel.cli.app configs/sft.yaml \
  --dataset.manifest_path=artifacts/data/manifest-sanity.jsonl \
  --step_scheduler.max_steps=3 --step_scheduler.num_epochs=1000 \
  --step_scheduler.ckpt_every_steps=3 --step_scheduler.save_checkpoint_every_epoch=false
```

For a full run, point the configs at your prepared manifests and omit the
sanity overrides. The indexed chemistry recipe uses eight packs per update, with up to 16,384
tokens per pack. Alignment runs for 705 updates (21 warmup, peak learning rate
3e-3). SFT runs for 1,410 updates (42 warmup, peak learning rate 1e-5).

## 3. GRPO

The [default config](configs/grpo.yaml) trains the full decoder on two nodes
with eight H100s each. Each update samples eight responses for each of 24
prompts, with up to 1,024 new tokens per response. The learning rate is 1e-6
and the KL coefficient is 0.01. vLLM uses two-way tensor and expert
parallelism. [grpo-full.yaml](configs/grpo-full.yaml) selects the same settings.

Set `STITCH_SFT_MODEL` to use another consolidated SFT decoder.

Join two eight-GPU nodes to the [shared Ray cluster](../README.md#grpo),
then run the command once from the head node. The config loads the consolidated
SFT decoder and freezes the SFT projector artifact. The overrides below let
the eight bundled prompts fit a single rollout batch of 64 generations.

```bash
python -m bionemo_stitch.nemo_rl.runner --config configs/grpo.yaml \
  grpo.num_prompts_per_step=8 policy.train_global_batch_size=64 \
  grpo.max_num_steps=1 grpo.max_num_epochs=1 grpo.use_dynamic_sampling=false \
  checkpointing.save_period=1
```

GRPO writes checkpoints under `outputs/grpo/checkpoints/`. For production
training, launch the same config with its rollout batch and training budget
on your prepared data.

## 4. Inference

Generate an answer from the first prepared SMILES record with the trained SFT
decoder and projector. Run this inside the example container on four GPUs:

```bash
/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python \
  ../scripts/infer_prepared.py --config configs/grpo.yaml
```

To use full-decoder GRPO weights, pass the GRPO checkpoint's consolidated
model directory with `--model`. See the [shared inference notes](../README.md#inference-with-prepared-dna-or-smiles-features)
for preparing new inputs and choosing a GPU count.

<a id="input-format-and-model-wiring"></a>

## Use your own molecules

Each JSONL record uses the same chat structure as the genetics example:

```json
{
  "sample_id": "molecule-pair",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Consider this molecule: "},
    {"type": "molecule", "smiles": "CC"},
    {"type": "text", "text": "\nAnd this molecule: "},
    {"type": "molecule", "smiles": "CO"},
    {"type": "text", "text": "\nQUESTION\nHow many heavy atoms in total? Answer in \\boxed{...}."}
  ]}],
  "answer": "4"
}
```

Put one record per line in `data/my-molecules.jsonl`. Give each record a unique
`sample_id`. In `messages`, put each SMILES string in its own `molecule` block
and follow it with the question as shown above. Set `answer` to the value to
score. Text-only turns and prior assistant messages can stay in the conversation.

With the KERMT endpoint running, prepare the records in a fresh directory:

```bash
python prepare.py --input data/my-molecules.jsonl --output artifacts/my-molecules
```

Point each stage’s manifest and feature-cache paths at the files in
`artifacts/my-molecules/`. Preparation derives the atom and bond indices from
SMILES, so the example record above contains all the molecular data you supply.

### Implementation notes

For `CC`, the prepared molecule block renders as:

```text
<SPECIAL_30>MOLECULE
<SPECIAL_33>
ATOMS
0 <SPECIAL_32>
1 <SPECIAL_32>
BONDS
0 1 <SPECIAL_34><SPECIAL_31>
```

This follows production's indexed graph grammar: one molecule vector, zero-based
atom IDs, and one vector per undirected bond after its two atom IDs. Bond rows
are sorted lexicographically; a bondless molecule writes `BONDS` followed by
`NONE`. Keep the question in the following text block, prefixed by
`\nQUESTION\n`, as the sanity examples do. The example keeps one boundary pair
around the graph, rather than production's historical per-vector wrappers.
That boundary choice remains intentional; prompt text and tokenization are not
claimed bit-identical to those older checkpoints.

Each `molecule` block supplies both a raw encoder input and its position among
the text. Preparation caches features and adds atom/bond counts, `encoder_smiles`, and
ordered `bond_endpoints` to the block. Indices refer to the canonical SMILES
sent to the encoder, not the original spelling.
`format_molecule` in the processor extension expands it into soft-token slots
when the native `apply_chat_template` is called. Other content types, including
images, are delegated unchanged to the base processor. SMILES goes to the encoder, not into the
language-model prompt.

The example defines `KERMTProcessor(ProcessorMixin)` explicitly. Its
`base_processor` comes from `AutoProcessor.from_pretrained`, so a Super VL
checkpoint keeps its Nemotron Omni processor rather than being reduced to a
text tokenizer. For example:

```python
from transformers import AutoProcessor
from chemistry_example import KERMTProcessor

processor = KERMTProcessor(
    base_processor=AutoProcessor.from_pretrained(
        "artifacts/models/lightning-30b-bf16", trust_remote_code=True
    )
)
processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
```

The optional `molecule_processor` callable is used by
`processor(text=..., molecules=..., **kwargs)` to supply encoder feature fields.
Native inputs and processing options go to the base instance; its output fields
are preserved. The cached training path supplies features through the dataset,
so it does not run an encoder during chat formatting.

[chemistry_example.py](chemistry_example.py) registers the native Lightning host
with three independent `mlp2x_gelu` projectors into its 2,688-wide embedding
space. Stitch owns their forward scatter; no custom language-model forward is
needed. Native backend classes live together in `ModelSpec` entries, using
one registration callback per backend, as in genetics. The bundled entry selects
Lightning; another compatible model can be described without adding family
conditionals.

During alignment the decoder embeddings are frozen. SFT trains the decoder,
including its vocabulary embedding table, so molecule start/end tokens 30 and
31 learn directly. Tokens 32–34 are soft-token slots replaced by projector
outputs; their modality representations learn through the three projectors.
No separate marker-delta parameters are needed for this recipe.

| Projector       | Features    | Placeholder ID |
| --------------- | ----------- | -------------- |
| `chem_molecule` | `[M, 3200]` | 33             |
| `chem_atom`     | `[N, 1600]` | 32             |
| `chem_bond`     | `[E, 3200]` | 34             |

KERMT returns atoms in its featurizer's atom order and adjacent reverse directed
bond rows in sorted endpoint-pair order. Preparation concatenates the two
800-wide bond branches, then concatenates each adjacent reverse pair to form one
undirected 3,200-wide feature. It stores `[molecule; atoms; directed bonds]` in
a padded `[M + N + 2E, 3200]` cache matrix for M molecules; atom and
directed-bond rows occupy the first 1,600 columns. Total molecule, atom, and
directed-bond counts in the manifest restore the three native widths. Within
each branch, rows follow molecule content order. Repeated molecules reuse
encoding but retain every occurrence.

The processor renders an ordered molecule/atom/bond list at the molecule block.
One `<SPECIAL_30>...<SPECIAL_31>` pair encloses each entire molecule, including
the ordinary molecule/atom/bond labels and all their soft-token slots. Prepared blocks retain sorted low/high
`bond_endpoints`, matching each pair of directed feature rows. The renderer includes these endpoints as ordinary
text so the model can associate a bond vector with its atom vectors. Feature
order and placeholder order must agree within each branch.

The configs are [alignment](configs/alignment.yaml), [SFT](configs/sft.yaml),
and [GRPO](configs/grpo.yaml), using the indexed full-parameter production
settings described above. Both supervised stages
use one THD pack per microbatch. Per-record thinking settings are retained. The small collator calls Stitch's public feature collator
once per branch to retain its padding, shifted-label, flat-index, and slot-count
validation. Malformed shapes and incompatible geometry raise.

GRPO sends raw branch features to the policy and already-projected vectors to
vLLM. Its processor preserves the authored slot order and ordinary index text;
each transported vector owns compact storage. The vLLM plugin expands those
vectors into bare placeholder slots; the molecule boundaries remain in the
prompt text, so no per-slot start/end pairs are added. KERMT is never run inside
vLLM.

By default, prepared manifests and checksummed caches go under `artifacts/data/`.
The header records the raw dataset hash and requested layers; returned feature
digests identify the values. Optional `--encoder-model` and `--encoder-revision` flags
record your declared model version in the header and cache contract. Omitted
values remain unknown and preparation continues. It does not claim to verify the endpoint
checkpoint. Use verified artifact provenance for experiments. These eight
examples test integration, not chemistry performance.

Both supervised stages use the same shared THD packer as genetics. Chemistry
configures its `ChemistryCollator` directly; the packer retains each branch's
feature order and rebases its token indices without padding between samples.
`seq_lens` preserves document boundaries. `max_tokens` controls the 16,384-token
pack budget. Optional `target`, `reasoning_content`, and `chat_template_kwargs`
are preserved by preparation; two bundled records demonstrate short reasoning.
The same small dataset remains shared across stages.

The boxed-answer verifier scores the final answer with no format bonus.
Dataset conversion and bounded qualification runs live in the demos
repository. The updated example still awaits a new end-to-end run.

Prepared data from the previous count-only renderer must be regenerated into a
new output directory: molecule blocks now require canonical bond endpoints.
Training and GRPO read the stored metadata and do not parse SMILES or run RDKit.
