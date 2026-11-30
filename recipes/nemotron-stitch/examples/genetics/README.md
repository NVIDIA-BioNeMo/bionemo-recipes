# Genetics: DNA features into Nemotron

How do you ask a language model a question about two DNA sequences? This
example uses Evo 2 to encode each sequence and places its features next to
the corresponding text in the question. The eight [sample records](data/sanity.jsonl)
ask for base counts so you can follow the inputs and check the answers by hand.

The launch post describes a larger gene annotation experiment evaluated on
[GeneAnnotationBench](https://huggingface.co/datasets/nvidia/GeneAnnotationBench).
The full training corpus for that experiment is outside this release. Use the
small example here to check the training path, then supply sequences, questions,
and a held-out benchmark suited to your own task.

## Setup

The Lightning walkthrough uses the shared example image and eight GPUs for alignment.

1. [Start the Evo 2 encoder](../README.md#connect-to-the-encoders) on a supported
   Hopper GPU. Set `EVO2_URL` and, if required, `EVO2_TOKEN`.
2. [Build the training image](../README.md#build-the-training-environment).
3. [Open the training shell](../README.md#prepare-and-train) with
   `example=genetics` and download the pinned Lightning checkpoint there.
4. Run the preparation command below from `examples/genetics` inside the
   container. Once it saves the features, you can release any GPU you allocated
   to the encoder.
5. [Create the repeated sanity manifest](../README.md#bundled-data-sanity-run),
   then continue to [alignment](#1-alignment) and [SFT](#2-sft). You can
   [try inference](#4-inference) with the SFT model or continue training with
   [GRPO](#3-grpo).

```bash
python prepare.py --config configs/alignment.yaml
```

Preparation reads encoder width from `model.mm_projectors[0].mm_hidden_size`
and pooling width from `dataset.chat_template_kwargs.pooling_window`. The
shipped YAMLs use production Evo2-20B defaults: **8192** features and **64** bases
per mean-pooling window. The client requests `decoder.layers.12`; features must
be finite `[ceil(bases / pooling_window), encoder_width]`. The processor derives
span lengths from this pooling configuration; counts are not dataset fields.

For an Evo2-1B endpoint, set `mm_hidden_size: 1920` in the selected stage YAMLs.
Keep alignment, SFT, and GRPO settings consistent. GRPO's corresponding fields
are `policy.hf_config_overrides.mm_projectors[0].mm_hidden_size` and
`policy.tokenizer.chat_template_kwargs.pooling_window`. Use a new cache and output
directory when changing encoder or pooling settings. Retain matching endpoint and cache provenance. Collation
and GRPO transport reject spans that disagree with actual cached features.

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
sanity overrides. Lightning and Super use 16 packs per update, with up to 4,096 tokens per
pack. Alignment runs for 2,000 updates (60 warmup, peak learning rate 3e-3).
Lightning SFT runs for 5,000 updates (250 warmup) and Super SFT for 4,945
updates (248 warmup), both at a peak learning rate of 1e-5. The reference SFT
runs used padded samples, so packing changes how many tokens each update sees.

## 3. GRPO

The [default config](configs/grpo.yaml) adds a fresh rank-128 LoRA adapter to
the consolidated SFT decoder. Each update samples eight responses for each of
256 prompts, with up to 512 new tokens per response. The learning rate reaches
1e-6 after three warmup updates and the KL coefficient is 1e-4. Across four
eight-GPU nodes, the policy uses eight-way expert and four-way data parallelism.
Generation uses eight-way expert parallelism. For full-decoder training, use
[grpo-full.yaml](configs/grpo-full.yaml).

Set `STITCH_SFT_MODEL` to use another consolidated SFT decoder.

Join four eight-GPU nodes to the [shared Ray cluster](../README.md#grpo),
then run the command once from the head node. The config loads the consolidated
SFT decoder and freezes the SFT projector artifact. The overrides below let
the eight bundled prompts fit a single rollout batch of 64 generations.

```bash
python -m nemotron_stitch.nemo_rl.runner --config configs/grpo.yaml \
  grpo.num_prompts_per_step=8 policy.train_global_batch_size=64 \
  grpo.max_num_steps=1 grpo.max_num_epochs=1 grpo.use_dynamic_sampling=false \
  checkpointing.save_period=1
```

The short run disables dynamic sampling so it can finish an update even
if the SFT model receives the same reward for every response.

GRPO writes checkpoints under `outputs/grpo/checkpoints/`. For production
training, launch the same config with its rollout batch and training budget
on your prepared data.

## 4. Inference

Generate an answer from the first prepared DNA record with the trained SFT
decoder and projector. Run this inside the example container on four GPUs:

```bash
/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python \
  ../scripts/infer_prepared.py --config configs/grpo.yaml
```

For GRPO inference, merge the trained LoRA adapter into its SFT donor, then
pass that consolidated model directory with `--model`. See the [shared inference notes](../README.md#inference-with-prepared-dna-or-smiles-features)
for preparing new inputs and choosing a GPU count.

<a id="input-format-and-model-wiring"></a>

## Use your own sequences

Each JSONL record uses a chat message with interleaved content blocks:

```json
{
  "sample_id": "dna-pair",
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Consider this DNA: "},
    {"type": "dna", "sequence": "ACGT"},
    {"type": "text", "text": "\nAnd this DNA: "},
    {"type": "dna", "sequence": "AA"},
    {"type": "text", "text": "\nHow many bases in total? Answer in \\boxed{...}."}
  ]}],
  "answer": "6"
}
```

Put one record per line in `data/my-sequences.jsonl`. Give each record a unique
`sample_id`. In `messages`, place each DNA sequence where it belongs in the
conversation, using uppercase A/C/G/T/N. Set `answer` to the value to score.
Use the optional `target` field to supply a different training response.
Text-only turns and prior assistant messages can stay in the conversation.

With the Evo 2 endpoint running, prepare the records in a fresh directory:

```bash
python prepare.py --config configs/alignment.yaml --input data/my-sequences.jsonl --output artifacts/my-sequences
```

Point each stage’s manifest and feature-cache paths at the files in
`artifacts/my-sequences/`. If you change encoders or pooling, match the
projector input width and pooling window across preparation and training.
The GRPO config allows eight DNA blocks per prompt by default. Increase
`limit_mm_per_prompt.dna` if your questions use more. [Encoder settings](#setup)

### Implementation notes

Each `dna` block supplies both a raw encoder input and its position in the
prompt. The block stores only the raw sequence; it does not store an encoded
token count. `format_dna` derives the span length from the sequence and Evo2
pooling configuration, then emits the start token, placeholders,
and end token when the native `apply_chat_template` is called. Other content
types pass through unchanged to the base processor. Alignment, SFT, and GRPO preserve the surrounding
text and its order. The raw sequence is sent to the encoder, not inserted as
text into the language-model prompt. Each sequence is encoded independently
(window pooling never crosses sequence boundaries), then its features are
concatenated in content order. Repeated sequences reuse encoding while keeping
every occurrence and its own start/end span.

`Evo2Processor(ProcessorMixin)` wraps the checkpoint's existing processor,
loaded with `AutoProcessor.from_pretrained`. It delegates native inputs and
chat formatting to that instance. An optional `sequence_processor` callable
can supply feature fields through `processor(text=..., sequences=..., **kwargs)`;
the demo's cached training path already carries those features in the dataset.

[genetics_example.py](genetics_example.py) registers a Lightning host with a
`mlp2x_gelu_norm` projector (`8192 → 4096 → 2688`). DNA features replace token
ID 32 between start/end IDs 30/31. As in chemistry, alignment freezes the
language model; SFT trains its native vocabulary embeddings along with the
rest of the decoder, so boundary tokens learn directly. GRPO uses those saved
checkpoint embeddings and a frozen DNA projector.

Older gene runs with `dna_marker_deltas` need conversion before reuse: fold the
deltas into the input embedding rows and remove their checkpoint/artifact state.
If the input embeddings and output head share weights, preserve the original
output head by untying them before folding. Validate converted model outputs
against the original run, or regenerate alignment/SFT outputs with this demo.

The configs are [alignment](configs/alignment.yaml), [SFT](configs/sft.yaml),
and [GRPO](configs/grpo.yaml), with production training budgets; use native overrides for a bounded sanity run.
SFT retains one recent checkpoint, plus checkpoints referenced by native pointers
such as `LATEST` and `LOWEST_VAL`. GRPO variants use separate checkpoint and log
directories under `outputs/<variant>/`.
Stitch owns the manifest dataset, tokenization, slot validation, projection,
scatter, optimizer selection, and artifact handoffs. Both supervised stages use THD packing. The same eight records serve every
stage; two include short `reasoning_content` fields and enable thinking.
Preparation preserves optional `target` and `chat_template_kwargs`; it defaults
the thinking flag from whether a reasoning field is supplied. GRPO retains
per-record settings while the exact-answer reward scores only the final answer.

By default, prepared manifests and caches go under `artifacts/data/`. The cache header
records the raw dataset hash and requested encoder layer/pooling; feature
digests identify the returned values. Optional `--encoder-model` and `--encoder-revision` flags
record your declared model version in the header and cache contract. Omitted
values remain unknown and preparation continues. It does not claim to verify the endpoint's
checkpoint identity. For experiments, add verified model provenance using
Stitch's artifact configuration.

The bundled questions and shared stage exposures are integration smoke data;
they do not measure gene annotation quality or generalization.

## Super VL

The DNA example also includes native Super VL wiring, sharing the native host
factory, processor wrapper, THD packer, and encoder configuration. `ModelSpec`
entries in `genetics_example.py` name the native classes for both backends; the
same registration callbacks decorate every entry. To add another compatible
model, supply its native classes in an entry and select its architecture in
the training config. The host
wraps AutoModel's `NemotronOmniForConditionalGeneration`; generation wraps
vLLM's native `NemotronH_Nano_VL_V2`. The vLLM config disables image/video/audio inputs with zero modality limits,
so the native profiler handles DNA without custom profiling subclasses.

The public Super snapshot requires AutoModel 0.8.0 and Transformers 5.18.0.
The default CI base carries AutoModel 0.6.1, so it is not a qualified Super
runtime. The same Dockerfile has a `super` target that selects Transformers
5.18.0 in every interpreter; supply a compatible AutoModel base using the current
`AutomodelPolicyWorker` layout:

```bash
docker build -f examples/Dockerfile --target super \
  --build-arg BASE_IMAGE=your-registry/super-base:tag \
  -t stitch-examples:super .
```

### Super VL setup

Use the shared training shell instructions with the Super image and download
the pinned checkpoint. Reuse the prepared DNA cache with matching encoder
settings in the Super YAMLs.

```bash
hf download nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 \
  --revision a1ccf94d69377bf82c4db39798aac28447d9c16f \
  --local-dir artifacts/models/super-vl-bf16
```

### Super VL alignment

Use the [alignment settings above](#1-alignment) for the bundled sanity
manifest and step bounds.

```bash
torchrun --nproc-per-node 8 -m nemo_automodel.cli.app configs/alignment-super.yaml \
  --dataset.manifest_path=artifacts/data/manifest-sanity.jsonl \
  --step_scheduler.max_steps=3 --step_scheduler.num_epochs=1000 \
  --step_scheduler.ckpt_every_steps=3 --step_scheduler.save_checkpoint_every_epoch=false
```

### Super VL SFT

```bash
torchrun --nproc-per-node 8 -m nemo_automodel.cli.app configs/sft-super.yaml \
  --dataset.manifest_path=artifacts/data/manifest-sanity.jsonl \
  --step_scheduler.max_steps=3 --step_scheduler.num_epochs=1000 \
  --step_scheduler.ckpt_every_steps=3 --step_scheduler.save_checkpoint_every_epoch=false
```

### Super VL GRPO

Use the same [Ray launch and bundled-data overrides](#3-grpo), selecting
`configs/grpo-super.yaml` for LoRA or `configs/grpo-super-full.yaml` for full
decoder training. For production data, run:

```bash
python -m nemotron_stitch.nemo_rl.runner --config configs/grpo-super.yaml
```

### Super VL inference

Use the Super SFT decoder and projector with the Super vLLM plugin by selecting
the corresponding config. Size tensor parallelism for the Super checkpoint.

```bash
/opt/ray_venvs/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker/bin/python \
  ../scripts/infer_prepared.py --config configs/grpo-super.yaml --tensor-parallel-size 8
```

The Super config inherits the shared GRPO batching, context, and memory settings.
Size the upstream policy and generation settings for your hardware. Local
eight-H100 memory and communication overrides stay in qualification runs.

Super writes separate `outputs/super-alignment` and `outputs/super-sft`
artifacts. SFT selects `language_model.` parameters while keeping native vision
and audio towers frozen. Native host-class construction and real Super processor
reasoning have CPU checks. The local eight-H100 test verified native vLLM
profiling with zero image/video/audio limits, allowing deletion of the custom
profiling helper. The subsequent policy weight-refit metadata preparation ran
out of GPU memory before any optimizer updates; this is not a completed Super
GRPO qualification. Full-parameter Super GRPO has not been GPU-qualified.
