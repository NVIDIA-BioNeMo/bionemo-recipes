# Modality examples

Choose an example based on the input you want to work with and the resources
you have. You can also read each guide alongside its sample records to see
what you would change for your own task.

| Example                                          | What it demonstrates                                                                                             | What you need to run it                                                                             |
| ------------------------------------------------ | ---------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| [LLaVA](llava/README.md)                         | Tested image-to-answer walkthrough with CLIP and Nano 4B.                                                        | Docker with GPU support and one 80 GB GPU.                                                          |
| [Genetics](genetics/README.md)                   | Connect Evo 2 to Lightning and ask a question about one or two DNA sequences.                                    | An Evo 2 endpoint (Hopper GPU for the documented 20B service) and eight GPUs for alignment and SFT. |
| [Decision genomics](decision-genomics/README.md) | Train a DNA projector with or without LoRA for Nemotron 3.5 Decision 8B.                                         | One 80 GB GPU and the Decision example image.                                                       |
| [Chemistry](chemistry/README.md)                 | Connect KERMT to Lightning and count heavy atoms across molecules. The updated example awaits an end-to-end run. | A deployed KERMT endpoint and eight GPUs for alignment and SFT.                                     |

Genetics and chemistry use a separate encoder service during preparation.
Their optional GRPO stage also needs a multi-node Ray cluster. See the
[genetics](genetics/README.md#3-grpo) or [chemistry](chemistry/README.md#3-grpo)
guide for the layout.

The rest of this page covers setup shared by genetics and chemistry. Both
examples bundle eight questions. Open a record and you’ll see the question,
the DNA or molecule it refers to, and the expected answer. During preparation,
the encoder reads each input and its features are saved. During training, the
projector places the corresponding soft tokens where that input appeared in
the conversation.

The eight records let you check that the stages work together. To evaluate
what the model has learned, use separate evaluation data.

## Build the training environment

The single [Dockerfile](Dockerfile) builds one image for LLaVA, genetics, and
chemistry. It installs Stitch, all three example plugins, pytest, RDKit, and
the typed BioNeMo perception client into the pinned NeMo framework interpreters.
It does not reinstall training frameworks. The default base uses BioNeMo's public mirror.
From the BioNeMo `recipes/bionemo-stitch` directory:

```bash
docker build -f examples/Dockerfile \
  -t stitch-examples .
```

Select an example with `-w /opt/stitch/examples/llava`,
`-w /opt/stitch/examples/genetics`, or `-w /opt/stitch/examples/chemistry` when
running the image. LLaVA uses local CLIP; genetics and chemistry use encoder
services. The optional `super` build target selects Transformers 5.18 in every
worker and requires a compatible AutoModel base supplied through `BASE_IMAGE`.
The image applies no framework source patches.

The [Python container client](../clients/python/README.md) is bundled in this
recipe and installed from the local build context. Genetics and chemistry
connect to separately deployed encoder services.

For an existing compatible NeMo environment, install this package and the
selected example with `--no-deps`, install `./clients/python[numpy]` from the
recipe directory, and put the selected example directory on `PYTHONPATH`.

## Connect to the encoders

Set the **base URL** or full `/v1/forward` URL for the selected service:

```bash
export EVO2_URL=http://127.0.0.1:8000
export KERMT_URL=http://127.0.0.1:8003
# Optional for authenticated endpoints; omit for local open services:
# export EVO2_TOKEN=...
# export KERMT_TOKEN=...
```

The client sends tokens as bearer authorization headers. Tokens and endpoint
URLs are not written into feature manifests or caches. Preparation fails on
HTTP errors, invalid checksums, wrong layers/pooling, nonfinite features, or
incompatible geometry. It never substitutes random features.

Use the public [Evo 2 perception container on NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/clara/containers/evo2-embed/-)
for genetics. The 20B profile matches the shipped configs. The first launch
downloads the selected checkpoint into the mounted cache. Run this on a
supported Hopper GPU with enough memory for Evo 2-20B:

```bash
export EVO2_IMAGE=nvcr.io/nvidia/clara/evo2-embed:0.1.0
export EVO2_CACHE_DIR="${EVO2_CACHE_DIR:-$HOME/.cache/bionemo/evo2-embed}"
mkdir -p "$EVO2_CACHE_DIR"
# The container runs as UID 1000. Give it write access to the cache before starting.
docker pull "$EVO2_IMAGE"
docker run --rm --gpus '"device=0"' --shm-size=16g -p 127.0.0.1:8000:8000 \
  -v "$EVO2_CACHE_DIR:/opt/nim/.cache" \
  -e EVO2_MODEL_ID=evo2-20b-1m \
  -e EVO2_EMBEDDINGS_LAYER=decoder.layers.12 "$EVO2_IMAGE"
```

To use the 1B profile, set `EVO2_MODEL_ID=evo2-1b-8k` in the launch command
and follow the [genetics configuration notes](genetics/README.md#setup) to
use 1,920-wide features. Both profiles use layer 12 and window-64 mean pooling
for this recipe.

The public ESM-3 perception image is
`nvcr.io/nvidia/clara/esm3-embed:0.1.0`. It serves protein embeddings and is
listed here for discovery alongside the Evo 2 image. See the
[ESM-3 container on NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/clara/containers/esm3-embed/-).

### KERMT for chemistry

Launch the [KERMT embedding container on NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/clara/containers/kermt-embed)
on a GPU host. It downloads the [KERMT 70M v2 checkpoint](https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/models/kermt-70m-v2)
at startup. Use a dedicated cache directory writable by the container user (UID 1000) to keep the weights between runs.

```bash
export KERMT_CACHE_DIR="$HOME/.cache/bionemo/kermt-embed"
mkdir -p "$KERMT_CACHE_DIR"
sudo chown 1000:1000 "$KERMT_CACHE_DIR"
docker run -d --rm --name kermt --gpus '"device=0"' \
  -p 127.0.0.1:8003:8000 \
  -v "$KERMT_CACHE_DIR:/opt/nim/.cache" \
  nvcr.io/nvidia/clara/kermt-embed:0.1.1
export KERMT_URL=http://127.0.0.1:8003
```

Wait for `curl --fail "$KERMT_URL/v1/health/ready"` to succeed before running
the chemistry example. For an existing deployment, set `KERMT_URL` to its
base URL and set `KERMT_TOKEN` if it requires authentication.

Stop encoder services after cache preparation to free their GPUs for training.

## Prepare and train

Select one example, then open its training shell. Linux host networking lets
this container reach services listening on the host's loopback interface:

```bash
example=genetics  # or chemistry
mkdir -p "examples/$example/artifacts" "examples/$example/outputs"
docker run --rm -it --gpus all --ipc=host --network host --cap-add SYS_PTRACE \
  -e EVO2_URL -e EVO2_TOKEN -e KERMT_URL -e KERMT_TOKEN \
  -v "$PWD/examples/$example/artifacts:/opt/stitch/examples/$example/artifacts" \
  -v "$PWD/examples/$example/outputs:/opt/stitch/examples/$example/outputs" \
  -w "/opt/stitch/examples/$example" stitch-examples
```

Inside the selected example directory, download the base model:

```bash
hf download nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --revision b3caaabed0263651a17dc1f2d4ce97e794f76c44 \
  --local-dir artifacts/models/lightning-30b-bf16
```

Run the preparation command for [genetics](genetics/README.md#setup) or
[chemistry](chemistry/README.md#setup). For the bundled data, this makes eight
encoder requests and saves the features under `artifacts/data/`. The manifest
lists each question once for each training stage, for a total of 24 records.

To use your own questions, pass a JSONL file with `--input`. Use a fresh
directory such as `--output artifacts/data-new` for each new cache and update
the paths in your configs. If you prepared data with an older version of
either example, prepare it again so the saved records include the geometry
that the current processor expects.

Alignment trains the projector while the language model stays frozen. Supervised
fine-tuning (SFT) then trains the projector and decoder together on example
answers. Both stages pack several short records into a single training sample.

The default schedules are sized for full training datasets. For the bundled
questions, create the repeated manifest below and follow the short commands
in the [genetics guide](genetics/README.md#1-alignment) or the
[chemistry guide](chemistry/README.md#1-alignment).

### Bundled-data sanity run

When the eight short records are packed together, there are too few packs to
give every GPU a batch. Run this snippet in the example directory to create a
longer manifest for the eight-GPU check. Each copy has a unique sample ID and
reuses the cached encoder features, so you only need to run preparation once.

```python
import json
from pathlib import Path

source = Path("artifacts/data/manifest.jsonl")
rows = [json.loads(line) for line in source.read_text().splitlines()]
repeated = [
    {**row, "sample_id": f"{row['sample_id']}-sanity-{copy}"}
    for copy in range(256)
    for row in rows
]
source.with_name("manifest-sanity.jsonl").write_text(
    "".join(json.dumps(row) + "\n" for row in repeated)
)
```

Use this repeated view with the alignment and SFT commands in the
[genetics](genetics/README.md#1-alignment) and
[chemistry](chemistry/README.md#1-alignment) guides.

Keep the `--` prefix on each AutoModel override so the parser applies it.
If you change the data, tokenizer, pack size, or GPU count, check that every
rank receives enough microbatches for an optimizer update.

Alignment exports `outputs/alignment/projector/`. SFT loads that artifact and
writes `outputs/sft/projector/`, `outputs/sft/trainability.json`, and decoder
checkpoints under `outputs/sft/checkpoints/`.

## GRPO

After SFT, the model generates several answers to each question. Group
relative policy optimization (GRPO) rewards answers whose final value matches
the reference, such as a base count or a multiple-choice letter. The projector
stays frozen while the language model learns from those scores.

Both examples run GRPO across multiple nodes. Join the nodes to one Ray cluster,
use the same container image and paths for the model, prepared data, and SFT
artifacts on every node, and launch once on the head node.
[NeMo RL cluster setup](https://docs.nvidia.com/nemo/rl/latest/cluster.html)

Follow the example guide for the GPU requirements, training defaults, and
command to run one update on the eight bundled questions.
[Genetics GRPO](genetics/README.md#3-grpo) · [Chemistry GRPO](chemistry/README.md#3-grpo)

## Inference with prepared DNA or SMILES features

The genetics and chemistry inference commands use the same dataset processor,
frozen SFT projectors, and vLLM plugin as GRPO rollouts. The tokenizer comes
from the original model snapshot. The helper generates from the first
prepared GRPO record by default. Use `--record-index` to select another row or
`--tensor-parallel-size` to match your GPU allocation and model memory requirements.

The helper uses vLLM's [Python generation API](https://docs.vllm.ai/en/stable/features/multimodal_inputs/#embedding-inputs)
to send the custom modality's projected tensors with the rendered prompt. To
use a new input, prepare it with the matching perception endpoint and point the
config's manifest and cache paths at that prepared data. For an HTTP service,
the application needs to run the same input preparation and projection before
calling vLLM.
