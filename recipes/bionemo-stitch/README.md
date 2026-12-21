# BioNeMo Stitch

BioNeMo Stitch lets a language model answer questions about inputs such as
images, DNA sequences, and molecules. A pretrained encoder reads the input. A
small network called a **projector** translates the encoder's features into
**soft tokens**, vectors the language model can read alongside the words in a
question. For example, a prompt can contain two DNA sequences followed by one
question about both.

You supply the encoder and examples of the questions and answers you care
about. Stitch connects the projector to the language model during training
and carries the trained weights through to inference. STITCH stands for
Soft-Token Integration, Training, Checkpointing, and Hosting.

The examples use small datasets so you can trace one input through training
and inference. For your own task, choose an encoder that captures the features
you need, train on representative questions and answers, and evaluate the
model on a separate benchmark.

## Start here

- **Run the image walkthrough.** Follow a tested path from a frozen CLIP image
  encoder to image inference with Nemotron 3 Nano 4B on one 80 GB GPU. [LLaVA walkthrough](examples/llava/README.md)
- **Explore a scientific example.** See how Nemotron 3.5 Lightning 30B-A3B handles a DNA base-count question or a
  molecule heavy-atom count from raw input to model response.
  [Genetics guide](examples/genetics/README.md) · [Chemistry guide](examples/chemistry/README.md)
- **Use a System 1 decision model.** Give [Nemotron 3.5 Decision](examples/decision-genomics/README.md)
  a new input and score a fixed set of choices in one pass. This Jev-style
  example uses DNA and trains a projector with or without LoRA.
- **Bring your own encoder.** Use the image example as a template to connect
  a new encoder and prepare paired training data. [Adapt the example](examples/llava/quickstart.md)

## The model in one minute

```text
domain input
    |
    v
frozen encoder
    |
    |  features [T, F]
    v
trainable projector
    |
    |  soft tokens [T, H]
    v
reserved positions in the text prompt
    |
    v
Nemotron language model
```

`T` is the number of encoder positions, `F` is the width of each encoder
representation, and `H` is the language model's embedding width. A
token-preserving projector keeps `T`; a resampling projector may emit a
different number of soft tokens. The package's flat scatter contract also
supports different token counts across examples in one batch.

The encoder does not need to return NumPy arrays. Its native result may be a
PyTorch tensor, a byte payload, or a service response. The application data
path decodes that result into the tensor consumed by the projector. Nemotron
Stitch includes a NumPy-backed feature cache for applications that find it
useful, but that cache is not the encoder interface.

## What the package provides

### Projectors and prompt scatter

- Named projectors that map encoder features to the LM embedding width.
- Token-preserving MLP projectors and a fixed-output Perceiver projector for
  3D feature grids.
- Flat feature and token-index contracts for uniform or ragged batches.
- Validation that projected rows land on the correct placeholder tokens and
  have the correct LM width.

Applications can define projector kinds outside this package and register
them before model or artifact construction:

```python
import torch

from bionemo_stitch.projector import Projector, register_projector


class MyProjector(Projector):
    def __init__(self, mm_hidden_size: int, output_size: int, hidden_size: int):
        super().__init__()
        self.mm_hidden_size = mm_hidden_size
        self.output_size = output_size
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(mm_hidden_size, hidden_size),
            torch.nn.GELU(),
            torch.nn.Linear(hidden_size, output_size),
        )

    def reset_parameters(self) -> None:
        for layer in self.layers:
            if hasattr(layer, "reset_parameters"):
                layer.reset_parameters()

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(features)


register_projector("my_projector", MyProjector)
```

The corresponding config uses `kind: my_projector`; all other fields are
passed to the class as keyword arguments, along with the LM's `output_size`.
Registration is process-local, so applications must perform it before loading
the model or a projector artifact in every worker process that constructs the
projector. Built-in kinds cannot be replaced.

### Portable projector artifacts

Projector weights are stored separately from the base model and LoRA weights:

```text
mm-projector.safetensors
mm-projector-manifest.json
```

The manifest records projector configuration, tensor metadata, checksums, and
optional provenance. Artifact loading fails on incompatible structure or a
checksum mismatch. Applications can opt into stricter provenance checks when
they have stable encoder, dataset, or model identities worth enforcing.

### Feature utilities

The `features` package contains reusable encoder registration, chunking,
pooling, content-addressed caching, resumable cache filling, and bounded data
preparation. These utilities are optional. An application with an existing
cache, online encoder, or native binary format can provide its own data-loading
boundary without changing the projector or framework contracts.

A BioNeMo Perception Container runs an encoder as a service and returns
features for each input. The recipe includes the
[`bionemo-perception-client` Python container client](clients/python/README.md).
It provides HTTP clients and a binary tensor-response parser; install it from
`clients/python` in this checkout. See the
[encoder setup](examples/README.md#connect-to-the-encoders) for public images
and service requirements. Application code owns decoding responses into
feature tensors. See the
[container-client guidance](examples/llava/quickstart.md#container-client-optional).

### Framework integration

- **NeMo AutoModel**: out-of-tree model registration, multimodal forward-input
  handling, projector-aware training recipes, trainability policy, optimizer
  configuration, and distributed-checkpoint helpers.
- **NeMo RL**: feature transport, projector loading, policy-worker extensions,
  and rollout wiring for GRPO.
- **vLLM**: plugin construction for either pre-projected soft tokens or
  application-defined encoding inside the worker.
- **Testing**: reusable conformance fixtures for projector construction,
  scatter behavior, artifact round trips, and trainability rules.

Framework imports are lazy. The base package can be imported without NeMo
AutoModel, NeMo RL, or vLLM installed; applications supply versions of those
frameworks that match their runtime.

## What an application provides

BioNeMo Stitch deliberately does not define a universal modality interface.
Each application owns:

- encoder construction, preprocessing, and output decoding;
- dataset access and row normalization;
- prompt text and the number of reserved soft-token positions per input;
- base-model registration and framework configuration;
- rewards, evaluation, and domain-specific qualification; and
- any cache or online-serving behavior that is specific to its encoder.

This keeps modality code out of the package and avoids forcing every encoder
through the same storage format or geometry.

## Training and serving

The encoder stays frozen throughout training. Each stage builds on the previous one.

| Stage                                     | What the model learns                                                                           | What you train                                                                   |
| ----------------------------------------- | ----------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Alignment                                 | Read encoder features alongside the text in a prompt.                                           | The projector.                                                                   |
| Supervised fine-tuning (SFT)              | Answer questions about those inputs by learning from example responses.                         | The projector and either the full decoder or a low-rank adapter (LoRA).          |
| Group relative policy optimization (GRPO) | Favor better answers by generating several responses to a question and comparing their rewards. | The decoder or a LoRA adapter. The examples freeze the SFT projector by default. |

At inference time, the same encoder and trained projector turn a new input
into soft tokens. The language model uses those tokens and the question to
generate an answer. The [example guides](examples/README.md) show how to run
this with vLLM.

## Core contracts

| Boundary             | Contract                                                                                      |
| -------------------- | --------------------------------------------------------------------------------------------- |
| Encoder to projector | Application-decoded PyTorch tensor; token-wise features are normally `[N, F]` or `[B, T, F]`. |
| Projector to LM      | Soft tokens `[N, H]` or `[B, T, H]`, where `H` is the LM embedding width.                     |
| Model forward kwargs | `mm_features__<name>` and optional `mm_token_indices__<name>`.                                |
| Prompt routing       | Each named projector has a distinct placeholder token ID.                                     |
| Flat indices         | Positions index the flattened `[B, S]` token grid and support ragged batches.                 |
| Ownership            | `sidecar` for an independently managed projector or `module` for framework-managed sharding.  |
| Artifacts            | Safetensors weights plus a versioned, checksummed manifest.                                   |

Construction-time and collation-time validation catch most configuration and
geometry mistakes. The final scatter also fails closed rather than silently
placing embeddings at the wrong prompt positions.

## Installation

For the walkthroughs, use the [example container](examples/README.md#build-the-training-environment),
which includes the training and inference frameworks. To use the Stitch library
in your own application, install it from a BioNeMo Recipes checkout:

```bash
cd recipes/bionemo-stitch
python -m pip install -e .
```

To install an immutable BioNeMo Recipes revision without cloning the full repository:

```bash
python -m pip install \
  "bionemo-stitch @ git+https://github.com/NVIDIA-BioNeMo/bionemo-recipes.git@<revision>#subdirectory=recipes/bionemo-stitch"
```

For development, use the checked-in lockfile:

```bash
uv sync --locked  # installs the package and development tools into .venv
```

Base dependencies are PyTorch, safetensors, NumPy, and PyYAML. The framework
extras are intentionally unpinned because NeMo AutoModel, NeMo RL, and vLLM
must come from one mutually compatible runtime stack. The
[`shared example Dockerfile`](examples/Dockerfile) is the qualified reference
environment.

## Package layout

```text
src/bionemo_stitch/
  prompt.py               reserved-token prompt rendering
  lm_config.py            language-model configuration helpers
  contracts.py            forward, ownership, and artifact constants
  provenance.py           canonical metadata and checksums

  projector/              projector implementations, scatter, trainability,
                          and the projector artifact (schema and codec)
  features/               optional encoder, preparation, and cache utilities
  automodel/              NeMo AutoModel integration
  nemo_rl/                NeMo RL policy, rollout, and transport integration
  vllm/                   vLLM plugin and processor construction
  testing/                exported conformance suite
```

## Development

The checkout uses Python 3.12 from `.python-version`; the package continues to
support Python 3.10–3.14. Commit `uv.lock` when changing dependencies with
`uv add` (or `uv add --dev` for development tools). The `uv_build` backend uses
the version in `pyproject.toml`; update it with `uv version --bump patch`. The package
exposes installed metadata as `__version__` (`0+unknown` in an uninstalled
source checkout).

Run the CPU checks and build distributions with:

```bash
uv run --locked pre-commit run --all-files
uv run --locked pytest
uv build
```

The lockfile covers local development. In framework containers, install with
`uv pip install --no-deps .` into the existing runtime; `uv sync` would replace
its framework dependencies.

### CI image

Recipe CI uses a public mirror of NVIDIA's multi-platform NeMo RL nightly
image at `svcbionemo023/bionemo-framework:nemo-rl-ci-9a842983-amd64`, pinned
to digest `sha256:b246d90d969277441bbce418bd895c3f9a4ef5e0ab47587b6f4e0c91ad84af48`.
It contains the qualified NeMo RL, AutoModel, and vLLM environments, so CI
only installs the checked-out package. The mirror is copied verbatim from
`gitlab-master.nvidia.com/dl/joc/nemo-ci/main/rl:latest` to make it accessible
to public Docker Hub consumers and GitHub Actions runners.

Once published, run the same folder-scoped path as CI from the repository root:

```bash
./ci/scripts/recipes_local_test.py recipes/bionemo-stitch
```

The framework seam tests must also run in the pinned environment from
[`examples/Dockerfile`](examples/Dockerfile):

```bash
docker run --rm \
  -v "$PWD:/opt/bionemo-stitch" \
  -w /opt/bionemo-stitch \
  -e PYTHONPATH=/opt/bionemo-stitch/src \
  -e PYTHONDONTWRITEBYTECODE=1 \
  svcbionemo023/bionemo-framework:nemo-rl-ci-9a842983-amd64 \
  /opt/nemo_rl_venv/bin/python -m pytest tests/ -q -p no:cacheprovider
```

See [`AGENTS.md`](AGENTS.md) for repository conventions, the full worker-venv
test matrix, and the rule for documenting framework workarounds. Package
contracts are documented in [the design reference](docs/design.md). Current
upstream limitations are tracked in [`docs/upstream-gaps.md`](docs/upstream-gaps.md).

This recipe imports upstream Stitch commit
`f7d5bea4230807b62d99f026753c079674df1946`,
with BioNeMo-specific CI, packaging, documentation, and topology/refit
admission fixes.

## Full decoder SFT

The shared `ProjectorFinetuneRecipe` can use full decoder training in stage 2.
Omit the AutoModel `peft` section and select the decoder parameter names explicitly:

```yaml
projector:
  train_decoder: true
  trainability_decoder_patterns: ["model.", "lm_head."]
  train_projector: true
```

These example substrings match AutoModel's native Nemotron decoder; inspect
your runtime model's names, which can differ from HF checkpoint keys. Every
selector must match at least one decoder parameter.
Projector and extra-family classification takes precedence. Decoder parameters
retain AutoModel's existing trainability so protected parameters stay frozen;
unnamed parameters remain frozen. Missing decoder matches and models containing
LoRA parameters fail closed. Alignment and default LoRA SFT retain their existing
behavior. The optimizer remains `ProjectorAdamWConfig`; upstream AutoModel owns
full checkpoint serialization. CPU optimizer/recipe tests qualify the selection
contract only: full-model distributed capacity and stage handoffs still require
qualification on the target model and hardware.
