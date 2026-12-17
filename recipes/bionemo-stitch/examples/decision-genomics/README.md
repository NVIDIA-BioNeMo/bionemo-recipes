# Read a DNA sequence with Nemotron 3.5 Decision

Which pair of bases occurs more often, G and C or A and T? In
`AGGCTCCG`, six bases are G or C. The first record in [data.json](data.json)
therefore has the answer `GC`. The example computes each label directly from
the sequence and keeps it out of the question.

This smoke test uses eight synthetic training sequences and eight disjoint
test sequences. It teaches how to attach an encoder and compare two stages.
Its accuracy says little about generalization or biological annotation.

## How a decision works

1. [train_dna.py](train_dna.py) one-hot encodes the bases in ACGT order.
   A length T sequence produces a frozen `[T, 4]` feature matrix.
2. [decision_genomics.py](decision_genomics.py) uses AutoModel to render
   a `choice` question with the checkpoint's own template. The state contains
   a single numeric DNA slot. After tokenization we replace that slot with T
   reserved placeholders. The checkpoint's state separator and trailing mask
   remain intact.
3. Stitch projects each feature row to the backbone width of 4,096 and
   scatters the resulting soft tokens into the reserved positions. The
   bidirectional model reads the resulting embeddings in one pass.
4. At each answer mask we compute logits for the supplied option codes only.
   Cross-entropy trains on the correct index. At evaluation the highest logit
   selects the answer. No text generation or output parser is involved.

This follows the [AutoModel Decision guide](https://docs.nvidia.com/nemo/automodel/recipes-e2e-examples/nemotron-3-5-decision)
for prompts, readout and trainability. The example supplies `inputs_embeds`
to the native Decision model because the text recipe consumes token IDs.

## Set up

Run from `recipes/bionemo-stitch` on one node with eight 80 GB GPUs, Docker
with GPU support, Git and the Hugging Face CLI. Allow 60 GB of free disk
space for model files and temporary export weights in addition to the image.
The dedicated image starts from the shared NeMo RL base. It installs
Decision-capable AutoModel and Transformers 5.22.2 in the policy interpreter.

```bash
git clone --filter=blob:none https://github.com/NVIDIA-NeMo/Automodel.git /tmp/decision-automodel
git -C /tmp/decision-automodel checkout 4280c2e855b1f18220db70dad50006f697a95a61
docker build --build-context automodel=/tmp/decision-automodel \
  -f examples/decision-genomics/Dockerfile -t decision-genomics .
hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --revision cb83b363e8cbef0b2345a5f656eee0c5fc820146 --local-dir artifacts/decision
docker run --rm -v "$PWD/artifacts/decision:/base:ro" -e DECISION_BASE=/base \
  decision-genomics python -m pytest -q -p no:cacheprovider
```

The tests use a tiny CPU backbone with the actual tokenizer and decision
contract. They cover ragged scatter, mask placement, frozen parameters and
projector provenance.

## Train and compare

Use a fresh output directory. Each rank handles one example per step. Both
stages use four AdamW updates, global batch eight and seed 42. The short
smoke run uses constant learning rates. Stage 1 trains the projector at
`1e-3` with the entire Decision model frozen. Stage 2 reloads that projector
and trains it together with every backbone layer and the final norm at
`1e-6`. AutoModel's backbone policy keeps both embedding tables frozen.
FSDP2 shards the trainable parameters with FP32 master weights and BF16
computation.

```bash
mkdir -p outputs/decision
for stage in 1 2; do
  docker run --rm --gpus all --ipc=host -e NCCL_NVLS_ENABLE=0 \
    -v "$PWD/artifacts/decision:/base:ro" -v "$PWD/outputs/decision:/output" \
    decision-genomics python -m torch.distributed.run --standalone --nproc-per-node=8 \
    train_dna.py "$stage" --base /base --output /output || exit 1
done
```

Each stage prints accuracy on the same eight held-out sequences. For the
alignment result use the original model with `stage1/projector`. For the
fine-tuned result keep `stage2/backbone` and `stage2/projector` together.
The backbone export alone has no DNA input. Each Stitch sidecar records
the base fingerprint, data checksum, encoder convention and stage.

To use a frozen sequence encoder, change `encode_dna` and `feature_width`
together, update the encoder provenance, and set the span length from the
number of feature rows after pooling. The [genetics example](../genetics/README.md)
shows how to obtain Evo 2 features. Use a new training budget and a separate
held-out set for real data.
