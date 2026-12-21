# Multimodal decisions with Nemotron 3.5 Decision

Imagine asking “Which button is highlighted?” with two possible answers,
`Save` and `Cancel`. A **System 1 decision model** takes the evidence, the
question and the allowed answers together. In a single forward pass it
scores every choice. Your application can pick the highest score directly,
without generating or parsing an answer.

In [Nemotron 3.5 Decision 8B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16),
the evidence is called the **state**. For a choice question, the model's
template assigns a single-token code to each answer and ends the prompt with a
special **mask** token. The model reads the entire prompt in both
directions. Its output layer uses the vector at the mask to score the
answer codes. You supply the choices in plain language.

## From a screenshot to a DNA sequence

A screenshot could supply the evidence for the button question.
[OneJev](https://github.com/OmniJev/OneJev) is an example of a decision
model that accepts images alongside text. One way to add images to a text
model is to have a vision encoder turn patches of the image into vectors.
A trainable **projector** maps each vector to the width of a text embedding.
The resulting **soft tokens** occupy positions alongside the words in the
prompt. The [LLaVA walkthrough](../llava/README.md) shows this input path.

BioNeMo Stitch lets us use the same idea with a different encoder while
keeping Decision's own answer scoring. The DNA sequence goes to the DNA
encoder. The question and choices go to Decision's tokenizer. Stitch runs
the projector and replaces only the reserved positions in the state with
soft tokens. Decision sees one sequence and scores all the choices together.

![A DNA encoder and Stitch projector fill the state. Nemotron embeds the question and choices, reads the combined prompt and scores A and B at the mask.](decision-flow.svg)

The runnable example uses one-hot vectors so you can trace a prediction
on one 80 GB GPU. [Using a frozen Evo 2 encoder](#use-a-frozen-dna-encoder)
changes the feature source and projector input width. Both paths use the
same Decision template and answer head. You can train the projector alone
or train it alongside a rank-32 LoRA adapter from the first update.

## Follow one question

Which pair of bases occurs more often in `AGGCTCCG`, G and C or A and T?
Six of the eight bases are G or C. A correct prediction for the first
sequence in [data.json](data.json) is therefore `GC`.

Start in [train_dna.py](train_dna.py). `encode_dna` turns the eight bases
into eight one-hot vectors in ACGT order. It also counts the bases to compute
the target. Only the features and this question go into the model.

```json
{
  "type": "choice",
  "instructions": "Which pair of bases occurs more often in this DNA sequence?",
  "criteria": {"GC": "G and C together", "AT": "A and T together"}
}
```

### Where do the DNA vectors go?

[prepare_dna_prompt](decision_genomics.py) calls AutoModel's
`prepare_question` with the question above and a temporary state
`{"DNA": 0}`. The checkpoint's template renders the following content
inside the user turn. Whitespace is expanded here for readability.

```text
{"state": {"DNA": 0}<SPECIAL_101>,
 "question": "Which pair of bases occurs more often in this DNA sequence?",
 "options": [
   {"code": "A", "label": "GC", "meaning": "G and C together"},
   {"code": "B", "label": "AT", "meaning": "A and T together"}
 ]}
```

The zero marks a position, and `<SPECIAL_101>` closes the state. The
tokenizer escapes control tokens in user text, so we insert the DNA slots
**after** tokenization. The helper searches only before the separator,
replaces the single zero with eight copies of reserved token ID 32 and
restores the answer mask that `prepare_question` strips from the end.
A zero in an option stays untouched.

The resulting `DNAPrompt` holds the token IDs, the original feature matrix
and the ordered option codes and labels. The projector runs during the
forward pass so gradients can reach it.

### How does the model choose an answer?

1. In [decision_genomics.py](decision_genomics.py), `build_multimodal_host`
   adds a DNA input to AutoModel's
   `NemotronForDecision`. Pass token IDs and `mm_features__dna` to the model.
   Stitch projects each feature row and replaces the embedding at its slot.
2. The encoder reads the full sequence bidirectionally. When lengths differ,
   `score_options` takes each sequence's own final mask position before
   right padding.
3. Decision's frozen vocabulary head supplies the rows for codes `A` and `B`.
   Multiplying those rows by the mask vector gives two logits. Cross-entropy
   uses target index 0 for this example. At inference the winning index maps
   back to `GC` or `AT` through `prompt.labels`. For example, if the score
   for `A` exceeds the score for `B`, the application returns `GC`.

## Build and test

Run from `recipes/bionemo-stitch` with Docker, GPU support, Git and the
Hugging Face CLI. The dedicated [Dockerfile](Dockerfile) uses the shared
NeMo RL base at `9a842983` and installs a Decision-capable AutoModel and
Transformers 5.22.2 in the policy worker environment.

```bash
git clone --filter=blob:none https://github.com/NVIDIA-NeMo/Automodel.git /tmp/decision-automodel
git -C /tmp/decision-automodel checkout 4280c2e855b1f18220db70dad50006f697a95a61
docker build --build-context automodel=/tmp/decision-automodel \
  -f examples/decision-genomics/Dockerfile -t decision-genomics .
hf download nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16 \
  --revision cb83b363e8cbef0b2345a5f656eee0c5fc820146 --local-dir artifacts/decision
docker run --rm --gpus device=0 --ipc=host \
  -v "$PWD/artifacts/decision:/base:ro" -e DECISION_BASE=/base \
  decision-genomics python -m pytest -q -p no:cacheprovider
```

The [tests](test_decision_genomics.py) trace token placement, compare
padded option scores with the native vocabulary head and check which
weights receive gradients. They also reload the trained projector and
adapter into a fresh model and compare logits.

## Train and reload

Use a fresh output directory for each run. Both start from the same
pretrained weights and the same initial projector. Neither depends on
the other. The base weights, embedding table and answer head stay frozen.

```bash
mkdir -p outputs/decision
run_decision_example() {
  docker run --rm --gpus device=0 --ipc=host \
    --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -v "$PWD/artifacts/decision:/base:ro" -v "$PWD/outputs/decision:/output" \
    decision-genomics python train_dna.py --base /base "$@"
}

# Train the projector alone.
run_decision_example --output /output/projector

# Train the projector and adapter together from the first step.
run_decision_example --output /output/joint --lora

# Recreate each model in a fresh process and evaluate the same test sequences.
run_decision_example --output /output/projector --eval-only
run_decision_example --output /output/joint --lora --eval-only
```

Stitch holds the projector outside the original model's parameter tree.
This keeps the base checkpoint load independent of the newly initialized
DNA weights. `configure_trainable_parameters` selects projector-only
training (stage 1) or joint training (stage 2). Here those numbers select
which parameters can change. They impose no training order. A single
replica fits on the GPU, so the script needs no distributed launcher or
parameter sharding. The AutoModel loader is called
`NeMoAutoModelForCausalLM` but the registered architecture is Decision.
It loads the bidirectional encoder and its masked answer head.

Each output directory is a Stitch artifact. Keep the manifest, projector
and any `extra/` adapter tensors together. Reload checks the base model,
data, encoder, question, adapter configuration and tensor checksums.
Changing the vocabulary can change which rows score the choices even
when the model weights match. Reload therefore rejects missing or
mismatched tokenizer checksums. Use the same `--lora` setting for
training and reload.

### Smoke test

The eight training sequences form one batch. Each run takes 12 AdamW steps
with a three-step linear warmup from 25% of the target rates. The projector
uses `3e-4` and the optional adapter uses `1e-4`. LoRA targets the query,
key, value and output projections and the gate, up and down projections in
all 34 layers, with rank 32, alpha 64 and zero dropout. Seed 42 initializes
the adapter and seed 104 initializes the projector. The final LayerNorm
gain starts at 0.0112, near the scale of the checkpoint's text embeddings.

On one H100 80 GB per run with the pinned checkpoint, the projector-only
model answered 8 of 8 held-out examples correctly. The joint model answered
7 of 8 correctly. This is a wiring check on synthetic base counts. Eight
examples cannot establish which training strategy generalizes better or
measure gene annotation quality.

## Use a frozen DNA encoder

The [genetics example](../genetics/README.md) shows how to obtain features
from a frozen Evo 2 20B encoder. It reads layer 12 and averages each window
of 64 bases. The **number of feature rows** determines the number of slots.

| Feature source          | Input     | Features    | Soft tokens |
| ----------------------- | --------- | ----------- | ----------- |
| One-hot (this example)  | 8 bases   | `[8, 4]`    | `[8, 4096]` |
| Evo 2 20B (alternative) | 512 bases | `[8, 8192]` | `[8, 4096]` |

To adapt this script, replace the one-hot matrix in `encode_dna` with the
pooled features and set `mm_hidden_size` in `load_model` to 8192. Train a
new projector for that width. Record the encoder revision, layer and
pooling rule in the artifact so reload can verify the same feature source.
