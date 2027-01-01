# Gemma E2B long-context continuation protocol

**Untrained release candidate — no long-context optimizer steps or live model
scores recorded.** The existing Gemma E2B continuation (25,000 admitted rows,
3,125 optimizer steps, 747 validation rows) is not overwritten. No inference-only
configuration change is characterized as training.

## Model and context geometry

I reused the repository's native Gemma chat-template and offset-based
assistant-only loss, including exactly one closing token per assistant turn.
The new runner starts from the exact previously trained **adapter checkpoint**,
not GGUF or unadapted Gemma. It follows the pinned E2B Unsloth BnB base revision
`0ae102ac289cc3f17500a607ad817849778b8ba7`, pinned tokenizer and canonical
system prompt. The full parent checkpoint digest is
`f95931ed0ace1094c0ffc5f64f9f97141adc54dd119cb71c188c95d2ea5a65ca`
as recorded by the previous continuation. The local archive must match that
digest and contain exactly one complete LoRA adapter pair. If the prior file
is not a supported archive or is unavailable, stop; do not reconstruct
its lineage or substitute another adapter.

I independently queried the [exact public snapshot metadata](https://huggingface.co/api/models/unsloth/gemma-4-E2B-it-unsloth-bnb-4bit/revision/0ae102ac289cc3f17500a607ad817849778b8ba7?blobs=true)
and pinned the three weights, text tokenizer and all runtime metadata sizes
and digests. [Exact config](https://huggingface.co/unsloth/gemma-4-E2B-it-unsloth-bnb-4bit/blob/0ae102ac289cc3f17500a607ad817849778b8ba7/config.json)
confirms a native 131,072-position ceiling, 35 layers with mixed
sliding/full attention, sliding window 512, proportional RoPE with theta
1,000,000 for global attention and default RoPE theta 10,000 for sliding
attention. **No RoPE extrapolation or theta mutation is needed within that
native geometry.** A 128K context claim still requires measured training and
generation on compatible hardware; advertised context is not sufficient.

| Independent candidate stage | Token budget | Minimum single CUDA device total/free VRAM |
| --- | ---: | ---: |
| Local pilot | 8,192 | 24/22 GiB |
| Extended pilot | 32,768 | 48/46 GiB |
| Agent context | 65,536 | 80/78 GiB |
| Max native context | 131,072 | 144/142 GiB |

These are conservative admission floors, not measured fit guarantees. A
GPU forward/backward pass can still fail at the selected stage; preserve
the checkpoint and report the real error. A 16 GiB T4 cannot qualify for the
64K/128K stages. Do not acquire paid hardware or upload private examples
without permission.

## Setup and reproducible inputs

Use an isolated Python 3.11/3.12 environment on an authorized CUDA host,
with a supported GPU driver. The dependency pins use the existing verified
Gemma trainer stack; the selected-logit training path and native kernels remain
unqualified until a real GPU step passes. No package installation occurs in
CI or runtime chat.

```sh
python3 -m venv /absolute/path/keye-long-context-env
. /absolute/path/keye-long-context-env/bin/activate
python -m pip install -r scripts/gemma4-e2b-long-context-requirements.txt
python -m training.gemma4_long_context preflight --context 65536
```

Supply three local owner-controlled inputs outside the repository:

- `BASE`: materialized exact public model revision, regular files only,
  containing the ten entries in `snapshot_files` of
  `training/experiments/gemma4_e2b_long_context.json`. A complete file
  SHA-256 manifest is also required. Hash the local files, but the runner
  independently compares the pinned upstream file digests.
- `PARENT_CHECKPOINT`: exact previously published final checkpoint artifact
  (ZIP or TAR). Do not substitute the GGUF exports for adapter weights.
- `PARENT_DATA`: the **actual screened** `train.jsonl` and
  `validation.jsonl` (25,000/747) and the original audited manifest
  reissued in the following shape. Source LR and BnB compute dtype must be
  taken from the private prior runner/metadata, not guessed. Existing
  parent checkpoint/optimizer metadata is required to establish protocol;
  the new continuation starts a new one-epoch schedule from the trained
  adapter, not from a fabricated old optimizer cursor. The same LoRA rank,
  target modules, alpha/dropout, NF4 double quantization, prior precision,
  seed 42, micro-batch 1 and accumulation 8 are retained.

Parent data manifest shape (replace placeholders with verified values):

```json
{
  "checkpoint_sha256": "f95931ed0ace1094c0ffc5f64f9f97141adc54dd119cb71c188c95d2ea5a65ca",
  "files": {
    "train.jsonl": {"records": 25000, "sha256": "<actual screened train digest>"},
    "validation.jsonl": {"records": 747, "sha256": "<actual screened validation digest>"}
  },
  "protocol": {
    "base_model": "unsloth/gemma-4-E2B-it-unsloth-bnb-4bit",
    "base_revision": "0ae102ac289cc3f17500a607ad817849778b8ba7",
    "seed": 42,
    "micro_batch_size": 1,
    "gradient_accumulation_steps": 8,
    "epochs": 1,
    "lora_rank": 8,
    "learning_rate": "<actual numeric prior LR>",
    "compute_dtype": "<actual float32 or bfloat16>"
  }
}
```

Do not recreate a screened parent dataset from public or holdout examples.
The manifest's hashes must come from the prior admitted data evidence. Private
artifacts, approval files and real model outputs stay outside Git.

Base manifest creation, after independently obtaining the exact revision:

```sh
python - "$BASE" "$BASE_MANIFEST" <<'PY'
import hashlib, json, sys
from pathlib import Path
root, out = map(Path, sys.argv[1:])
cfg = json.loads(Path("training/experiments/gemma4_e2b_long_context.json").read_text())
digests = {}
for name in cfg["snapshot_files"]:
    with (root / name).open("rb") as stream:
        digests[name] = hashlib.file_digest(stream, "sha256").hexdigest()
with out.open("x") as stream:
    json.dump({"model": cfg["base_model"], "revision": cfg["base_revision"], "files": digests}, stream)
PY
```

## Prepare, train and evaluate

The 24 deterministic [recipes](../../datasets/keye-gemma-long-context-v1/README.md)
span needle and multi-document tasks and early/middle/late positions in
each split. The generator uses actual native token counts to produce sequences
between approximately 80% and 95% of the selected context (with generation
headroom), and adds 16 deterministic leak-free replay examples from the
previously screened training set. The small 28-row candidate is a curriculum
pilot; not sufficient by itself for broad production gains. It refuses
truncation, duplicates, protected validation overlap and absent supervision.
It creates a new checksummed immutable corpus with holdout cases never in
optimizer batches; changing any recipe, data, model or stage invalidates
checkpoint identity.

```sh
python -m training.gemma4_long_context prepare --context 65536 \
  --base "$BASE" --base-manifest "$BASE_MANIFEST" \
  --parent-data "$PARENT_DATA" --parent-manifest "$PARENT_MANIFEST" \
  --dataset "$LONG_DATA"

python -m training.gemma4_long_context train --context 65536 \
  --base "$BASE" --base-manifest "$BASE_MANIFEST" \
  --parent-data "$PARENT_DATA" --parent-manifest "$PARENT_MANIFEST" \
  --parent-checkpoint "$PARENT_CHECKPOINT" --dataset "$LONG_DATA" --output "$RUN"

python -m training.gemma4_long_context evaluate --context 65536 \
  --base "$BASE" --base-manifest "$BASE_MANIFEST" \
  --parent-data "$PARENT_DATA" --parent-manifest "$PARENT_MANIFEST" \
  --parent-checkpoint "$PARENT_CHECKPOINT" --dataset "$LONG_DATA" --output "$RUN"
```

Train/evaluate require the explicit subcommand; no network, no implicit
download, no fallback to another model and no auto-promotion. The run uses
the existing repository's checked checkpoint helpers and optimizer-only
assistant loss with selected predecessor logits (the same shifted-token
cross-entropy objective, avoiding dense 128K-by-vocabulary logits).
The exact native model must expose selected-logit support; invalid shapes,
unexpected trainable parameters, missing/zero/nonfinite gradients or
hardware failures abort. New optimizer checkpoints are atomically saved
with full identity, exact adapter/optimizer hashes and cursor; resume only
from a matching run. Successful final adapter and report are published
together. Evaluation compares the same frozen cases against unadapted base,
existing parent, and newly continued adapter with exact-match scores per
task and position. Fixture scoring is not independent live accuracy.
Do not tune on these holdout cases; use a separate newly authored external
holdout for confirmation.

For 128K, use a separate private corpus/output and repeat all commands with
`--context 131072`; each stage starts from the same pinned prior trained
model, and is evaluated independently rather than silently changing the
active runtime's verified window. A context-qualified adapter must still
be merged against the exact high-precision compatible base and re-exported
with the repository's pinned GGUF process before any serving benchmark
or runtime promotion. The active Q4/Q5 files remain unchanged.

## Verification and remaining release gate

```sh
python -B -m unittest training.test_gemma4_long_context eval.test_gemma_long_context -v
python -B -m unittest discover -s training -v
python -B -m unittest discover -s eval -v
```

Ten new offline tests passed (recipe coverage, measured fixture tokenization,
assistant closing-token masking, native geometry, checkpoint digest and
safe extraction, prior protocol checks, evaluated adapter lineage, immutable dataset, blocked preflight,
exact-match task and category evaluation). Existing training/evaluation
discovery also passed. The cloud preflight exits 2: Torch, Transformers,
PEFT, bitsandbytes and Accelerate are absent from the normal environment,
CUDA hardware is unavailable, and the private screened parent data/checkpoint
are not available here. No actual new adapter, loss curve, long-context
model score, throughput improvement or production release is claimed.
### Actual pinned tokenizer audit (CPU only)

I downloaded only the six public text/processor metadata files from the exact
revision and independently verified their pinned sizes/hashes. In an
isolated Transformers 5.27.1 / Tokenizers 0.23.3 environment, no model
weights were loaded. Four selected synthetic examples rendered with the
native template and exact assistant-offset/turn-closing-token check:

| Stage | Case | Actual tokens | Supervised tokens |
| ---: | --- | ---: | ---: |
| 65,536 | train needle, early | 62,107 | 16 |
| 65,536 | holdout multi-document, middle | 62,101 | 32 |
| 131,072 | train needle, early | 124,358 | 16 |
| 131,072 | holdout multi-document, middle | 124,362 | 32 |

The synthetic holdout rows were only tokenized, not generated or scored and
not used to adjust training. Intermediate tokenizer-only length probes can
exceed the native ceiling and report a tokenizer warning; the final encoded
row must fit the stage budget and preserve complete labels. This establishes
four actual tokenization checks, not long-context model capability, a
materialized complete corpus, backward-pass fit or trained quality improvement.

No paid resources were used. Roll back by discarding the unpromoted private
run and retaining the existing exact Q4/Q5 runtime profiles.
