# Qwen3-4B multilingual QLoRA experiment

For KEYE V1 see [the pilot report](../reports/runtime/keye-v1-baseline.md) and [the current candidate procedure](../reports/runtime/keye-v1-release.md#resume-on-cuda). I retain the original plan below for historical reproduction. Its data uses a previous system role and requires a separate verified build before reuse.

## Change and motivation

The 0.6B experiments could not reliably handle multilingual dialogue after SFT
and two DPO attempts. The larger 4B non-thinking checkpoint had better raw
language/context ability but truncation, factual and formatting failures.
Test whether a **single supervised multi-turn adaptation** on the new
multilingual corpus improves actual conversation quality on the *same* 4B
parent, rather than doing another DPO loop on the weak 0.6B.

Base: [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507),
Apache-2.0. Exact [revision](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554):
`cdbee75f17c01a7cc42f958dc650907174af0554`. Weight shards and tokenizer file
fingerprints come from official [repository metadata](https://huggingface.co/api/models/Qwen/Qwen3-4B-Instruct-2507/revision/cdbee75f17c01a7cc42f958dc650907174af0554?blobs=true).
The implementation verifies every allowed model object before loading it, uses
safetensors only and does not execute remote model repository code.

Train/validation/holdout are separate JSONL files with alternating user and
assistant messages, group IDs, language, category and provenance. The manifest's
record counts and hashes are mandatory. The runner rejects duplicate normalized
user histories, split-crossing groups, user-supplied role markers, modified
manifests/data and unexpected template/EOS before optimization. It verifies
holdout integrity but never tokenizes or optimizes against it. Sources and
licenses are recorded by the dataset builder. Use the shared system prompt at
training/evaluation, with its digest recorded. All assistant answers and closing
EOS tokens contribute to loss; user prompts, system and role headers do not.
There is no destructive truncation; overlength examples are excluded and listed
by language, and the run stops if any train/validation language retains less
than 85% of examples.

## Reproducible execution

This laptop is an Intel Mac; CUDA is unavailable. No Kaggle CLI/config credential
was detected. These files **prepare** a future GPU run; no GPU optimization or
GPU generation has been performed. Free Colab or Kaggle sessions may provide a
GPU without charge but allocation and quota are not guaranteed. Verify the
device before downloading the full checkpoint. Never enable a paid accelerator,
upgrade a subscription, publish a notebook/data/adapter, or upload the private
repository or private conversations as part of this workflow.

Use a permitted isolated free CUDA environment (Python 3.11, compatible CUDA
driver and NVIDIA GPU with at least 14 GiB visible VRAM). Bring only the reviewed
training/evaluation scripts and their minimal shared prompt dependencies, and the
approved synthetic/licensed dataset files, not the private repository, API keys,
logs or personal messages. The full parent checkpoint is roughly 8 GB before
quantization; allow extra disk for the environment and adapter. Use the official
PyTorch CUDA wheel for the matching driver and pinned Torch version. Example
environment commands (direct dependency pins; transitive resolution must be
checked and captured on the GPU host):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r scripts/qwen3-4b-cuda-requirements.txt
python -m pip check
python -m pip list --format=json
python -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_properties(0))'
```

Audit the resolved dependency versions before using the environment. Do not
substitute an unreviewed floating version or enable a paid fallback if the GPU
is unavailable. GPU compatibility has not yet been executed end to end.

Use the reviewed dataset version described by the [pre-training audit](PRETRAINING_AUDIT_2026_12_24.md), not the older GPU bundle or screened-only snapshot. First integrity-check
and tokenize the training and validation set without downloading model weights
(tokenizer-only mode works on CPU):

```bash
DATA=.cache/analyst-tech-merged-v1
python src/train_qwen3_4b.py check-data --data "$DATA"
python src/train_qwen3_4b.py check-batch --data "$DATA" --max-length 2048 --cache .cache/analyst-tokenizer --offline
```

Run a bounded GPU pilot under a unique local ignored run directory. The default
2,048-row cap keeps every retained authored row and all represented language
labels. The sampler recognizes Aya instructions and OASST1/OASST2 dialogue
imports by their matching source/category pair. Authored categories remain mandatory. The one independently verified
manually curated OASST1 transcript in the tracked corpus is accepted only
when its full canonical generated-row hash matches the pinned review identity;
all other known source/category mismatches and repeated groups fail closed.
Group IDs and complete normalized user-history signatures must be unique.

Match missing languages to import families first to maximize mandatory
coverage without consuming unnecessary slots, preferring genuine multi-turn
rows within the matched source. Then retain at least one eligible row from
every remaining available imported family. An infeasible cap refuses to run
instead of silently omitting a language, curated row, or approved import. The remaining slots aim for at least half
actual multi-turn paths (including authored conversations), **not** rows
whose category merely says dialogue. For OASST1/OASST2 and other imported
paths, source and language balancing favors the currently least represented
eligible family and language; seeded queues are sampled without replacement.
If there are too few multi-turn paths, retain all available paths possible
after mandatory coverage and fill the remaining pilot with single turns. If
single-turn supply runs out, fill from remaining multi-turn rows. This is a
target, not a promise to manufacture or replay data to hit 50%.

The full dataset is validated and tokenized before selection. **Dataset size,
actual sample size, available and selected multi-turn counts and their sources,
50% target/shortfall, selected category counts, language counts and ordered
group digest are reported separately.** A changed sampling policy changes the
pilot identity; older experiment outputs are not evidence for the new pilot.
Use `--max-train-examples 0` only after measuring pilot compute and quality and
confirming enough free-session capacity. The
runner downloads only public model files with implicit tokens disabled;
`--offline` uses already cached files and fails if unavailable. Exact seed and
settings are part of the report. No loss or checkpoint is reported on failure.

```bash
python src/train_qwen3_4b.py train --data "$DATA" \
  --output runs/qwen3-4b-sft-v1 --seed 42 --epochs 1 \
  --max-length 2048 --lr 0.00008 --accumulate 16 --max-train-examples 2048
```

QLoRA uses NF4 double quantization, CUDA-only loading, BF16 on supported
hardware (FP16 otherwise), adapter-only rank 16, alpha 32, dropout .05 over
attention q/k/v/o, gradient checkpointing, AdamW, supervised-token-weighted
gradient accumulation and finite gradient/loss checks. CUDA kernel behavior may
not be bit-exact across GPU types. The runner records base/data/system/code
hashes, exact resolved packages, adapter hashes, per-language retention and
validation/training loss. It never writes to the interactive checkpoint registry.

After training, conduct full held-out generation in a separate invocation,
never selecting a checkpoint by looking at holdout output. Reuse that run's
exact dataset, parent, compute dtype and shared prompt:

```bash
python src/evaluate_qwen3_4b.py --data "$DATA" \
  --run runs/qwen3-4b-sft-v1 --output runs/qwen3-4b-sft-v1/dialogues.json \
  --context 2048 --max-new-tokens 128
```

This verifies adapter and parent identity and runs independent base/tuned
dialogues, using their own generated answers for subsequent context, never
feeding reference answers back to the model. It records raw output, reference
transcript, finish reason, latency and tokens for matched prompts. All holdout
languages are included; `--per-language 1` is only an explicitly labeled
diagnostic, not evaluation completion. Per-language counts and latencies are
reported separately. No automatic semantic score or promotion decision is made.

## Experimental chat identity

The explicit `./run.sh keye-chat` runtime identifies itself as KEYE V1,
built and fine-tuned by Reyansh Dixit on the Qwen3-4B-Instruct-2507
pretrained base. A runtime-only system instruction reinforces that identity;
common standalone identity questions use the known attribution rather than
asking the model to guess it. For mixed requests with a recognized identity
prefix, attribution is resolved separately and the remaining task goes through
model inference. The existing privacy and prompt guards run on the full input
and the remaining task before generation. The canonical training
and held-out prompt, dataset, adapter hash, and promotion decision stay intact.
This is a runtime correction, not a retraining or semantic evaluation result.

## Metrics and verification

Pre-register settings above and report overall and each represented language:
greeting, naturalness, context retention/corrections, grounded recall, factual
truth, uncertainty, prompt-injection boundaries, instruction hierarchy,
formatting, repetition and finish reasons. Have independent review of the raw
paired outputs; do not call synthetic answers human gold labels. Validation
loss is not semantic accuracy. Software unit tests are prerequisite only.

The model candidate remains unpromoted unless measured evidence satisfies the
existing release gate, including at least 100 reviewed semantic cases (90%
pass), 30 reviewed security cases (no critical failures), 98% formatting, the
per-language functional minimum and no regression in grounded multi-turn
behavior. If any eligible language lacks comparable review, explicitly record
it as unverified. Compare latency and token caps at identical decoding and
hardware; require no material regression (pre-registered diagnostic threshold
10% p50/p95 relative to the parent) while preserving output quality. Full
operational load, recovery and security evidence is separate.

## Residual risk and uncertainty

There is no live GPU test, no fine-tuned 4B checkpoint, no measured semantic
quality gain, no assurance a free provider can schedule a GPU, and no assurance
of universal language fluency. Longer dialogs may be excluded at 1,024-token
training context, and small/imbalanced language sets may fail to generalize.
Template/role validation prevents malformed input, not all prompt injection;
the model cannot itself establish a trust boundary. Weight/code checks detect
changes against pinned fingerprints but cannot guarantee all dependencies are
safe. Reservoir data may contain subtle misinformation, near duplicates or
license issues despite filtering; review and independent test remain required.

## Rollback path

No service rollout and no registry or existing checkpoint modifications.
Keep the previous main revision `9976cbc39f8294243484213367fdc6aaf129ccae`
and existing checksum-verified baseline artifacts. New run directory must not
already exist. If training fails or evaluation regresses, preserve failed run
metadata independently, leave runtime selection unchanged, and document the
decision. To undo this implementation after merge, revert its PR via a new
reviewed PR and CI, not a direct push. No deployment rollback is required.

## Decision and acceptance criteria

Implementation review pending integration; GPU training and semantic/latency
evaluation are **INCONCLUSIVE / NOT RUN**. Model status **NOT PROMOTED**.
Training success requires finite loss throughout, an intact independently
verified adapter and complete report. That alone does not constitute model
quality improvement. Stop on invalid provenance, inadequate per-language data
retention, nonfinite loss, memory exhaustion or unavailable GPU. Do not resume
a blind run after these failures; investigate and document the failure first.
