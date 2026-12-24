# Task 4: reviewed technical dataset merge

## Change and motivation

Use only the frozen Task 1 exact-system reviewed multilingual candidate and the 30 Task 3 reviewed technical QA pairs. Do not incorporate the 900 staged expansion candidates or legacy/DPO/evaluation rows into SFT. The raw/licensed research corpus and review provenance stay separate from system/user/assistant training fields.

The versioned builder verifies both pinned input manifest hashes, every JSONL and baseline Parquet checksum, exact system role, schema, normalized history, split group identity and new exact message overlap. It appends reviewed train and validation records to their respective previous partitions, preserving all previous assignments and the holdout bytes. No old validation or holdout examples are moved into training. New technical documents are disjoint by source between train and validation.

A reviewed example about `add_generation_prompt` contained a literal ChatML control token. The builder replaces only that exact pinned answer with an equivalent plain-language description; the original evidence and transformation remain in the provenance sidecar. All other examples are unmodified. The strict five-field baseline row schema is retained, with provenance stored separately. Parquet retains the `record_json` schema. `val.jsonl` and `val.parquet` are byte-identical aliases of the canonical `validation.*` files.

## Reproducible entry points

Install PyArrow 21.0.0 and the pinned Qwen tokenizer dependencies. For CPU batch verification install the official PyTorch 2.8.0 CPU wheel:

```bash
python -m pip install pyarrow==21.0.0 transformers==4.55.4
python -m pip install torch==2.8.0+cpu --index-url https://download.pytorch.org/whl/cpu
# Materialize the Task 1 snapshot first, or extract the previously delivered private archive.
python src/merge_technical_dataset.py
python src/train_qwen3_4b.py check-data
python src/train_qwen3_4b.py check-batch --cache .cache/analyst-tokenizer --offline
```

The default training config is `config/qwen3-4b-training.json` and binds the exact canonical prompt by version and SHA-256. The runner default dataset is `.cache/analyst-tech-merged-v1`; explicit legacy `--data` paths remain supported if the exact prompt migration is present. The builder refuses to overwrite any existing snapshot. To reproduce independently choose a new `--output` path and compare manifests and split hashes. The private generated dataset is not committed to GitHub; download the private archive into the project or reproduce it locally.

### Sampling policy

For the default 2,048-example pilot, reserve every eligible curated record, including all 19 reviewed technical training rows, and preserve all represented languages and approved import families. Apply positive relative source weights Aya 1, OASST1 2, OASST2 2 when choosing least-represented import families; per-language coverage and genuine multi-turn priority remain mandatory. No data duplication/oversampling or fabricated turns; the realized mix is supply-limited. A full-data run uses all eligible rows once. Selection report records realized family and technical counts, total/supervised token counts and group digest. The weighted sampler and configuration must match the merge manifest; technical rows cannot silently be excluded.

The CPU batch check uses the actual pinned fast tokenizer, exact assistant-content/EOS masks, the real sampler, and the same tensor collator as CUDA training. A PyTorch DataLoader loads one selected technical row. It checks aligned input IDs, labels and attention masks without loading model weights, evaluating holdout or taking optimizer steps.

## Residual risk and uncertainty

No actual fine-tuning or production-readiness claim; 30 English technical examples are a small addition, not comprehensive expertise. Existing multilingual coverage and historical evaluation limitations still apply. Pattern-based safety/PII checks and approximate MinHash cannot establish absence of all harmful or duplicate content. No new holdout quality evaluation has been performed. Free GPU capacity and training authorization remain separate blockers.

## Rollback path

Revert this PR to restore the former trainer invocation; use the frozen Task 1 snapshot explicitly. No original dataset or model is modified. Do not promote any adapter without independent quality/latency gates.

## Decision and acceptance criteria

Exact canonical system on all rows, unchanged holdout, source-distinct technical splits, unchanged old row schema, pinned manifests, complete token retention, successful batch validation and green CI. Dataset preparation only; GPU training remains on hold.

## Metrics and verification

Actual final snapshot: 25,267 train, 764 validation, 756 frozen holdout, total 26,787 canonical system roles. All train and validation records fit 2,048 tokens; holdout was integrity-checked only. Full train input tokens 9,666,714 (2,786,386 supervised), validation input tokens 292,078 (84,651 supervised); 30 technical rows contain 8,329 input tokens including the repeated system prompt and 1,144 supervised tokens. The 2,048-row pilot selected all 19 technical rows, 1,710 Aya, 220 OASST1, 19 OASST2 and 99 curated rows in total (including technical); 798,253 input tokens and 241,650 supervised tokens. Existing 71 language labels are preserved. The actual CPU trainer DataLoader passed with tensors of shape [1, 260], 25 supervised tokens, zero schema errors, no weights loaded or optimizer steps. The identical split hashes and final config were rechecked after regenerating the merged manifest to preserve all baseline metadata. Twenty-four focused unit tests passed. See `reports/technical-merged-preflight.json` and `reports/technical-merged-manifest.json`.
