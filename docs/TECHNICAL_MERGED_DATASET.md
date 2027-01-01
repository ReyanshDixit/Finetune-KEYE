# Task 4: reviewed technical dataset merge

## Change and motivation

Use only the frozen Task 1 exact-system reviewed multilingual candidate and the 30 Task 3 reviewed technical QA pairs. Do not incorporate the 900 staged expansion candidates or legacy/DPO/evaluation rows into SFT. The raw/licensed research corpus and review provenance stay separate from system/user/assistant training fields.

The versioned builder verifies both pinned input manifest hashes, every JSONL and baseline Parquet checksum, exact system role, schema, normalized history, split group identity and new exact message overlap. It appends reviewed train and validation records to their respective previous partitions, preserving all previous assignments and the holdout bytes. No old validation or holdout examples are moved into training. New technical documents are disjoint by source between train and validation.

A reviewed example about `add_generation_prompt` contained a literal ChatML control token. The builder replaces only that exact pinned answer with an equivalent plain-language description; the original evidence and transformation remain in the provenance sidecar. All other examples are unmodified. The strict five-field baseline row schema is retained, with provenance stored separately. Parquet retains the `record_json` schema. `val.jsonl` and `val.parquet` are byte-identical aliases of the canonical `validation.*` files.

## Reproducible entry points

Install the dataset dependencies and use the model-independent merge/validation tools.

```sh
python -m pip install -r scripts/tech-research-requirements.txt
python src/merge_technical_dataset.py
PYTHONPATH=src python -c 'from pathlib import Path; from conversation_data import read_splits, require_current_system_snapshot; p=Path(".cache/analyst-tech-merged-v1"); rows,_=read_splits(p); require_current_system_snapshot(p, rows)'
```

The frozen sampling configuration is `config/conversation-sampling.json`; unchanged manifest and holdout identity checks preserve the original corpus. Before training, retokenize admitted dialogs with the exact Gemma checkpoint and native template. Historical CPU batch/token totals are evidence from their original protocol, not current Gemma model measurements.

## Residual risk and uncertainty

No actual fine-tuning or production-readiness claim; 30 English technical examples are a small addition, not comprehensive expertise. Existing multilingual coverage and historical evaluation limitations still apply. Pattern-based safety/PII checks and approximate MinHash cannot establish absence of all harmful or duplicate content. No new holdout quality evaluation has been performed. Free GPU capacity and training authorization remain separate blockers.

## Rollback path

Revert this PR to restore the former trainer invocation; use the frozen Task 1 snapshot explicitly. No original dataset or model is modified. Do not promote any adapter without independent quality/latency gates.

## Decision and acceptance criteria

Exact canonical system on all rows, unchanged holdout, source-distinct technical splits, unchanged old row schema, pinned manifests, complete token retention, successful batch validation and green CI. Dataset preparation only; GPU training remains on hold.

## Metrics and verification

Actual final snapshot: 25,267 train, 764 validation, 756 frozen holdout, total 26,787 canonical system roles. All train and validation records fit 2,048 tokens; holdout was integrity-checked only. Full train input tokens 9,666,714 (2,786,386 supervised), validation input tokens 292,078 (84,651 supervised); 30 technical rows contain 8,329 input tokens including the repeated system prompt and 1,144 supervised tokens. The 2,048-row pilot selected all 19 technical rows, 1,710 Aya, 220 OASST1, 19 OASST2 and 99 curated rows in total (including technical); 798,253 input tokens and 241,650 supervised tokens. Existing 71 language labels are preserved. The actual CPU trainer DataLoader passed with tensors of shape [1, 260], 25 supervised tokens, zero schema errors, no weights loaded or optimizer steps. The identical split hashes and final config were rechecked after regenerating the merged manifest to preserve all baseline metadata. Twenty-four focused unit tests passed. See `reports/technical-merged-preflight.json` and `reports/technical-merged-manifest.json`.
