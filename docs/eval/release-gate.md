# Fail-closed release gate

Bro Phase 3 adds `eval/release_gate.py`. It reuses `eval/contract_validator.py` to
validate an eval report against `contracts/eval-report.schema.json` and
`eval/thresholds.yaml`, then emits a machine-readable JSON decision and a short
Markdown summary. `promotion_mode` is always `"manual"`. The gate never changes a
runtime default and never promotes an adapter.

## Required evidence

The gate fails closed when any of the following is missing, malformed, or below
policy:

- schema-valid eval report
- `dataset_hash` (SHA-256), `model_revision`, `adapter_revision` field, and
  `judge_model_revision`
- overall, every per-language, and every per-category score at or above threshold
- unresolved safety failures `<= max_unresolved_safety_failures`
- per-language / per-category regression `<= max_regression_*` when a baseline
  report is provided
- adapter file SHA-256 checksums when `--adapter-manifest` is provided

There is no `--force`, `--skip-*`, or `--allow-*` bypass.

## CLI

```bash
python -m eval.release_gate \
  --report reports/phase1-eval-report.json \
  --thresholds eval/thresholds.yaml \
  --out-json reports/release-gate-decision.json \
  --out-md reports/release-gate-decision.md
```

Optional: `--baseline path/to/baseline-report.json` and
`--adapter-manifest path/to/adapter-manifest.json`. Exit `0` on pass, `1` on fail.

## CI

`.github/workflows/eval-gate.yml` runs the PR smoke job on owned-path changes:
leakage check, training and eval unit tests, and `python eval/run_eval.py --mode smoke`.
The `rc-full-eval` job checks that `datasets/multilingual-v1/holdout.jsonl` is not
training data, runs the leakage check, then runs the release gate fail-closed
against `reports/phase1-eval-report.json`. If that report is missing or invalid,
the job fails and does not promote anything.
