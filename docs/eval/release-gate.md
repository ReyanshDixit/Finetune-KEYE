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
- `dataset_hash` matching `datasets/multilingual-v1/manifest.json` holdout SHA-256
- adapter file SHA-256 checksums when an adapter revision is present
- a recorded non-empty `judge_model_revision`

A passing adapter evaluation writes `reports/promotion-manifest.json` with an
atomic replace. The file uses the runtime registry fields `adapter_id`, `path`,
and `checksums`, plus `decision: "pass"` and `promotion_mode: "manual"`.
`approval_status` is `"verified"`. The gate does not set `"approved"` and does
not change the runtime default. A failed or rejected run leaves any previous
promotion manifest untouched.

There is no `--force`, `--skip-*`, `--allow-*`, or `--ignore-*` bypass.

## CLI

```bash
python -m eval.release_gate \
  --report reports/phase1-eval-report.json \
  --thresholds eval/thresholds.yaml \
  --out-json reports/release-gate-decision.json \
  --out-md reports/release-gate-decision.md
```

Optional: `--baseline path/to/baseline-report.json`,
`--adapter-manifest path/to/adapter-manifest.json`,
`--dataset-manifest datasets/multilingual-v1/manifest.json`, and
`--promotion-manifest reports/promotion-manifest.json`. Exit `0` on pass, `1` on fail.

## CI

`.github/workflows/eval-gate.yml` runs the PR smoke job on owned-path changes:
leakage check, training and eval unit tests, and `python eval/run_eval.py --mode smoke`.
The `rc-full-eval` job checks that `datasets/multilingual-v1/holdout.jsonl` is not
training data, runs the leakage check, then runs the release gate fail-closed
against `reports/phase1-eval-report.json`. If that report is missing or invalid,
the job fails and does not promote anything.
