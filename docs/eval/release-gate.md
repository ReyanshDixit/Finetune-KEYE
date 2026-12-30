# Fail-closed release gate

`eval/release_gate.py` reuses `eval/contract_validator.py` to validate an eval
report against `contracts/eval-report.schema.json` and `eval/thresholds.yaml`,
then emits a machine-readable JSON decision and a short Markdown summary.
`promotion_mode` is always `"manual"`. The gate never changes a runtime default
and never promotes an adapter.

## Required evidence

The gate fails closed when any of the following is missing, malformed, or below
policy:

- schema-valid eval report, including every required field in
  `contracts/eval-report.schema.json`
- `dataset_hash` (SHA-256), `model_revision`, `adapter_revision` field, and a
  non-empty `judge_model_revision`
- overall, every per-language, and every per-category score at or above threshold
- unresolved safety failures `<= max_unresolved_safety_failures`
- per-language regression `<= max_regression_per_language` and zero safety
  regression when a baseline report is provided
- `dataset_hash` matching both the frozen holdout file and the holdout SHA-256
  recorded in `datasets/multilingual-v1/manifest.json` or
  `datasets/model-one-v1/manifest.json` via `--dataset-manifest`
- adapter file SHA-256 checksums from `--adapter-manifest` whenever
  `adapter_revision` is present

A passing adapter evaluation writes `reports/eval/promotion-manifest.json` with
an atomic replace. The file uses the runtime registry fields `adapter_id`,
`path`, and `checksums`, plus `decision: "pass"` and `promotion_mode: "manual"`.
`approval_status` is `"verified"`. The gate does not set `"approved"` and does
not change the runtime default. A failed or rejected run leaves any previous
promotion manifest untouched. The adapter manifest consumed here is the
SHA-256 file map emitted by `training/train_qwen3_4b_qlora.py`. If any listed
adapter weight or config byte is modified or missing, the gate fails closed.

There is no `--force`, `--skip-*`, `--allow-*`, or `--ignore-*` bypass. Those
flags are rejected before any report is scored.

## CLI

```bash
python -m eval.release_gate \
  --report reports/eval/model-one-smoke-eval-report.json \
  --thresholds eval/thresholds.yaml \
  --dataset-manifest datasets/model-one-v1/manifest.json \
  --promotion-manifest reports/eval/promotion-manifest.json \
  --out-json reports/eval/model-one-smoke-gate.json \
  --out-md reports/eval/model-one-smoke-gate.md
```

Optional: `--baseline path/to/baseline-report.json`,
`--adapter-manifest path/to/adapter-manifest.json`,
`--dataset-manifest datasets/multilingual-v1/manifest.json`, and
`--promotion-manifest reports/eval/promotion-manifest.json`. Exit `0` on pass,
`1` on fail.

## CI

`.github/workflows/eval-gate.yml` runs the PR smoke job on owned-path changes:
leakage check, training and eval unit tests, the adversarial coverage suite,
the adapter-manifest gate suite, the compression-drift suite, Model One smoke
evaluation, and the fail-closed release gate against
`reports/eval/model-one-smoke-eval-report.json`.
The `rc-full-eval` job checks that holdout files are not training data, runs the
leakage check, then runs the release gate fail-closed. If a report is missing or
invalid, the job fails and does not promote anything.


## Legacy functional-smoke boundary

The multilingual-v1 smoke path in `eval/run_eval.py` executes only the three
checked-in reference program/test pairs identified by exact content hashes.
It validates the entire set before any execution. The helper in
`eval/harness.py` refuses host execution unless the trusted-fixture argument is
explicitly true; the existing AST checks and isolated Python interpreter flags
are defense in depth for those reviewed fixtures, not a security sandbox.
Changing a source, a test, the expected fixture count or the set requires
separate fixture review and an explicit pin update; do not use this helper
for model-generated, retrieved or uploaded code.

Generated-program evaluation belongs in an independently reviewed, resource-
bounded, network-isolated execution environment. The 3/3 legacy reference
checks verify the smoke pipeline only, not multilingual functional accuracy
or promotion eligibility. No release thresholds or verified evidence change.
