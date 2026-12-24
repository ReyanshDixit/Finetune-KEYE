# Eval report contract

## Schema versioning

`contracts/eval-report.schema.json` is the versioned evaluation report contract.
Current `schema_version` is `1.0.0` (JSON Schema Draft 2020-12). Reports pin
`model_revision`, `dataset_hash` (SHA-256), and `judge_model_revision`.
`adapter_revision` is null for a base-model run, or a revision string / object
with an optional SHA-256 checksum. Per-language and per-category maps carry
`score`, `sample_count`, and a `confidence_interval` (`lower`, `upper`,
`confidence_level`). Failure records include `is_safety` and `resolved`.

`eval/thresholds.yaml` holds matching `1.0.0` gates: minimum overall,
per-language, and per-category scores; max regression `0.0`; max unresolved
safety failures `0`; and fail-closed flags `require_dataset_hash`,
`require_model_revision`, and `require_judge_revision`. These numbers are
conservative project targets, not measured model results.

```bash
python eval/contract_validator.py --report path/to/eval-report.json
python -m unittest discover -s eval -v
```

## Threshold change policy

`eval/thresholds.yaml` must never be changed in the same PR as an adapter.
Threshold edits need their own reviewed PR so a candidate cannot weaken the
gate that judges it.

## Cross-contract alignment

`token_budget` is provisional. Full vs compressed context quality delta and
token usage fields are structured here, then frozen after the runtime contracts
land.

- `UNKNOWN: contracts/chat-stream.schema.json` (Dots, #36) is not on `main`.
- `UNKNOWN: contracts/usage.schema.json` (Ray, #37) is not on `main`.

Reconcile `token_budget` with those contracts after #36 and #37 merge.
