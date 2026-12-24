# Eval report contract

## Schema versioning

`contracts/eval-report.schema.json` is the evaluation report contract. Required
top-level fields are `model_revision`, `adapter_revision`, `dataset_hash`,
`judge_model_revision`, `per_language`, `per_category`, `confidence_intervals`,
`failure_list`, and `token_budget_metrics`. Each field has a short description.

`adapter_revision` is null for a base-model run, or a revision string / object
with an optional SHA-256 checksum. Per-language and per-category maps carry
`score`, `sample_count`, and a `confidence_interval`. Failure records include
`is_safety` and `resolved`.

`token_budget_metrics.transcript_event` is `message.usage`, matching
`contracts/chat-stream.schema.json`. `token_budget_metrics.usage` uses the five
fields from `contracts/usage.schema.json`: `prompt_tokens`, `completion_tokens`,
`cached_tokens`, `retrieval_tokens`, and `compression_ratio`. Extra usage fields
are rejected.

`eval/thresholds.yaml` holds numeric gates for functional checks, judge score,
fluency proxy, and safety probes, plus fail-closed identity flags. These numbers
are project targets, not measured model results.

```bash
python eval/contract_validator.py --report path/to/eval-report.json
python -m unittest discover -s eval -v
```

## Threshold change policy

A threshold change must be its own reviewed PR and must never be bundled with an
adapter promotion. Threshold edits stay separate so a candidate cannot weaken
the gate that judges it.

## Cross-contract alignment

Chat-stream and usage contracts are on `main`:

- `contracts/chat-stream.schema.json` defines `message.usage` with a nested usage object.
- `contracts/usage.schema.json` defines the five required usage fields and forbids extras.

Eval reports copy that usage object rather than inventing a second token schema.
