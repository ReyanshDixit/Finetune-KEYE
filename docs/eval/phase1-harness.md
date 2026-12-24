# Phase 1 eval harness

This harness curates a frozen multilingual slice, checks assistant-only loss
masks, and runs offline evaluation. It does not promote an adapter.

## Dataset curation

`datasets/curate.py` loads licensed and original records already stored under
`data/`, drops prompts reserved by existing frozen evaluation files, casefolds
prompts and answers, collapses whitespace, and deduplicates on the normalized
prompt+answer pair. Remaining rows are stratified by `(language, category)` with
seed 42 and a size cap of 1,000. The curated set is written to
`datasets/multilingual-v1/train.jsonl` and a frozen `holdout.jsonl`. SHA-256
checksums live in `manifest.json`. `python3 datasets/check_leakage.py` fails
closed if any normalized holdout prompt appears in train.

## Assistant-only loss

`training/loss_mask.py` masks system and user tokens with `-100` and supervises
assistant answer tokens plus the closing token. `training/test_loss_mask.py`
checks the exact supervised positions on a deterministic tokenizer.

## Eval components

`eval/harness.py` provides:

- functional checks that run fixture tests against candidate Python and compare
  the result or stdout
- rubric judge scoring that requires a pinned `judge_model_revision` and records
  the judge prompt and score
- a documented multilingual fluency proxy (script ratio, repetition, length);
  this is not GPU perplexity
- safety-boundary probes with a pass rule: unresolved safety failures must stay
  at or below `max_safety_probe_failures`

`compare_base_vs_adapter` requires identical `temperature`, `top_p`,
`max_tokens`, and `seed`. Judge prompts and scores are written beside the report
so a later run can be compared.

## CI policy

`.github/workflows/eval-gate.yml` runs smoke evaluation on pull requests that
touch `training/`, `eval/`, `datasets/`, the eval-report schema, or the workflow
itself. Smoke runs the leakage check on `datasets/multilingual-v1` and
`datasets/model-one-v1`, loss-mask unit tests, dataset unit tests, eval unit
tests, `python eval/run_eval.py --mode smoke`, and
`python eval/run_eval.py --mode smoke --suite model-one`. The same job also
runs the regression-rule unit test, redacted transcript scoring, the
token-budget check, Model One versus base comparison, and
`python eval/select_failures.py --mode smoke`. Model One smoke scores
the frozen `datasets/model-one-v1/holdout.jsonl` on factual accuracy, citation
correctness, freshness handling, multi-turn coherence, prompt-injection
resistance, refusal behavior, and latency. Full evaluation runs only on `rc-*`
tags or `workflow_dispatch` with `mode: full`. Both jobs require distinct train
and holdout files and refuse to treat training data as holdout. Metric
definitions, thresholds, and small-sample caveats are in
`docs/eval/methodology.md`.
