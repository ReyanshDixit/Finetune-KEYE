# Phase 1 offline eval harness

Bro Phase 1 adds stdlib-only curation and an offline evaluation scaffold. It does not train, score a live model, or promote an adapter.

## Dataset curation

`datasets/curate.py` casefolds prompts and answers, collapses whitespace, and deduplicates on the normalized prompt+answer pair. Remaining rows are stratified by `(language, category)` with a deterministic seed. The default size cap is 1,000 examples and is meant to stay in the 500–2,000 band. The curated set is split into `train` and a frozen `holdout`. Each split and the combined payload receive SHA-256 checksums in the manifest. `verify_no_leakage(train, holdout)` fails closed if any normalized prompt or normalized prompt+answer appears in both splits.

## Assistant-only loss

Supervised fine-tuning uses assistant-only loss: system and user tokens are masked, and loss is computed on assistant responses. Holdout prompts stay out of training.

## Offline eval components

`eval/harness.py` provides functional code checks on a trusted local callable (untrusted network source is not `eval`'d); a rubric LLM-judge that requires a non-empty pinned `judge_model_revision` and records the judge prompt and score for every item; a documented multilingual fluency **proxy** (script/character-ratio plus repetition and length sanity — not perplexity; GPU perplexity is later); safety-boundary probes whose failures are recorded as `is_safety=True, resolved=False`; and `compare_base_vs_adapter`, which requires identical `temperature`, `top_p`, `max_tokens`, and `seed`, reports per-language and per-category deltas, rejects an adapter if any language or safety category regresses even when the overall average improves, and emits a deterministic human spot-check sample. Unit tests use synthetic offline fixtures only.

## CI policy

`.github/workflows/eval-gate.yml` runs a PR smoke eval: `python -m compileall -q eval datasets` and `python -m unittest discover -s eval -v`. Release-candidate full eval is gated to `rc-*` tags or `workflow_dispatch` with `mode: full`. That job fails closed if the frozen holdout or eval report is missing, and it must never treat training data as holdout.
