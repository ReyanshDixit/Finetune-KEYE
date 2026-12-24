# Eval handoff

## Merged pull requests on main

Verified from `git log --merges` on current `main` (`4fdcb49`):

- [#39](https://github.com/ReyanshDixit/assistant-finetune/pull/39) usage schema and runtime design
- [#41](https://github.com/ReyanshDixit/assistant-finetune/pull/41) eval contract
- [#43](https://github.com/ReyanshDixit/assistant-finetune/pull/43) chat-stream v1
- [#44](https://github.com/ReyanshDixit/assistant-finetune/pull/44) Phase 1 runtime core
- [#45](https://github.com/ReyanshDixit/assistant-finetune/pull/45) Phase 1 eval harness
- [#49](https://github.com/ReyanshDixit/assistant-finetune/pull/49) fail-closed release gate
- [#50](https://github.com/ReyanshDixit/assistant-finetune/pull/50) shared ownership rules
- [#52](https://github.com/ReyanshDixit/assistant-finetune/pull/52) Qwen3-4B QLoRA training path
- [#53](https://github.com/ReyanshDixit/assistant-finetune/pull/53) mock chat shell
- [#54](https://github.com/ReyanshDixit/assistant-finetune/pull/54) streaming runtime API
- [#55](https://github.com/ReyanshDixit/assistant-finetune/pull/55) Phase 2 runtime verification
- [#57](https://github.com/ReyanshDixit/assistant-finetune/pull/57) Phase 1 eval dataset and harness
- [#58](https://github.com/ReyanshDixit/assistant-finetune/pull/58) chat workspace

## Open pull requests

- [#59](https://github.com/ReyanshDixit/assistant-finetune/pull/59) runtime promotion-manifest reader and aggregate metrics. Still open. Current `main` loads `runtime-default.manifest.json` through `AdapterRegistry.load_manifest`.
- [#62](https://github.com/ReyanshDixit/assistant-finetune/pull/62) Phase 2 transcript scoring, token-budget check, failure selection, and `docs/eval/methodology.md`. Still open, so that methodology file is not on `main`.
- [#63](https://github.com/ReyanshDixit/assistant-finetune/pull/63) chat workspace connected to the runtime stream. Still open.

## Evidence

- `python3 -m unittest discover -s training -v` — 10 tests, exit 0
- `python3 -m unittest eval/test_release_gate.py -v` — 19 tests, exit 0
- `python3 -m unittest discover -s eval -v` — 38 tests, exit 0
- `python3 datasets/check_leakage.py --dataset datasets/multilingual-v1` — exit 0, 0 leaks
- `reports/rc-eval-report.json` — schema-valid offline fixture report
- `reports/rc-eval-status.json` — live scoring blocked
- `docs/eval/release-summary.md` — measured, passed, blocked, and pending items

The runtime registry on `main` reads `adapter_id`, `path`, `checksums`, and `approval_status` (`services/orchestrator/adapters.py`). The gate writes those fields to `reports/eval/promotion-manifest.json` only after a passing adapter evaluation. `approval_status` stays `"verified"`. Promotion remains a manual step, and a rejected run leaves the previous manifest in place. I do not change the runtime default from this path.

## Follow-up

These items could not be finished here:

1. Live GPU Qwen3-4B QLoRA training with the pinned config, then a checksum-verified adapter manifest and a training report with real loss curves, tokens/second, peak VRAM, and wall-clock time.
2. Live pinned LLM-judge evaluation of that adapter on the frozen holdout, replacing the offline fixture RC report.
3. Install `mypy` or `pyright` and run a real static typecheck.
4. After #59 lands, confirm the runtime still refuses a missing, rejected, or checksum-mismatched promotion manifest and keeps the previous adapter.
5. After #62 lands, keep the regression rule and methodology note aligned with this gate.
