# Release candidate summary

This note records the Phase 3 release-candidate check for the Qwen3-4B QLoRA path. Merge is not model promotion. No adapter was trained on this machine, and no runtime default was changed.

## What was measured

- Frozen holdout: `datasets/multilingual-v1/holdout.jsonl` (187 records). Dataset hash `a828a8b7d17fcc54660d8c4d297e9191073fcb14fdd521dd84b4e3f41d52c0bd` matches `datasets/multilingual-v1/manifest.json`.
- Offline smoke scoring of holdout **reference answers** as pipeline fixtures. Judge revision: `offline-rubric-v1@2026-12-24`.
- Functional checks on the three holdout coding fixtures.
- Token usage copied into `token_budget_metrics.usage`.
- Fail-closed schema, threshold, dataset-hash, and gate checks against `reports/rc-eval-report.json`.
- Training-path unit tests for seeds, resume, assistant-only loss, VRAM fail-fast, no silent model/precision change, adapter checksums, and the training-report schema.

The committed report is `reports/rc-eval-report.json`. `reports/rc-eval-status.json` records that live scoring did not run.

## What passed

Offline fixture scores on the frozen reference answers are above the current thresholds. Per-language scores ranged from 0.9783 to 1.0. The lowest per-category score was 0.9833. The report has an empty `failure_list`. `python3 eval/contract_validator.py --report reports/rc-eval-report.json` exited 0. The release gate on that report exited 0 and did **not** write a promotion manifest, because `adapter_revision` is null.

These fixture numbers are not live model results.

## What failed or was blocked

Live full evaluation did not run:

```text
python3 eval/run_eval.py --mode full
full evaluation blocked: no HF_TOKEN or OPENAI_API_KEY for a live judge; PyTorch is not installed; base model weights are not present under artifacts/multilingual-base
exit 1
```

VRAM preflight also failed closed:

```text
python3 training/train_qwen3_4b_qlora.py --config training/qwen3_4b_qlora.json --validate-only
RuntimeError: GPU unavailable; refusing to change model, quantization, or precision
exit 1
```

`mypy` and `pyright` are not installed (`No module named mypy` / `No module named pyright`).

## Verification commands

| Command | Exit |
| --- | --- |
| `python3 datasets/check_leakage.py --dataset datasets/multilingual-v1` | 0 |
| `python3 -m unittest discover -s training -v` | 0 (10 tests) |
| `python3 -m unittest eval/test_release_gate.py -v` | 0 (19 tests) |
| `python3 -m unittest discover -s eval -v` | 0 (38 tests) |
| `python3 eval/run_eval.py --mode smoke` | 0 |
| `python3 eval/run_eval.py --mode full` | 1 (blocked) |
| `python3 eval/contract_validator.py --report reports/rc-eval-report.json` | 0 |
| `python3 -m eval.release_gate --report reports/rc-eval-report.json --thresholds eval/thresholds.yaml --dataset-manifest datasets/multilingual-v1/manifest.json --out-json /tmp/rc-gate.json --out-md /tmp/rc-gate.md` | 0 (base-model fixture report; no promotion manifest written) |
| `python3 -m compileall -q training eval datasets scripts` | 0 |
| `python3 -m unittest discover -s tests -v` | 0 (247 tests, 11 skipped) |
| `python3 -m mypy training eval datasets scripts` | 1 (mypy not installed) |
| `python3 -m pyright training eval datasets scripts` | 1 (pyright not installed) |

## What remains pending

- Live GPU QLoRA training of `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Live pinned LLM-judge evaluation of the trained adapter on the frozen holdout.
- A checksum-verified adapter manifest from that live run.
- Manual promotion only after those live artifacts exist. The gate still writes `approval_status: "verified"` and never changes the runtime default.
- Install `mypy` or `pyright` before treating syntax compilation as typechecking.
