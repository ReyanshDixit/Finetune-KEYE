# Release stabilization — 2026-12-24

## Change and motivation

I audited the release from `main` at `279e78aa7ab1aedd56ce6ffa0aa7cbcbfd4ec36c`. I read `AGENTS.md`, both workflow files (`.github/workflows/data.yml` and `.github/workflows/eval-gate.yml`), `docs/QWEN3_4B_QLORA.md`, `docs/API.md`, and the live branch and pull-request inventory. I used an isolated checkout and did not change the working copy used for the running chat preview. No model logic, evaluation thresholds, safety rules, training code, runtime defaults, or frozen data were changed.

## Metrics and verification

### Phase A — CI and PR stabilization

Initial scan: 78 branch tips, all checked through the GitHub check-runs API, and one open PR. Every tip returned check data. I stopped after two corrective cycles and a clean active-PR rescan, not after ten cycles.

| Cycle | Work | Result |
| --- | --- | --- |
| 1 | [PR #62](https://github.com/ReyanshDixit/assistant-finetune/pull/62) (`feat/phase2-integration-eval`): GitHub reported `DIRTY` / `CONFLICTING`. I merged current main into the PR branch without force, resolved eight conflicts with the newer, already-integrated implementations from #72, #77, #79 and #82, and retained the older work in Git history. | Checked head `5b655f586a9b9162b29f3562f7b7ac684eb932fa`; [dataset PR](https://github.com/ReyanshDixit/assistant-finetune/actions/runs/51614882610), [dataset push](https://github.com/ReyanshDixit/assistant-finetune/actions/runs/51614877697), [eval smoke](https://github.com/ReyanshDixit/assistant-finetune/actions/runs/51614882454), and GitGuardian passed; RC full eval appropriately skipped. Merged as `66584c319d629649b0348d3c23b01b6a81a8c7cc`. [Post-merge main checks](https://github.com/ReyanshDixit/assistant-finetune/actions/runs/51615136690) passed. |
| 2 | [PR #93](https://github.com/ReyanshDixit/assistant-finetune/pull/93): I replaced a password-shaped rejection fixture in `tests/test_expand_dataset.py:64` with an explicitly synthetic value. The same rejection behavior is tested; no policy, scanner settings, or history was weakened. | Head `75630614abb7c92e561bd2b5e9bf68c6422ed7fe`. [Dataset PR](https://github.com/ReyanshDixit/assistant-finetune/actions/runs/51615366203), [dataset push](https://github.com/ReyanshDixit/assistant-finetune/actions/runs/51615318869) and GitGuardian passed. Merged as `864b5ecab62774b6c5b5ae45ffd2fd70899906bc`. [Main checks](https://github.com/ReyanshDixit/assistant-finetune/actions/runs/51615625833) passed. |
| Final scan | I pulled main after both merges and rescanned 79 current branch tips and all open PRs. | Zero open PRs; zero unresolved active PR conflicts. Every branch tip returned check data. The historical red check below remains; main's pending push settled to success. No other failed tip check was observed. |

The eight conflicted paths in #62 were `.github/workflows/eval-gate.yml`, `docs/eval/methodology.md`, `eval/fixtures/redacted-transcripts.jsonl`, `eval/fixtures/token-budget-pass.jsonl`, `eval/release_gate.py`, `eval/run_eval.py`, `eval/test_regression_rule.py`, and `eval/test_select_failures.py`. The only resulting file difference versus then-current main was a nine-line integration-history note (`docs/eval/methodology.md:154`). No workflow or evaluation implementation was changed.

The historical failing branch was `feat/reviewed-hf-dataset-expansion` at `368ea48d4192889fea379a021cffc7bda3713f7c` ([PR #27](https://github.com/ReyanshDixit/assistant-finetune/pull/27), already merged before this run). GitGuardian check `159256129113` reported `1 secret uncovered!` / `1 secret were uncovered from the scan of 9 commits in your pull request.` The public PR check comment identifies a Generic Password occurrence in `tests/test_expand_dataset.py:65` (commit `23ead89d1251999b8b1dbe9577a14bf465e0359e`, incident 44122822). The value was in a test deliberately exercising rejection. I did not reproduce it in this report. Its current-main occurrence was replaced in #93, whose new GitGuardian check passed; the historical check still reports failure. GitHub returned no check annotations (`[]`); native secret-scanning alerts endpoint returned HTTP 404, `Secret scanning is disabled on this repository.` I did not mark the external incident resolved or use an override. The incident still needs independent verification; a real credential would require revocation/rotation. Rewriting history is not authorized by this run.

| Exact local command | Exit / evidence |
| --- | --- |
| `git merge --no-commit --no-ff main` | 1 (eight conflicts reproduced); resolved and committed with both parents. |
| `git diff --cached main --check` | 0; no new whitespace errors relative to main. |
| `python3 -m compileall -q training eval datasets` | 0 |
| `python3 datasets/check_leakage.py --dataset datasets/multilingual-v1` | 0; 798 train, 187 holdout, zero exact and cross-holdout leaks. |
| `python3 datasets/check_leakage.py --dataset datasets/model-one-v1` | 0; 2,576 train, 644 holdout, zero exact and cross-holdout leaks. |
| `python3 -m unittest discover -s training -v` | 0; 11 tests. |
| `python3 -m unittest discover -s datasets -v` | 0; 7 tests. |
| `python3 -m unittest discover -s eval -v` | 0; 85 tests. |
| `python3 -m unittest discover -s tests -p test_expand_dataset.py -v` | 0; 11 tests, 1 skipped. |
| `gh pr checks 62 --repo ReyanshDixit/assistant-finetune --watch --interval 5` | 0; all applicable checks passed. |
| `gh pr checks 93 --repo ReyanshDixit/assistant-finetune --watch --interval 5` | 0; all applicable checks passed. |
| `gh run watch 51615625833 --repo ReyanshDixit/assistant-finetune --exit-status --interval 5` | 0; main validation completed successfully at `864b5ec`. |

The last main CI run carried a non-failing warning about Node.js 20 deprecation in `actions/checkout@v4` and `actions/setup-python@v5`. I left the currently passing pinned workflow unchanged. This is a maintenance follow-up, not a failed check.

### Phase B — GPU training: BLOCKED

The documented requirement is a compatible CUDA driver and NVIDIA GPU with at least 14 GiB visible VRAM (`docs/QWEN3_4B_QLORA.md:45`). I checked both available machines. On the Intel Mac (`uname -m`: `x86_64`, macOS), `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader` exited 127 (`command not found: nvidia-smi`); the default Python torch probe exited 1 (`ModuleNotFoundError: No module named 'torch'`). On the Linux x86_64 cloud computer, the same GPU command exited 127 (`nvidia-smi: command not found`), `ls /dev/nvidia*` exited 2 (no visible device nodes), and the torch probe exited 1 (`ModuleNotFoundError: No module named 'torch'`). No compatible GPU host is available to this run. No paid accelerator, remote upload, or checkpoint download was initiated.

The `.cache/analyst-tech-merged-v1/manifest.json` snapshot, `.cache/analyst-tokenizer` cache, and `runs/qwen3-4b-sft-v1/adapter/adapter_model.safetensors` were absent from the relevant local project checkout; the fresh release checkout also lacks the private snapshot. I ran the documented checks with the available `python3` (the `python` executable was absent) on the Mac as a diagnostic, not a CUDA preflight:

| Exact command (after `DATA=.cache/analyst-tech-merged-v1`) | Exit / result |
| --- | --- |
| `python3 src/train_qwen3_4b.py check-data --data "$DATA"` | 1 — `FileNotFoundError: [Errno 2] No such file or directory: '.cache/analyst-tech-merged-v1/manifest.json'`. |
| `python3 src/train_qwen3_4b.py check-batch --data "$DATA" --max-length 2048 --cache .cache/analyst-tokenizer --offline` | 1 — `ModuleNotFoundError: No module named 'huggingface_hub'`. |
| Pilot training | Not run; no CUDA GPU, reviewed snapshot or pinned environment. No exit code or metrics. |
| Held-out generation | Not run; no independently verified adapter. No exit code or metrics. |

On a permitted CUDA host, first prepare the pinned Python 3.11/CUDA environment exactly as documented and bring only the reviewed private snapshot and tokenizer cache described in `docs/TECHNICAL_MERGED_DATASET.md:24`. Then run these commands from the repository root. I did not change flags, hyperparameters, seed, or evaluation thresholds:

```bash
set -e
DATA=.cache/analyst-tech-merged-v1
python src/train_qwen3_4b.py check-data --data "$DATA"
python src/train_qwen3_4b.py check-batch --data "$DATA" --max-length 2048 --cache .cache/analyst-tokenizer --offline
python src/train_qwen3_4b.py train --data "$DATA" --output runs/qwen3-4b-sft-v1 --seed 42 --epochs 1 --max-length 2048 --lr 0.00008 --accumulate 16 --max-train-examples 2048
python src/evaluate_qwen3_4b.py --data "$DATA" --run runs/qwen3-4b-sft-v1 --output runs/qwen3-4b-sft-v1/dialogues.json --context 2048 --max-new-tokens 128
```

The expected adapter directory is `runs/qwen3-4b-sft-v1/adapter/`, and report `runs/qwen3-4b-sft-v1/training-report.json` (`src/train_qwen3_4b.py:609`, `:625`, `:632`). Adapter SHA-256: **not available**. On a successful training run the report records file hashes; `src/evaluate_qwen3_4b.py:16` verifies the adapter and `:101` loads it for held-out generation. Stop on non-finite loss, memory exhaustion, invalid provenance or insufficient retention exactly as documented. Do not promote the adapter automatically.

### Phase C — Chat and serve commands

The supported command for the currently available, **unadapted local Qwen3-4B model** is:

```bash
./run.sh interactive --model qwen3-4b
```

The requested fine-tuned chat command remains **pending**, even after training, until an explicitly reviewed adapter-loading path exists. `run.sh:67-68` invokes `src/interactive.py`, whose `load_selected` at `:22-23` uses `OllamaRuntime`. Its fixed base tag at `src/ollama_runtime.py:10` is `qwen3:4b-instruct-2507-q4_K_M`. The interactive parser at `src/interactive.py:93-96` declares no adapter selection flag. The documented training process never writes to the interactive registry (`docs/QWEN3_4B_QLORA.md:124`). I did not invent an adapter flag or treat the base as tuned. The only supported checksum-verified loading path for this 4B candidate is the held-out evaluation command in Phase B, not chat/serve.

The existing authenticated local service command is:

```bash
export ASSISTANT_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
./run.sh serve
```

This mounts the original general-model `artifacts/adapter` (`run.sh:32-43`; `src/api.py:273-282`), not the new Qwen3-4B adapter. It must not be presented as the fine-tuned 4B service. I left both runtime defaults unchanged.

## Residual risk and uncertainty

The active PR queue and post-merge CI are clear, but the historical scanner incident remains as described. Offline data and unit checks do not measure the proposed fine-tune's quality, GPU memory consumption, speed, or held-out performance. The requested dataset and compatible accelerator were unavailable. No adapter integrity hash, training loss, semantic score, latency benchmark, or promotion decision was fabricated. The documented evaluator can verify a future candidate, but no current interactive or serve selector loads that candidate safely.

## Rollback path

Revert the specific merged PR through a checked PR if the integration note or fixture change is inappropriate. Neither PR modifies the runtime, training or evaluation implementation. Do not force-push shared branches, dismiss the scanner warning to green a check, or alter the frozen splits. A failed or regressed training candidate remains isolated in its run directory. Existing runtime selection remains unchanged.

## Decision and acceptance criteria

Active CI stabilization: complete (two merged PRs, zero open PRs, passing post-merge main CI; the historical scan finding is not resolved). Training status: **blocked**. The base interactive and legacy service commands are verified from source; fine-tuned serving remains pending an adapter and a reviewed loader. Model status: **NOT PROMOTED**. No model or evaluation policy changes.
