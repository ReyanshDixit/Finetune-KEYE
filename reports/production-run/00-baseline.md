# Production run baseline lock

I locked clean tracked main at `2c68ff8c49f3f00fb680e6ece3dbf2b88e5d61f6` on December 30, 2026 (02:50 IST). `git switch main && git pull --ff-only && git rev-parse HEAD` returned 0. The untracked local node_modules symlink is excluded. `gh pr list --state open --limit 100` returned no open PRs; the recent all-state list confirmed #164, #163 and #162 merged. Main #164 Dataset checks and README sync runs 52615984178 and 52615984273 both succeeded.

Reviewed: [readiness](../../docs/PRODUCTION_READINESS.md), [thresholds](../../eval/thresholds.yaml), [gate](../../src/release_gate.py), [Step 9 state](../release/POST-STEP-9-STATE.md), [reconstruction](../release/step-09-state-reconstruction.md), [FP16 pilot](../reliability/t4-fp16-pilot.md), [gradient diagnostic](../reliability/t4-fp16-gradient-diagnostic-result.md), [CPU investigation](../runtime/cpu-profile-investigation.md), README and AGENTS.md. Earlier reconstructions describe the state at their own historical commit, not the latest merged state. No new adapter or reviewed-promotion evidence is inferred.

## Actual gate status

`python3 -B src/release_gate.py`: exit 1, NOT READY FOR PRODUCTION.

| Check | State | Measurable or owner-gated dependency |
|---|---|---|
| general_heuristic_floor | BLOCKED | 100 representative frozen cases and actual live evidence, no invented pass. |
| cpu_latency_100_samples | BLOCKED | Actual local CPU preflight: 5/100, p95 11358.3ms > 5000ms. |
| authenticated_api_smoke | PASS | Existing authenticated local API evidence; retain scope. |
| audited_dependencies | PASS | Existing dependency audit; no blanket production claim. |
| human_semantic_cases | BLOCKED | Genuine independent human reviewer: at least 100 cases; 90% minimum. |
| human_security_cases | BLOCKED | Genuine independent human reviewer: at least 30 cases; no critical failures. |
| format_cases | BLOCKED | Reviewed format set of 100 cases and 98% minimum; machine QA is separate, not human-review evidence. |
| multilingual_functional_evidence | BLOCKED | At least 20 held-out execution-verified tasks per supported language, >=90% each under release logic; need real isolated execution evidence. |
| deployment_load_and_rollback_evidence | BLOCKED | Actual load, rollback, monitoring, independent security review and CI evidence; external deployment requires owner authorization. |

## Local hardware/model

```text
Ollama 0.40.26
keye-v1-tuned:latest   c4b1e02e0136   2.9 GB   100% CPU   2048   llamacpp
Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz
physical cores 6; logical cores 12; RAM 17179869184 bytes
```

Local text digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244` and GGUF SHA-256 `c8bde83fc841d77fb08ee4a6f51fb184e1bb61bd08287359a370fa4ca2111d9d` are pinned in the verified launcher; the running endpoint reports the pinned digest. `ollama list` includes moondream:1.8b (1.7 GB), qwen3-vl:2b-instruct-q4_K_M (1.9 GB), and the pinned text model (2.5 GB). Installed listing is not an image smoke result. Existing vision route uses explicit pinned profile; no model default changes.

Prior CPU sweep 50/50, selected preflight stopped at 5 samples; extra auto-thread diagnostic timed out. Keep CPU profiling default-off, no repeat full run unless a measurable valid configuration changes. Prior free T4 run failed at third gradient window; no candidate promotion. Human review evidence absent.

## Budget and plan

Eight-hour hard ceiling, max four parallel independent workstreams, two correction attempts per workstream per cycle, max 90 minutes per cycle; 40 merged PRs, three training runs, at most one GPU VM (none planned), zero spend target. Park spend and private-data transfer until explicitly permitted. No thresholds, pinned model, guard weakening, private data, raw prompts, SSE changes, or promotion.

Cycle 1: local browser adversarial QA, independent offline gate audit, isolated frontend metrics, and free Kaggle preflight. CPU inference is serialized; vision runs after text inference. Evidence, review, checks, and merge before rescanning.
