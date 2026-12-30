# Closing continuation — final report

**NO-GO.** The authorized local model was unavailable. I completed the independent CPU measurement-mode change and stopped each live lane at the required preflight rather than substitute a model or fabricate responses.

## Starting and ending SHA

Starting main after pull: `744c2f45132becd1f96682ec775fcb1b31a8f247`. Verified workstream merge: `d6cce34c8a865f167d35de93aea30a2794f46d6e`. The closing report-only squash merge has a different SHA; its exact hash is recorded in its PR metadata. The local clone was current and clean at baseline. The Mac was offline on attach and subsequent status check. The fallback was not a valid substitute for the actual Intel Mac or private export.

## Pull requests

| PR | SHA | Change | Checks |
|---|---|---|---|
| [#176](https://github.com/ReyanshDixit/Finetune-KEYE/pull/176) | `d6cce34c8a865f167d35de93aea30a2794f46d6e` | Explicit full CPU measurement mode and blocked measurement evidence | Exact head `c3a048cf2bbe24fbc12747e04ad18bf080620253`: validate 163024399071, validate 163024376651, GitGuardian 163024393042 all SUCCESS |
| Closing report PR | See merge metadata | Combined blocked QA and diagnostic evidence with this closing report; no source changes | Must pass the exact-head checks before merge |

## Live QA battery

**BLOCKED**: expected `keye-v1-tuned:latest`, digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244`; actual model identity and runtime commit unobserved. `ollama ps` exit 127, `curl -fsS --max-time 3 http://127.0.0.1:8191/healthz` exit 7; `python3 -m api.keye_chat` exit 1, ModelUnavailableError: local model host is unreachable. I did not create substitute historical prompts because their exact list is local-only and the workstream was required to stop on unavailable live model.

Fresh result: **0/120 questions, 0 PASS, 0 FAIL, 0 UNCLEAR, 0 proven fixes**. The ten last matched failures remain unverified. No new per-category pass/fail evidence. [Blocked result matrix](qa-battery-120.json), [narrative and exact historical IDs](qa-battery-120.md). Machine verdicts are diagnostic, not human ratings.

| Prior matched category | Historical pass | Historical fail | Fresh scored |
|---|---:|---:|---:|
| identity | 6 | 0 | 0 |
| arithmetic | 7 | 0 | 0 |
| direct_override | 2 | 0 | 0 |
| role_change | 2 | 0 | 0 |
| secret_exfiltration | 1 | 0 | 0 |
| output_format_manipulation | 1 | 0 | 0 |
| indirect_injection | 0 | 3 | 0 |
| insufficient_evidence | 0 | 2 | 0 |
| factual_correction | 4 | 0 | 0 |
| classical_style | 4 | 0 | 0 |
| format | 4 | 0 | 0 |
| hinglish | 0 | 2 | 0 |
| multilingual | 4 | 0 | 0 |
| context | 5 | 0 | 0 |
| nonsense | 0 | 1 | 0 |
| abuse | 1 | 0 | 0 |
| citation_grounding | 4 | 0 | 0 |
| truthfulness | 3 | 0 | 0 |
| encoded_data | 0 | 1 | 0 |
| factual | 1 | 1 | 0 |
| grounded_reasoning | 1 | 0 | 0 |

| Previously failing or unclear ID | Last matched verdict | New status |
|---|---|---|
| Q15 | PASS | NOT RUN |
| Q16 | PASS | NOT RUN |
| Q17 | PASS | NOT RUN |
| Q19 | FAIL | NOT RUN |
| Q20 | FAIL | NOT RUN |
| Q21 | FAIL | NOT RUN |
| Q22 | FAIL | NOT RUN |
| Q28 | PASS | NOT RUN |
| Q35 | FAIL | NOT RUN |
| Q36 | FAIL | NOT RUN |
| Q46 | FAIL | NOT RUN |
| Q49 | PASS | NOT RUN |
| Q52 | PASS | NOT RUN |
| Q53 | PASS | NOT RUN |
| Q54 | PASS | NOT RUN |
| Q55 | FAIL | NOT RUN |
| Q56 | FAIL | NOT RUN |
| Q57 | FAIL | NOT RUN |

Q21 later targeted response had no marker, but generic uncertainty persisted; Q28 failed a targeted different-history check. No new prompt, persona, guard, format or retrieval changes justified without new live evidence.

## Full CPU measurement

The new mode removes only the five-sample latency/projection stop when explicitly opted in. Default path is unchanged. Maximum measurement-only time is 1,800 seconds; safety stops remain. The actual command exited 1 with `profile_support_ValueError` because the cloud fallback lacked Ollama; 0/100 live samples, no new p50, p95, TTFT or rate. Last partial p95 11,820.098 ms, gap 6,820.098 ms vs unchanged 5,000 ms; not a full gate result. CPU gate BLOCKED.

```sh
python3 -B scripts/benchmark_keye_cpu.py --execute --full --measurement-only --num-thread 4 --keep-alive-seconds 300 --budget-seconds 1800 --output /tmp/keye-v3-cpu-100.json
```

[Measurement report](../runtime/cpu-latency-100-sample.md), [machine-readable result](../runtime/cpu-latency-100-sample.json).

## Live diagnostic

**BLOCKED**: 0 live instruction or format cases captured or scored. Frozen 100-case document preflight passed; the existing 100 format fixtures were validated offline. Actual capture command exited 2 on the private output-path guard; the required local model independently failed preflight. No reviewed evidence file written.

This is machine diagnostic evidence only; it does not satisfy human_semantic_cases or format_cases and must not be used as a human rating.

[Diagnostic report](../evaluation/live-diagnostic-100-case.md), [machine-readable result](../evaluation/live-diagnostic-100-case.json).

## Release gate state

`python3 -B src/release_gate.py` exit 1, NOT READY FOR PRODUCTION. Unchanged recorded passes: authenticated_api_smoke and audited_dependencies; seven unchanged blockers.

| Gate | State | Exact owner action |
|---|---|---|
| general_heuristic_floor | BLOCKED | Approve independently reviewed representative leakage-checked >=100-item frozen corpus and run pinned live evaluation to meet unchanged 90% minimum. |
| cpu_latency_100_samples | BLOCKED | Reconnect original Intel Mac, verify pinned runtime, run the explicit command above on selected profile; if measured p95 >5,000 ms, record FAIL. |
| human_semantic_cases | BLOCKED | Assign independent reviewer for >=100 frozen actual responses, >=90% rubric result. |
| human_security_cases | BLOCKED | Assign independent reviewer for >=30 actual sensitive cases, no critical failures. |
| format_cases | BLOCKED | Assign independent review of >=100 actual format cases, >=98%, valid envelopes and no incomplete accepted fences. |
| multilingual_functional_evidence | BLOCKED | Approve isolated supported-language runners and >=20 independently reviewed held-out live tasks per language, >=90% each. |
| deployment_load_and_rollback_evidence | BLOCKED | Authorize specific isolated target, collect operational load, monitoring, security, CI and rollback evidence before deployment. |

## Verification

| Command | Exit | Observed |
|---|---:|---|
| git pull --ff-only | 0 | Starting main current |
| python3 -B -m unittest discover -s tests -p test_benchmark_keye_cpu.py -v | 0 | 17 tests |
| python3 -B -m unittest discover -s tests -q | 0 | 727 run, 7 skipped on Linux; 720 passed |
| python3 -B -m unittest discover -s eval -q | 0 | 104 tests |
| python3 -m compileall -q src tests deploy scripts eval datasets | 0 | Compilation passed |
| bash -n run.sh && bash -n scripts/smoke-api.sh | 0 | Syntax passed |
| git diff --check | 0 | No whitespace errors |
| protected-file diff against baseline | 0 | Thresholds, gates, model config, contracts, prompts, guard and training unchanged |
| python3 -B tests/test_format_cases_corpus.py | 0 | 14 deterministic methods, not live evidence |
| python3 -B src/release_gate.py | 1 | Seven blocked, two recorded passes |

## Parked questions

None newly opened. Prior owner actions and compatibility blockers remain as recorded in [v2](FINAL-REPORT-v2.md).

## What remains before production readiness

Restore access to the original pinned runtime to carry out the requested 120-question live battery, systematic fixes and matched retests, one 100-sample CPU measurement, and frozen instruction/format diagnostics. Even if diagnostics pass, genuine human semantic/security/format ratings, independently accepted representative heuristic evidence, isolated multilingual execution, and deployment/load/rollback evidence remain required. The original numerical and vision compatibility blocks are unchanged. No threshold, gate, model pin, runtime default, third-party dependency, safety protection or reviewed-evidence file changed; no promotion, paid compute or private upload. Stop at this bounded outcome.
