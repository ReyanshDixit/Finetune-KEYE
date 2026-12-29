# Production verification run — final decision

**NO-GO.** I completed two full 60-question live browser cycles and separate focused reruns. No newly trained adapter was produced or promoted. The two existing passing release checks remain recorded passes; seven gates remain blocked. Development PRs and CI are not production promotion.

## Summary and reconciliation

| Measurement | Baseline | Final diagnostic | Decision |
|---|---:|---:|---|
| Matched browser cases | 60 | 60 | Actual local UI, same prompts and session split; machine judgments only |
| Pass / fail / unclear | 42 / 17 / 1 | 50 / 10 / 0 | +8 pass; no independent reviewer, sample not a held-out release benchmark |
| Targeted failure/unclear reruns | 18 cases | 9 pass / 9 fail | Targeted history differed from full matched test |
| Python unit suite | 722 run / 3 skipped | 724 run / 3 skipped | Exit 0; 721 passed on final candidate |
| Eval / dataset suites | 104 / 22 | 104 / 22 | Exit 0, fixture/structural only |
| Frontend code highlighting | 290.94 ms median | 225.28 ms median | 22.6% less JS script time on paired synthetic fixture, not a total response speedup |
| CPU release latency | Previous 5/100 p95 11.358 s | Fresh auto 24.141 s, selected 23.759 s | Unchanged 5 s threshold, both preflights 5/100 and fail-fast |
| T4 synthetic original lane | Historical third-step failure | 2/3 updates; third failed nonfinite guard | No final artifact or evaluation; no alternative configuration substituted |
| Quarantined correction rows | 0 | 10 | Zero admitted, no private leakage evidence or training |
| Release blockers | 7 | 7 | Production NO-GO |

## PRs, checks and actual artifacts

| PR | Scope | State and evidence |
|---|---|---|
| [#165](https://github.com/ReyanshDixit/Finetune-KEYE/pull/165) | Baseline, gate boundary tests, live QA and T4 failure | merged `1289734`, 3 applicable hosted jobs green |
| [#166](https://github.com/ReyanshDixit/Finetune-KEYE/pull/166) | Local no-source citation guard, truthfulness, leading presentation | merged `c65bbd4`, 3 hosted green; 33 focused tests independently accepted, 722 unit/104 eval |
| [#167](https://github.com/ReyanshDixit/Finetune-KEYE/pull/167) | Memoized streaming code blocks | merged `1d485de`, 3 hosted green, paired frontend evidence |
| [#168](https://github.com/ReyanshDixit/Finetune-KEYE/pull/168) | Ten concept corrections, quarantine only | merged `341ee45`, 4 applicable hosted green; conditional release full-eval skipped, not a release pass |
| [#169](https://github.com/ReyanshDixit/Finetune-KEYE/pull/169) | Narrow exact-measurement presentation fix, paired live rescan | merged `9ea614e`, 3 applicable hosted checks green; 724 unit, 104 eval, 22 dataset, 109 frontend tests |
| [#170](https://github.com/ReyanshDixit/Finetune-KEYE/pull/170) | Final report/checkpoint only | Report-only; exact merge and checks verified from GitHub after publication |

Raw evidence: [baseline](00-baseline.md), [QA matrix](qa-matrix.json), [cycle 1](cycle-1.md), [targeted retests](qa-retests-cycle-1.json), [cycle 2](cycle-2.md), [matched second matrix](qa-matrix-cycle-2.json), [CPU](cpu-cycle-1.json), [frontend](frontend-cycle-1.md), [training](training-cycle-1.md), [gate audit](gate-audit-cycle-1.md), [quarantine](dataset-concept-corrections-cycle-1.md), [vision failure](vision-cycle-1.json). The live browser previews displayed during the work; no browser screenshot file export was available, so no screenshot artifact is fabricated. The report includes sanitized observations, not raw prompt or private response text.

## Final verification

- Full Python: `python3 -B -m unittest discover -s tests -q` exit 0, 724 tests, 3 skipped (not counted as passed). Eval 104 and dataset 22 pass, exit 0.
- Python `compileall` and shell syntax checks exit 0; `git diff --check` exit 0. Protected-file diff versus baseline `2c68ff8c49f3f00fb680e6ece3dbf2b88e5d61f6` exit 0 for release gate, thresholds, canonical prompts, model configuration, contracts, prompt guard, and readiness criteria.
- Integrated frontend: `npm run typecheck`, `npm run lint`, `npm test -- --maxWorkers=1` exit 0; 109/109 tests, 14/14 test files.
- `python3 -B src/release_gate.py` returns 1; seven blockers, two recorded passes. The 100 deterministic formatter checks are not live-model format acceptance. The 212 candidate functional groups/784 fixtures are structural and reference evidence, not isolated model execution.
- Q52 local response with earlier retrieval remained free of unsupported citation on raw copied answer, Q54 false execution now refused deterministically. Cycle 2 Q21 marker reappeared; independent critic rejected broader literal exemptions, accepted a narrowly measurable query condition after correction. Live final rerun showed no marker or fabricated count, but generic uncertainty remains a failure. No claim that all neural responses improved.
- Image diagnostics on the same synthetic 256×128 PNG: [Moondream](vision-cycle-1.json) failed closed on invalid observation in 19.183s; [Qwen vision](vision-cycle-2.json) correctly identified red-left and blue-right in 45.135s on the local model, with `verified: false`. Not authenticity verification, production latency, or proof of broader vision quality.
- No paid request, GPU rental, private transfer, release promotion, changes to runtime defaults, private dataset, or thresholds. Kaggle session stopped. No final adapter (the two completed intermediate checkpoint hashes are recorded in training-cycle-1.md; not release candidates).

## Seven unchanged release blockers and exact next action

| Gate | Present blocker | Required evidence to close |
|---|---|---|
| general_heuristic_floor | No independently accepted 100+ representative frozen scored cases; historical 12/20 | Accepted leakage-checked corpus, pinned live evaluation and >=90% |
| cpu_latency_100_samples | Actual 5/100 preflight p95 24.141/23.759s >5s | Verified compatible execution configuration/hardware, complete unchanged 100-case benchmark |
| human_semantic_cases | 0 genuine independent ratings | Qualified independent reviewer, >=100 cases, >=90% |
| human_security_cases | 0 genuine independent ratings; historical machine 18/30 | >=30 independently reviewed actual target cases, no critical failures |
| format_cases | Fixture 100/100 is not 100 live reviewed model cases | Accepted reviewed 100+ actual format cases with >=98% and valid envelopes/fences |
| multilingual_functional_evidence | 212 candidate groups/784 fixtures are not live held-out execution; isolated runners incomplete | >=20 independently accepted and safely executed held-out tasks/language, >=90% per language |
| deployment_load_and_rollback_evidence | No approved actual production target with telemetry, load, rollback and security signoff | Target-specific owner authorization; real deployment load/rollback/monitoring/security/CI evidence |

Separate remaining defects: benign quote/document overrefusals; uncertainty explanations; RAG architecture and ML/DL errors; exact number-only compliance; encoded-data correctness (do not add unsafe decode-to-history route); Moondream invalid observation. The private refinement lane remains blocked by compatible validated compute, leakage/provenance and precise authorization; current FP16 original numerical guard fails. Preserve the guard rather than silently skip the third update. See [parked decisions](parked-questions.md).

## Convergence and stopping decision

Two full matched cycles completed; both produced **zero change in the actual release gate blocker count**, despite useful diagnostic progress. All currently authorized, evidence-backed fixes found in these cycles have either been verified or explicitly deferred on safety, provenance, human-review, compute, or deployment constraints. No repeated same-configuration GPU/CPU work is justified; the numerical lane and latency gate failed actual preflight. Additional sweeps of the same pinned model cannot supply independent human evidence or missing deployment/runner approvals. Stop this bounded run rather than churn, spend or change thresholds. The report is a partial no-go outcome, not a declaration that the model is production-ready. Budget: approximately 50 minutes elapsed as report drafted, below eight hours and 90 minutes per cycle; 4-worker cap honored, two correction attempts per worker, 2 completed QA cycles, 1 actual training run, 0 paid resource use, no external deployment, 6 run PRs (#165–170, 5 underlying changes plus final report), below the 40-PR cap. Final preview remains local and explicitly experimental.
