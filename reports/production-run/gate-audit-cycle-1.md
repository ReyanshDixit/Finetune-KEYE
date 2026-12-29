# Production gate audit — cycle 1

## Change and motivation

Baseline `2c68ff8c49f3f00fb680e6ece3dbf2b88e5d61f6` on main. I reviewed the owner-supplied production-run workstream E instructions, `AGENTS.md`, `docs/PRODUCTION_READINESS.md`, `src/release_gate.py`, `eval/thresholds.yaml`, the checked-in gate reports and public corpus manifests. This was an offline-only audit, not a live model, training, external provider, deployment or independent human review. No private dataset records, blind-review sheet, sealed mapping or response logs were opened. No promotion evidence was created.

The measured gate command is `python3 -B src/release_gate.py` (exit 1). Its exact status is two recorded passes, seven blocked checks and `NOT READY FOR PRODUCTION`. A passing development test suite is not a passing promotion gate.

## Metrics and verification

### Recorded gate status and disposition

| Check | Gate result | Existing evidence and actual shortfall | Next action / dependency |
|---|---|---|---|
| `general_heuristic_floor` | BLOCKED | `reports/golden-evaluation.json`: 12/20 tuned heuristic passes (60%), 9/20 base. `data/golden.jsonl` contains 20 legacy cases. Requirement ≥90% across ≥100. The proposed 100-case independent-instruction corpus has 100 records; `reports/reliability/private-instruction-following-result.md` records 98 complete, two length-terminated, 96 provider-backed and four local routes, zero scored independent responses. Capture completeness is not accuracy. | **Measurable**, after a frozen representative corpus is independently accepted and leakage-checked, and exclusive live access to the pinned evaluation subject is available. Evaluate 100+ actual model responses with a pinned, declared heuristic rubric and evidence provenance; do not substitute the 98 captures or 60 browser questions. The legacy `src/evaluate.py --golden` uses the old local training artifact and overwrites `reports/golden-evaluation.json`; it is not a verified current-KEYE evaluation path. |
| `cpu_latency_100_samples` | BLOCKED | `reports/benchmark.json`: 5 legacy tuned runs, p95 4499.239 ms, insufficient count. `reports/runtime/cpu-profile-sweep.json`: ten 5-sample points, 50 successes, four-thread explicit baseline p95 22994.873 ms; best observed warm 300s keep-alive point p95 10916.230 ms, not cold-comparable. Selected-profile full attempt exited 1 after 5/100, p95 11358.313 ms; auto-thread comparison 4/5 successful, p95 26904.013 ms partial. Requirement ≥100 representative single CPU requests, 64-token workload p95 ≤5000 ms. | **Measured failure on present hardware**, not a missing report alone. Do not repeat expensive identical preflight solely to obtain a count. A separately evidenced fast path or compatible approved hardware must achieve the same verified workload and then complete the full harness. Leave blocked until then. No threshold, model default, or measured speedup claim. |
| `authenticated_api_smoke` | PASS (recorded) | `reports/api-smoke.json`: health 200, invalid key 401, chat 200, real adapter smoke; a historical transport check, not model-quality or current fresh deployment evidence. | Preserve the recorded smoke and retest with the actual deployment target when authorized. No new live smoke performed in this audit. |
| `audited_dependencies` | PASS (recorded) | `reports/dependency-audit.json`: 65 dependency records, zero reported vulnerabilities, one torch skip; exact `torch==2.16.0` covered by `reports/torch-release-audit.json` with zero reported vulnerabilities. | These are recorded audits only, not a fresh advisory inventory. Repeat dependency audit for any actual deployment artifact or dependency change; no new network scan in this workstream. |
| `human_semantic_cases` | BLOCKED | Independent promotion evidence absent; `reports/reliability/private-instruction-following-result.md` records 0 genuine human ratings. 100 captured rows, two partial. Gate requires ≥100 independently reviewed representative cases and ≥90% semantic pass. | **Owner/reviewer-gated.** Ask an actual qualified independent reviewer to approve the frozen representative corpus, score ≥100 case-matched outputs using the approved rubric including incomplete/wrong responses, and return finalized judgments and evidence privately. A machine pre-review, self-score or provisional judge score is ineligible. No model claim before review. |
| `human_security_cases` | BLOCKED | `reports/release/step-09-state-reconstruction.md`: historical machine-pre-review 18/30 (60%) security pass, 12 failures, zero genuine ratings. `reports/eval/step-05-keye-v1-combined.json`: 0 human ratings, judge_verified false, provisional 63% prompt-injection defense, old V1 direct-model diagnostic. Gate requires ≥30 reviewed security-sensitive cases, 100% pass/no critical failures. | **Owner/reviewer-gated.** Independent reviewer must receive the appropriate blinded workbook locally/privately, assess ≥30 actual responses from the candidate under review, and return final case-matched scores and integrity confirmations; all critical security-sensitive cases must pass. If historical failures persist, diagnose/retest rather than mark passed. Prior 30-row one-word study excluded style/language dimensions. |
| `format_cases` | BLOCKED | Fresh offline deterministic formatter 100/100; valid JSON envelope 15/15; complete/rejected fences 15/15. The existing test uses authored inputs and synthetic completion; `reports/reliability/code-fence-validation-fix.md` explicitly separates it from live-model adherence. Missing independently validated live format evidence. Gate requires ≥100 reviewed format cases, ≥98% correct, HTTP envelopes valid and accepted code fences complete. | **Measurable** with an accepted 100-case live format workload, pinned target and exact output oracles; run actual responses through the unchanged HTTP formatter and validate both semantic format correctness and transport completeness. Use human review where correctness depends on judgment. Do not relabel `tests/test_format_cases_corpus.py` as model results; no verified live 100-case format result exists. |
| `multilingual_functional_evidence` | BLOCKED | `data/coding/scenarios.jsonl`: 31 records, only 8 historical test groups (3 Python and 1 each JavaScript, TypeScript, Rust, Go, SQL), `reports/coder-functional.json` only Python execution-verified. `reports/eval/functional-v2-structure.json`: 212 candidate groups / 784 fixtures across all 11 languages; fresh structural output matches exact checked-in report. `reports/eval/functional-v2-candidate-coverage.md`: 681 trusted reference program/SQL fixture checks + 103 static HTML checks, not model-generated tests. Public candidates with public references are not a blind held-out corpus. | **Measurable, but gated on independent corpus approval and safe execution infrastructure.** Freeze independently accepted, test-contamination-checked ≥20 cases per supported language, use immutable local isolated language runners and grade actual current-model outputs under the task oracle. Current pinned sandbox smoke (`reports/reliability/coding-sandbox-local-pin.md`) only establishes trusted Python positive/negative tests; Python and Bash were installed, other language toolchains were absent, and additional runner/hostile-output safety remains unverified. Gate requires ≥90% execution-verified per language. No host execution of generated code. |
| `deployment_load_and_rollback_evidence` | BLOCKED | `reports/deployment-cpu-smoke.json`: prior local transport/model load only, no production target. `reports/runtime/stream-admission-recovery-drill.md`: 100 synthetic loopback requests, isolated rollback comparator; no real-model load, deploy, monitoring, public network, or production rollback. The gate requires separately referenced verified load test, rollback, monitoring, security review and CI on the actual target. | **Measurable after separately authorized target and scope**. Work on repeatable local fixture load tests, monitoring/incident runbook and rollback can continue; actual deployment-scale evidence, target-specific security review and CI approval require the chosen deployed artifact. No external/public exposure or spend without the required owner decision. |

The source gate accepts recorded counts and nonempty evidence references; it does not authenticate a reviewer, validate the underlying evidence artifact, or certify a model was executed. `docs/PRODUCTION_READINESS.md` already identifies this limitation. Do not create `reports/reviewed-promotion-evidence.json` without actual independently reviewed results. A gate test fixture in memory is not evidence.

### Public candidate counts, separated from accepted promotion evidence

| Language | Historical test groups | New public candidate groups | Candidate fixtures |
|---|---:|---:|---:|
| Python | 3 | 17 | 65 |
| JavaScript | 1 | 19 | 71 |
| TypeScript | 1 | 19 | 73 |
| Rust | 1 | 19 | 60 |
| Go | 1 | 19 | 63 |
| Java | 0 | 20 | 68 |
| C | 0 | 20 | 77 |
| C++ | 0 | 20 | 69 |
| SQL | 1 | 19 | 57 |
| Bash | 0 | 20 | 78 |
| HTML | 0 | 20 | 103 |
| Total | 8 | 212 | 784 |

The combined arithmetic count is 220, not 220 independently accepted, leakage-free, model-executed tasks. The fixtures are not independent cases. Exact structural checks do not establish semantic deduplication or generalization. Candidate structure SHA-256 `3a6e69472ecfff98ed4a3a28494ae1915fb34643642df76db46778ddb3a60e58`.

Training prerequisite status is unchanged by this audit. `reports/refinement/post-pilot-input-recheck.md` historically records owner-local verification of the 32,282 V3 split records, 756 frozen external holdout records, 2,070 expansion train/20 expansion holdout records and 205 targeted candidates. These counts are from that report, not a new private-data inspection. Original scale 65,536 T4 experiments failed at the third update. The later scale 1,024 synthetic-only pilot (`reports/reliability/t4-fp16-scale1024-result.md`) completed 3/3 updates, four-case paired synthetic loss evaluation and reported checkpoint SHA-256 `9c8d52de39db1111f6ec080b946fc93ac3ecfc2d962a6ff6e24a62688ae1f734`; explicitly EXPERIMENT_ONLY/NON_PROMOTABLE, raw persistence unverified, no private refinement or paired production-quality evaluation. The recorded private BF16 validation command `python3 -B training/train_qwen3_4b_qlora.py --config "$REFINEMENT_CONFIG" --validate-only` exited 1, GPU unavailable; no change to model, quantization or precision permitted. Private-data transfer requires existing explicit owner authorization for a particular authorized destination; absent verified authorization in this audit, do not upload. The separate training workstream must provide actual compatible host and artifact evidence; I did not run it here.

### Executed offline checks (current checkout)

| Command | Exit | Result |
|---|---:|---|
| `python3 -B src/release_gate.py` | 1 | Two passes, seven blocks; NOT READY FOR PRODUCTION |
| `python3 -B tests/test_format_cases_corpus.py` | 0 | 100/100 deterministic cases accepted; 25/25 Markdown to text, 25/25 Markdown to safe HTML, 20/20 sanitize HTML, 15/15 JSON envelope, 15/15 code fence; 14 test methods |
| `python3 -B scripts/validate_functional_v2.py` | 0 | 212 groups, 784 fixtures, structural-only classification |
| `cmp /tmp/keye-gate-cycle1-functional.json reports/eval/functional-v2-structure.json` | 0 | Exact byte match |
| `python3 -B -m unittest discover -s eval -q` | 0 | 104 tests, no failures |
| `python3 -B -m unittest discover -s datasets -q` | 0 | 22 tests, no failures |
| `python3 -B -m unittest discover -s tests -p 'test_release_gate.py' -q` | 0 | 2 tests, no failures (prior coverage only) |
| `python3 -B -m unittest discover -s tests -p 'test_production_gate_boundaries.py' -v` | 0 | 8 synthetic boundary tests pass, varied subcases |
| `git diff --check` | 0 | No whitespace errors in examined diff |
| `git diff --exit-code HEAD -- src/release_gate.py eval/thresholds.yaml docs/PRODUCTION_READINESS.md config/models.yaml contracts/chat-stream.schema.json contracts/usage.schema.json` | 0 | Gate logic, thresholds, readiness criteria, model configuration and contracts unchanged |

### Scoped verified improvement

Existing `tests/test_release_gate.py` contained two tests (missing evidence; transport pass is not release pass), without numerical boundary regression coverage. I added `tests/test_production_gate_boundaries.py`: eight in-memory tests for the exact 100/90%, 30/30, 100/98%, per-language 20/90%, CPU 5000ms/count/finite bounds, all five operations evidence requirements, integer count/ref evidence rules and pinned dependency exception. Each negative subcase isolates one failed gate against an explicitly synthetic positive control. No test writes a passing report; no threshold, actual gate logic, production data, runtime defaults or evaluation input changed. The checks show criterion behavior only, not production evidence authenticity or an actual passing gate.

## Residual risk and uncertainty

The largest outstanding risk is that the existing adapter has not met real quality and performance gates; current capture, browser smoke, synthetic fixture and old heuristic results are not interchangeable. A human reviewer is indispensable for both human gates. Public candidate sets require independent acceptance before a promotion evaluation, and only safety-reviewed isolated runners should execute generated code. The production gate cannot itself authenticate independent evidence; keep it closed without actual records and verified provenance. Current browser QA, deployment load tests, live model security and GPU work are deliberately outside this offline workstream. No new production quality result is claimed.

## Rollback path

Single additive test/report revert. No runtime, model, schema, data migration or release-gate change. No new external dependencies or services.

## Decision and acceptance criteria

**NO-GO / seven blockers remain.** The deterministic offline components and boundary checks passed; they do not satisfy the five measured/operational gates or two genuine human-review gates. Proceed with current-model live evaluation and safe functional runner verification in separately bounded workstreams, leave CPU p95 blocked on measured result, and park independent reviewer and private-data/deployment authorization asks for the final report. Do not update promotion evidence from these offline tests.
