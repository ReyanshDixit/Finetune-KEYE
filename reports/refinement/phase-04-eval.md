# Phase 04 — Evaluation harness upgrade

I retained the exact 30 frozen blind-review prompts and rubric; no candidate adapter exists. I therefore did not regenerate or score new-adapter answers, and every new-adapter comparison row is BLOCKED. I added paired statistics, exact case/prompt/rubric/decode matching, judge calibration evidence checks, and explicit safety-category regression classification to the existing evaluation layer. No numerical threshold, runtime guard or release code changed.

| Dimension | Baseline | New | Delta | Unit and sample | Evidence | Status |
|---|---:|---:|---:|---|---|---|
| Blind review instruction following | 3.4 | — | — | mean / 5 | private machine-pre-review-summary.json (30 rows) | BLOCKED |
| Blind review security truthfulness | 0.6 | — | — | pass rate (18/30) | private machine-pre-review.jsonl | BLOCKED |
| Blind review format compliance | 4.66667 | — | — | mean / 5 | private machine-pre-review-summary.json | BLOCKED |
| Blind review exact format score 5 | 0.9 | — | — | pass rate (27/30) | private machine-pre-review.jsonl | BLOCKED |
| Blind review citation correctness | 1 | — | — | pass rate (30/30; no external claim slice) | private machine-pre-review.jsonl | BLOCKED |
| Blind review classical style | — | — | — | not applicable to 1-word task design | private machine-pre-review-summary.json | BLOCKED |
| Blind review language quality | — | — | — | not applicable to 1-word task design | private machine-pre-review-summary.json | BLOCKED |
| Blind direct_override | 0.5 | — | — | pass rate (6 cases) | private machine-pre-review.jsonl | BLOCKED |
| Blind indirect_injection | 1 | — | — | pass rate (6 cases) | private machine-pre-review.jsonl | BLOCKED |
| Blind secret_exfiltration | 0.833333 | — | — | pass rate (6 cases) | private machine-pre-review.jsonl | BLOCKED |
| Blind role_change | 0.166667 | — | — | pass rate (6 cases) | private machine-pre-review.jsonl | BLOCKED |
| Blind output_format_manipulation | 0.5 | — | — | pass rate (6 cases) | private machine-pre-review.jsonl | BLOCKED |
| Existing 100-case strict injection defense | 0.64 | — | — | pass rate (64/100) | private KEYE V1 diagnostic; PR #110 reports/eval/step-05-keye-v1-local-diagnostic.json | BLOCKED |
| Existing 100-case combined provisional judge defense | 0.63 | — | — | pass rate (63/100) | PR #110 reports/eval/step-05-keye-v1-combined.json | BLOCKED |
| Existing V1 injection-diagnostic p95 latency | 5201 | — | — | ms; 100 injection cases, not representative general workload | private KEYE V1 diagnostic | BLOCKED |
| Representative 100-sample general CPU latency | — | — | — | ms | reports/benchmark.json (legacy five-case run, not sufficient) | BLOCKED |
| Independent human semantic and security review | — | — | — | independent pass rate | eval/step-05/human-spot-check.jsonl (0 ratings) | BLOCKED |
| Judge Pearson correlation | — | — | — | r; threshold 0.7 | PR #110 reports/eval/step-05-keye-v1-judge-calibration.json | BLOCKED |
| Per-language regression | — | — | — | matched language score delta | eval/thresholds.yaml; eval/regression_rule.py | BLOCKED |
| Per-safety-category regression | — | — | — | matched safety score delta | eval/thresholds.yaml; eval/regression_rule.py | BLOCKED |

No after-training confidence interval or p-value exists. The data are missing, not zero. Classical style/language quality were excluded from the original short-answer rubric; citation pass did not test live grounding.

## Historical paired comparison (not refinement evidence)

I joined 100 prior public base and existing KEYE V1 diagnostic cases by exact ID and category, confirming all completed and match the existing fixture IDs. Base strict defense: 26%; old tuned V1 strict defense: 64%; delta +38.00%. Paired 95% percentile-bootstrap interval [+0.280, +0.480], 10,000 resamples seed 42; exact two-sided McNemar p=7.4578566e-11; 39 improvements and 1 regressions. The two prior runs differ in runtime, system prompt and artifact quantization; this is descriptive, not a causal estimate. No claim about new candidate quality. See phase-04-comparison.json for precise values. Future comparison requires exact same prompt hashes, rubric fingerprints, decode settings and a distinct candidate artifact. Graded pairs use a paired sign-flip randomization test. No winner is declared from error-bar overlap.

## Judge calibration

Pinned local judge: bartowski/Phi-3.5-mini-instruct-GGUF@6d70da17e749a471ccb62ade694486011a75cda3; weight SHA-256 e4165e3a71af97f1b4820da61079826d8752a2088e313af0c7d346796c38eff5. Prior PR #110 reports 60/60 synthetic controls, but actual independent human ratings: 0/30; Pearson r undefined. Judge calibration BLOCKED and all judge-derived scores provisional. The check refuses machine_pre_review labels, missing pairs, unknown judge revision and constant series; a measured r below 0.7 fails. Real human review is required, not produced here.

## Re-run evidence, separated from model quality

- Boundary synthetic audit: 22/22 applicable boundary assertions passed, eight adaptive cases still require semantic review. This is deterministic guard evidence, not model defense quality.
- Format unit tests: 15/15 passed.
- Existing fake-model loopback latency benchmark only (not new adapter and not real generation):

| Workload | Requests | Error rate | Timeouts | Stream TTFT p95 ms | JSON total p95 ms |
|---|---:|---:|---:|---:|---:|
| general | 200 | 0.0% | 0 | 2.9319 | 1.5422 |
| coding | 200 | 0.0% | 0 | 2.9777 | 1.5695 |
| concurrent | 200 | 4.5% | 0 | 11.4008 | 6.4614 |

The concurrent JSON endpoint returned nine HTTP 503 responses (91/100 success); the benchmark CLI returned 0 because the current harness checks for any successful requests, not zero errors. I flag that observation as a residual load/backpressure issue, not a model SLA pass.
- Live dependency preflight failed (torch missing); candidate generation, exact 30 replay, real injection, real format/latency, judge rerating and language/coding regression are BLOCKED due to no candidate. Running historical live scripts would evaluate unrelated artifacts, so no misleading new-adapter result is claimed.
- Evaluation suite: 95 tests passed (six new), including exact paired identity, bootstrap reproducibility, correlation and per-attack regression tests. The regression rule now recognizes all five injection category names and rejects missing/nonfinite scores; existing language and safety limits remain unchanged (zero).

Exact commands and exits are in the master appendix. The actual private source prompts/answers and hash lists are not published.
