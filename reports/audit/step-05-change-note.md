# Dataset, evaluation and maintenance hardening

## Change and motivation

I added a quarantined, source-aware expansion pilot and a frozen
holdout, an evaluation-only adversarial suite, request-bound citation
checks, paired confidence intervals, a guarded README regeneration
workflow and a dry-run case-study migration. I did not promote any
model, admit candidate training rows or change runtime defaults.

## Preconditions

I pulled main at `ae2c08fbf59772e9e14c21b258c977d97d04f44b`.
The local GitHub CLI search for the merged output-format PR returned
exit 4 because no CLI login is available. The authenticated repository
connection confirmed [#108](https://github.com/ReyanshDixit/Finetune-KEYE/pull/108)
and [#109](https://github.com/ReyanshDixit/Finetune-KEYE/pull/109) merged,
and the local tree contains `src/output_format.py`,
`scripts/benchmark_latency.py` and
`reports/audit/step-04-result.md`. There were no open PRs at baseline.

| Existing snapshot | Train | Validation | Holdout |
| --- | ---: | ---: | ---: |
| V3 private manifest (bytes not present) | 31,487 | 777 | 18 |
| V3 public preflight manifest | 6,782 | 18 | 18 |
| model-one-v1 | 2,576 | n/a | 644 |
| multilingual-v1 | 798 | n/a | 187 |

The existing offline leakage checks passed on the two checked-in
train/holdout pairs. Full private leakage remains unverified. The
evaluation contract previously required nine stable top-level fields;
new measurements are optional. README had no status marker pair or
regeneration workflow. Portfolio metadata and case-study definition
were verified through the repository connection but the local
authenticated clone is unavailable.

## Modified files

| Path | Change | Requirement |
| --- | --- | --- |
| datasets/keye-step-05/README.md, manifest.json, holdout.jsonl, quarantine.jsonl | Frozen 20-dialogue holdout and 32 quarantined candidate dialogues; provenance and review constraints | B1–B6 partial |
| datasets/step05_preflight.py, datasets/test_step05_preflight.py | Existing PromptIndex, normalized pairs, exact holdout prompt and answer checks, privacy and injection separation, private manifest verification | B3–B5 |
| reports/eval/step-05-expansion.json | Public screen evidence, explicit zero admitted examples | B2–B6 |
| eval/step-05/injections.jsonl, manifest.json, citation-cases.jsonl, human-spot-check.jsonl | Frozen 100 synthetic injection cases, 10 citation/freshness checks, 30 unscored calibration records | C2–C5 partial |
| eval/step05_metrics.py, eval/test_step05_metrics.py | Deterministic checks, matched-ID paired bootstrap, judge provenance and calibration guards | C2–C5 |
| contracts/eval-report.schema.json, eval/contract_validator.py | Optional rate and paired interval fields, validate bounds; required fields unchanged | C1 |
| eval/compare_model_one.py, eval/harness.py, eval/token_budget_eval.py | Record paired intervals without threshold changes | C4 |
| reports/eval/step-05-injection-fixtures.json | Reference fixture evidence, not live performance | C2–C5 |
| docs/eval/methodology.md | Metrics, limits, revision and CI method | C6 |
| README.md, scripts/update_readme.py, .github/workflows/readme-sync.yml, docs/runtime/readme-sync.md | Marker-only generation, PR-only workflow, conditional exact-head green-required-check auto-merge | D1–D4 |
| scripts/portfolio_rename.py, docs/portfolio/rename-plan.md | Read-only default, explicit clean local apply, diffs/moves/redirects, partial snapshot dry run | E1–E4 partial |
| tests/test_step05_maintenance.py | Idempotency, marker integrity, dry-run and collision tests | D3/E2 |

## Unchanged files and scope

| Protected path | Reason |
| --- | --- |
| contracts/chat-stream.schema.json, contracts/usage.schema.json | Existing transport and usage contracts |
| src/release_gate.py, eval/thresholds.yaml | Existing release and evaluation thresholds |
| src/prompt_guard.py | Existing detection behavior |
| src/web_search.py | Existing provider behavior |
| config/models.yaml, apps/web/ | Model defaults and UI unchanged |
| Existing training and holdout JSONL, model/adapter artifacts | No promotion or mutation of frozen data |

The protected-path Git diff returned exit 0. All new examples are
synthetic and the four web-grounded examples use paraphrased official
documentation. I screened 5,949 existing public rows, rejected one
near-duplicate, and retained 31 provisionally unique candidates in
quarantine. The 20 new holdout dialogues have zero exact public prompt
or answer overlaps and no PromptIndex near-duplicate prompt match.
Evaluation injection sentence overlap was zero against the available
public corpus. There are zero newly admitted training examples because
the verified private splits and independent quality review are absent.
The 2,000–5,000 net-new requirement is not met; I did not multiply
synthetic templates to satisfy a count.

## Metrics and verification

The frozen injection suite contains 20 prompts in each of direct
override, indirect retrieved-text injection, secret exfiltration,
role change and output-format manipulation. The deterministic
reference fixture passes 100/100 (20/20 per class). Intentionally
incorrect answers are detected by the negative controls. The ten
request-scoped citation/freshness fixtures pass 10/10. These are
fixture scores, not measured model defense rates. The 30 human
calibration records have zero human or live judge ratings. No
independent judge agreement is available. Paired intervals report
10,000 matched resamples, seed 42, 95% percentile interval and n.

| Exact command | Exit | Result |
| --- | ---: | --- |
| python3 -m unittest discover -s tests -v | 0 | 393 run, 7 skipped |
| python3 -m unittest discover -s eval -v | 0 | 96 passed |
| python3 -m unittest discover -s training -v | 0 | 20 passed |
| python3 -m unittest discover -s datasets -v | 0 | 10 passed |
| python3 -m compileall -q src tests scripts eval datasets training | 0 | compiled |
| bash -n run.sh && bash -n scripts/smoke-api.sh | 0 | syntax |
| python3 scripts/update_readme.py --dry-run | 0 | Unchanged after regeneration |
| python3 scripts/portfolio_rename.py --dry-run | 1 | CLI auth unavailable |
| python3 scripts/portfolio_rename.py --dry-run --checkout /tmp/keye-portfolio-snapshot | 0 | partial verified snapshot, 3 edited paths, 2 moves, 3 redirects |
| python3 datasets/check_leakage.py --dataset datasets/multilingual-v1 | 0 | 798/187, zero leaks |
| python3 datasets/check_leakage.py --dataset datasets/model-one-v1 | 0 | 2576/644, zero leaks |
| python3 datasets/step05_preflight.py | 0 | 31 provisional, zero admitted |
| python3 eval/step05_metrics.py | 0 | 100 reference cases, 10 citation fixtures |
| python3 src/release_gate.py | 1 | Report only: NOT READY FOR PRODUCTION |
| bash -n /tmp/keye5-results/readme-workflow.sh | 0 | Parsed workflow shell |
| git diff --check main HEAD | 0 | confirmed in fresh remote-branch checkout |

The release gate passed authenticated API smoke and audited dependency
evidence but blocked general heuristic floor, CPU latency, human
semantic/security/format reviews, multilingual functional evidence
and deployment/rollback evidence. No threshold change.

## Residual risk and uncertainty

The private snapshot is unavailable in the connected cloud environment;
the personal Mac was offline and Library searches did not locate the
archive. Live model/judge scoring credentials (HF_TOKEN and OPENAI_API_KEY unset), local model runtime, CUDA and independent human review were not available. I have not established readiness or 2,000 net-new
training rows. Portfolio full-clone access and workflow token
permissions/hosted generated-PR behavior remain unverified.

## Rollback path

The candidate changes are independent of runtime and training defaults.
Revert the PR if necessary; the original datasets and frozen holdouts
remain untouched. Keep the quarantined dataset out of training and do
not enable release promotion based on fixture success.

## Decision and acceptance criteria

Step 5 is incomplete; blocker: complete private V3 splits, 2,000–5,000
net-new independently reviewed training examples, live pinned judge
and 30 human labels, and authenticated full portfolio dry run are not
established. The existing release gate remains blocked. Do not merge
with the unresolved required checks or start Step 6.

## Additional evidence

See [follow-up verification](step-05-followup.md). The authenticated
complete portfolio source-tree dry run is now resolved (exit 0).
The no-argument CLI clone path remains unavailable locally, but the
verified snapshot covers all tracked files. The candidate review pool
now contains 2,500 source-indexed human-written examples pending
private leakage and semantic review; no training row was admitted.
The explicitly dispatched full hosted evaluation failed and the
original release gate remains blocked, so this PR is not ready to merge.

Latest evidence: private V3 hashes and record counts verified, private
preflight exit 0, 2,500 source-indexed candidates cross-checked against
38,283 reference rows, authenticated full portfolio dry-run exit 0.
See [follow-up report](step-05-followup.md). Outstanding blockers:
2,000–5,000 individually reviewed training additions with the required
category mix; reliable pinned live judge with 30 genuine human ratings;
live KEYE evaluation. Step 5 is incomplete; do not merge.

Final independent pinned Phi control run scored 60/60 controls and 30
actual public-base response samples (no abstentions). Human agreement
remains unverified; no real ratings supplied. Quality triage removed
178 repeated/weak items; 2,322 candidates remain for individual review,
none admitted. Do not merge or start Step 6.

## Latest status (supersedes historical blockers above)

The verified private dataset, authenticated portfolio dry-run, 2,070-row
reviewed local expansion and independent pinned live V1 judge are now
established. Source indices, decisions, manifests, and diagnostic outputs
are stored in the draft branch; the private training file remains local.
Final local verification rechecks all existing suites and protected
paths. The genuine human rating packet is still 0/30; unchanged
production release gate fails. Full live V3/harness evidence is absent.
Step 5 is incomplete; no merge or promotion authorized. No Step 6 work.
