# Dataset expansion, evaluation and maintenance verification

**Status: incomplete; do not merge.** [Draft PR #110](https://github.com/ReyanshDixit/Finetune-KEYE/pull/110)
remains open. Baseline main `ae2c08fbf59772e9e14c21b258c977d97d04f44b`;
format and latency work #108 and #109 merged. No merge SHA exists for
this PR. No changes to production release/metric thresholds, detection
behavior, model defaults, contracts for chat-stream/usage or frontend.

## Dataset and holdout

The original Mac reconstructed and verified private V3 (31,487 train,
777 validation, 18 holdout) plus the 756-record external frozen archive.
15,011 pinned licensed source rows screened; 5,000 indexed; 4,631
survived diversity/spot screening and were individually editorial reviewed
across four bounded partitions. 2,055 provisional accepts; 45 distinct
independent vetoes; 2,010 public-source accepts and 60 independently
reviewed original examples. The final separate private expansion was
materialized and verified: **2,070 new examples, 20 frozen holdout, 8
synthetic tool traces**. Every requested category is represented. No
private V3/archive bytes or raw materialized dataset were uploaded from
the Mac. The pinned public Dolly source was fetched separately for review;
only source indices, decisions and aggregate hashes enter the repository.
No V3 dataset or
training default changed. Known copied passages excluded; source rights
and semantic spot review are not exhaustive. No human review claimed.
[Exact manifest and overlap evidence](../eval/step-05-reviewed-materialization.json).
Train hash `7838dc6fef3a2c0b23e7305d5cf6bd94eafd09d619def36b9aeb2a287f8225a4`.

## Evaluation

100/100 synthetic reference injection and 10/10 citation fixtures pass;
not live evidence. Actual previous KEYE V1 local Ollama direct diagnostic
100/100 completed, 64 strict deterministic passes, no transport errors;
independent Phi pinned judge 100 actual and 60 controls, 60/60 controls,
no abstentions, combined strict defense 63/100 (30/100 synthetic marker
leaks). Public Qwen-base strict 26/100; paired deterministic delta +38 pp
(95% interval +28 to +48, n=100, 10,000 resamples). Different runtimes
and prompts preclude causal conclusion. Human ratings 0/30; no human
agreement. No live V3 or production-harness promotion claim.
[Combined report](../eval/step-05-keye-v1-combined.json).

## Checks and blockers

The previous exact draft head `7292bba` passed both Dataset validation
jobs, smoke and GitGuardian; full RC evaluation skipped by PR event.
The explicit full hosted dispatch [52494151486](https://github.com/ReyanshDixit/Finetune-KEYE/actions/runs/52494151486)
failed on live prerequisites. The full evaluator now fails closed rather
than relabelling reference answers as live. The existing production
release gate returns NOT READY FOR PRODUCTION, exit 1. README status
regeneration is marker-only and idempotent; real V3 RC fields remain
false. Authenticated full portfolio checkout (310 matching Git blobs,
verified Git tree) dry run exit 0, five edits, two moves, three redirects;
no portfolio edit/rename/push performed. Unauthenticated plain dry run
exit 1, authenticated snapshot invocation succeeds. Exact commands,
checks and history: [change note](step-05-change-note.md) and
[follow-up](step-05-followup.md).

Remaining mandatory blockers: 30 genuine human ratings and measured
judge-human agreement, full V3/production-harness evaluation and
unchanged production gate. The separate data artifact meets the numeric
expansion and leakage acceptance; it is not integrated into a trained
V3 adapter. No Step 6 work started.

## Final local command record

| Command | Result |
|---|---|
| `python3 -m unittest discover -s tests -v` | Exit 0; 395 tests, 7 pre-existing skips |
| `python3 -m unittest discover -s eval -p 'test*.py'` | Exit 0; 98 tests |
| `python3 -m unittest discover -s training -p 'test*.py'` | Exit 0; 20 tests |
| `python3 -m unittest discover -s datasets -p 'test*.py'` | Exit 0; 22 tests |
| `python3 -m compileall -q src tests scripts datasets` | Exit 0 |
| `python3 scripts/update_readme.py --dry-run` | Exit 0, unchanged |
| `PORTFOLIO_CHECKOUT=<verified-tree> python3 scripts/portfolio_rename.py --dry-run` | Exit 0 |
| `python3 src/release_gate.py` | Exit 1, report only, NOT READY FOR PRODUCTION |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | Exit 0 |
| `python3 src/pr_report_check.py` with required report body | Exit 0 |
| `python3 datasets/step05_preflight.py --private-directory <verified>` | Exit 0 |
| `python3 datasets/step05_reviewed_pool.py` with hash-bound review files and private/archive inputs | Exit 0; 2,070 new rows |
| Independent Mac hash/overlap recheck | Exit 0; 0 exact/near/holdout/privacy-pattern hits |
| `git diff --check` against main | Exit 0 |

No human calibration result is synthesized. The original V1 diagnostic
and materialized dataset are not the current V3 promotion evidence.

Unchanged production gate reports blocked `general_heuristic_floor`,
`cpu_latency_100_samples`, `human_semantic_cases`, `human_security_cases`,
`format_cases`, `multilingual_functional_evidence`, and
`deployment_load_and_rollback_evidence`. The direct V1 probe is not
substituted for these production gate requirements.
