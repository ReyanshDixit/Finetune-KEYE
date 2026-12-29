# Human review correlation tooling

Baseline: `ff4da09bf34f85e1c4a113050ca6e8ee1afec572`.

The human_security_cases and human_semantic_cases gates remain BLOCKED; this tooling does not satisfy either gate.

No private workbook, sealed provenance, or prior real review JSONL was opened for this task. No genuine human ratings exist at the time of writing. Only synthetic temporary fixtures were used. No paid service, live model, training, promotion, deployment, runtime change or threshold change was involved.

## Delivered files

| Path | Purpose |
|---|---|
| `scripts/human_review_correlate.py` | Offline, stdlib-only paired six-dimension agreement calculator with strict data validation, redacted output, and optional exclusive report generation |
| `tests/test_human_review_correlate.py` | Synthetic CLI regression tests for metric oracles, label refusal, privacy, incomplete inputs, and file behavior |
| `docs/evaluation/human-review-correlation.md` | Exact invocation, rubric input schema, interpretation, limitations, and local privacy instructions |
| `reports/reliability/human-review-correlation-tooling.md` | Scoped verification evidence and remaining blockers |

## Verification

- Synthetic focused suite: 17 tests, exit 0.
- Full repository suite: 447 tests, 3 skipped, no failures (41.042 seconds), exit 0.
- `python3 scripts/human_review_correlate.py --help`: exit 0.
- `python3 -m compileall -q src tests scripts deploy`: exit 0.
- Staged diff check and exact four-file allowlist: pass.

Synthetic evidence covers perfect six-dimension agreement, binary total disagreement, balanced confusion (raw agreement 50%, kappa 0), graded ties (Spearman 5/6, MAE .75), material disagreement IDs, unscored rows, degenerate coefficients, duplicate IDs, invalid scores and labels, incomplete input, extension validation before file open, standalone metadata, malformed IDs and CLI errors without raw input echo. Tests verify no default output files, exclusive explicit outputs, and absence of private notes or aliases in generated reports.

The script produces separate dimension metrics only. Human identification still requires independently returned evidence, not just a syntactically valid label. A missing or unscored pair does not become a disagreement. Outputs contain opaque case IDs and descriptive metrics only and must stay private. No live-model or independent scoring evidence was created. Rollback: revert the additive scoped commit; no data or runtime migration.
