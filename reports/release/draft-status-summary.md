# Draft status summary

Baseline: `ae2c08fbf59772e9e14c21b258c977d97d04f44b`. I inspected current main and the exact heads of both open, unmerged drafts. Neither draft is modified, rebased, closed, or merged by this reconciliation.

## PR #110 — Step 5

[PR #110](https://github.com/ReyanshDixit/Finetune-KEYE/pull/110), branch `agent/05-data-eval-readme-portfolio`, head `8451290b5ada9eec8250565fe68522c20283ba45`. The draft contains scoped dataset expansion and leakage checks, provenance-index and curated synthetic files, injection/citation/statistical evaluation, README status automation, and portfolio rename dry-run planning. See the [result](https://github.com/ReyanshDixit/Finetune-KEYE/blob/8451290b5ada9eec8250565fe68522c20283ba45/reports/audit/step-05-result.md) and [materialization evidence](https://github.com/ReyanshDixit/Finetune-KEYE/blob/8451290b5ada9eec8250565fe68522c20283ba45/reports/eval/step-05-reviewed-materialization.json).

- Fact check: materialization records `actual_private_bytes_uploaded: false`; the 2,070 private candidate training rows remained separately materialized locally, not public raw private data in #110. The branch does include 20 frozen holdout rows and curated/indexed evidence. Do not expose private artifacts, raw source material, or train/eval mappings.
- Separately reviewable, not automatically mergeable: `.github/workflows/readme-sync.yml`, `scripts/update_readme.py`, `scripts/portfolio_rename.py`, associated docs/tests. Extracting a clean component PR would require a separately scoped decision and appropriate verification; auto-generated PR behavior is unverified. Portfolio authenticated dry-run verified 310 blobs with 5 edits/2 moves/3 redirects proposed only.
- Blocking full draft: genuine human calibration 0/30, full live release evidence absent and gate exit 1; no trained V3 integration. Do not commit private 2,070 rows or promote unverified results.

## PR #111 — refinement cycle 1

[PR #111](https://github.com/ReyanshDixit/Finetune-KEYE/pull/111), branch `agent/refinement-cycle-1`, head `756d167160c0edfa8ecfe737e214bdff99732b72`. It records 12 machine-pre-review failure corrections (audit-only), 205 balanced separate synthetic training candidates, the verified original parent adapter and configuration, corrected existing trainer loss masking and checkpoint mechanics, paired evaluation/calibration helpers, and the blocked gate. See [master report](https://github.com/ReyanshDixit/Finetune-KEYE/blob/756d167160c0edfa8ecfe737e214bdff99732b72/reports/refinement/MASTER-REFINEMENT-REPORT.md).
- Separately reviewable: preflight checks, exact mask and checkpoint integrity unit tests, regression tests and phase 0–7 documentation. Four applicable hosted checks passed; full live eval skipped. Offline checks do not prove GPU tokenizer or optimizer resume correctness.
- Blocking full draft: GPU unavailable, no new trained adapter or after-training matched evaluation, genuine human review absent, unchanged gate exit 1. Do not publish raw private correction pairs, training inputs, parent weights or review mapping.

**Neither draft should merge with private data included.** Neither draft should merge with private data included until the dependency gates in `docs/PRODUCTION_READINESS.md` are satisfied. Private data remains private even after the gates pass unless explicitly authorized for disclosure.

Recommendation: #110 keep draft, #111 keep draft. First reconcile the state and verify actual independent human evidence and authorized compatible GPU preflight. Then consider a deliberately isolated maintenance-only PR if dependency and workflow checks pass; resolve full Step 5 and refinement blockers before merging the respective drafts. No assertion of release readiness or adapter promotion is made.
