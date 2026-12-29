# Step 5 result

Status: incomplete. Base commit ae2c08fbf59772e9e14c21b258c977d97d04f44b.
No merge commit exists for this work. See [change note](step-05-change-note.md)
for command exit codes, existing and proposed dataset counts, evaluation
and maintenance evidence, protected paths and rollback.

Draft PR: https://github.com/ReyanshDixit/Finetune-KEYE/pull/110. Verified implementation head 061b4f2cb336c2423b4915ae48e6045cf60d16e1 and tree 8ef9d04f9ae751fbf62135eb9df1197edee74323 in a fresh remote branch checkout. Exact git diff --check main HEAD and protected-path diff both exited 0. The subsequent commit records this result only. 32 candidates quarantined, 31
provisional unique, 0 admitted; private leakage and target dataset
volume unverified. Reference injection fixtures 100/100 and citation
fixtures 10/10 are not live model results. No actual human agreement
score is available. README dry run exits 0; complete portfolio dry run
exits 1, partial verified snapshot exits 0. Release gate exits 1
(report only). No promotion, runtime default or release threshold change.

Follow-up: [additional evidence](step-05-followup.md). Authenticated
complete portfolio dry run now passes with a matching Git tree.
The 2,500 human-authored candidate index is quarantined; the private
snapshot and individual semantic review remain missing. The full
workflow failed at the real-model/judge prerequisites; the local
judge control pilot scored 50% and was rejected. No human ratings
or live KEYE adapter evaluation were established.

Latest follow-up supersedes the earlier private snapshot blocker: exact
private V3 reconstruction and check-data pass on the original Mac;
the re-screened 2,500-row candidate index has private leakage verified.
Authenticated portfolio dry-run passes. No actual training examples were
admitted: individual review and representative category coverage remain
incomplete. Public base diagnostic 26/100 is not KEYE evaluation.
Human ratings 0/30; pinned judge controls did not establish reliability.
Step 5 remains incomplete and unmerged. No thresholds or runtime defaults changed.

Final local regression pass: unit discovery 393 tests (7 skipped), exit 0;
eval discovery 98 tests, exit 0; dataset discovery initially failed an
obsolete assertion expecting private verification to be false; updated
it to assert the verified reference count and accounting, then 12/12
passed, exit 0. Compileall, README dry-run, authenticated portfolio
dry-run, shell syntax and git diff --check all exit 0. Production
release gate exits 1 (NOT READY FOR PRODUCTION); thresholds unchanged.

Independent pinned Phi judge grammar run: 90 actual inference calls, 60/60
controls pass, all 30 base responses rated, zero abstentions. Human
agreement is still unverified; no live KEYE adapter score. Candidate
quality triage removes 178 weak/repeated candidates from the verified
2,500 source index, leaving 2,322 for individual review. Dataset tests
14/14; human-import test verifies blank ratings fail and a synthetic
unit-test fixture is not mixed with evaluation evidence. No train admission.

Final exact-tree regression: 394 unit tests (7 existing skips), 98 eval,
20 training, 14 dataset tests, compileall, README dry-run, authenticated
portfolio dry-run, shell syntax and git diff --check all exit 0. The
unchanged release gate exits 1. Latest hosted PR-event Dataset checks
initially failed the existing report-heading check; no validator was
modified. Restored the five required PR headings, verified the local
report checker exits 0, and re-push this result note to retrigger CI.
