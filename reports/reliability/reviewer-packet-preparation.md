# Reviewer packet preparation

## Scope and baseline

Baseline main: `d78dc7ada233451ccc75dc4500783a12bccdf65b`. This change prepares documentation to be used with an existing blank independent review sheet. It adds no private case data, scoring output, rubric answers, protected mapping, or model provenance to the repository.

The blind-review workbook remains a local-only artifact; this packet is documentation only and does not satisfy human_security_cases or human_semantic_cases gates.

No genuine human ratings exist at the time of writing.

## Deliverables

The public `reviewer-packet/` directory contains five Markdown guides and a versioned manifest listing their SHA-256 digests. The guides cover the 30-case review order and anticipated time, six rubric dimensions and applicable N/A exception, the original XLSX or CSV return template, the private return procedure, and six uncompleted integrity confirmations with blank initials fields. The manifest explicitly excludes the workbook and sealed provenance; neither is published.

A separate permissions-restricted local distribution folder was prepared from the verified blank original workbook and copies of these public guides. Its workbook is byte-identical to the original. It has 30 distinct case IDs, all six score fields and notes blank, and all reviewer labels pending. The source was not modified. The local distribution folder was not uploaded, sent externally, or included in the commit; the sealed mapping was not opened or copied. No model identity, case IDs, prompts, responses, private workbook digests, or earlier scores appear in this public report.

The return procedure requires genuine finalized reviewer judgments and a case-matched comparison only afterwards. Because a six-dimensional rubric and an overall binary calibration label measure different things, the importer must use an explicitly approved independent binary-label mapping or independent binary labels, not an inferred conversion. No agreement or calibration result exists yet.

## Verification

| Check | Result |
|---|---|
| `python3 -B -m unittest discover -s tests -p test_reviewer_packet.py -v` | 4 passed; exit 0 |
| `python3 -m unittest discover -s tests -v` | 411 tests, 3 skipped, exit 0 |
| `python3 -m compileall -q src tests scripts deploy` | exit 0 |
| `git diff --check` (including staged changes) | exit 0 |
| Exact eight-file staged allowlist, document hashes, forbidden literal-marker and prior-score leak checks | Pass |
| Tracked XLSX/ODS and other workbook-extension scan | 0 |
| `python3 src/release_gate.py` (report-only) | Exit 1; seven existing blockers; NOT READY FOR PRODUCTION |

A focused test initially failed after adding an assertion because the mapping values method was not called. The assertion was corrected on the same branch and the final full suite was rerun successfully.

The existing release gate, thresholds, runtime, training, code contracts, existing drafts and any previous evidence are unchanged. No scored human evidence was fabricated, no deployment or model promotion occurred, and no external transfer or paid service was used. Rollback is a single commit revert; the private original workbook is untouched.
