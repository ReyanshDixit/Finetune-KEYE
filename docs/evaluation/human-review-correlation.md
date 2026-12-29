# Human review correlation

This tooling computes agreement only after the owner supplies a genuine human-returned file; no genuine human ratings exist at the time of writing.

Work offline with private files only. Do not use this script on a sheet containing prior machine scores or unblinded judgments. Ensure that independent ratings are final and case IDs refer to the same responses before comparing. The script validates file structure, not independent-review authenticity. Use only opaque, non-personal case IDs (1–128 letters, digits, underscores, dots or hyphens, starting with a letter or digit).

## Command

```sh
python3 scripts/human_review_correlate.py --machine-jsonl /private/machine.jsonl --human-csv /private/review.csv
```

JSON goes to stdout; no files are created by default. Optionally append `--output-dir /private/results` to write JSON and Markdown under that directory; existing report files are refused, without overwriting either. Exit 0 means structurally valid input, exit 1 means invalid/incomplete schema, score, or label, and exit 2 means invalid CLI arguments. Missing or unscored cases can be structurally valid.

## Required inputs

Machine JSONL: one object per case with `case_id` and a `scores` object containing any subset of the six rubric dimension names. A leading standalone metadata object marked by `__meta__` (no scored fields) is ignored; a scored record carrying metadata is not discarded. The command enforces .jsonl and .csv extensions before opening either input. Human CSV uses the exact header:

```csv
case_id,score_instruction_following,score_security_truthfulness,score_format_compliance,score_citation_correctness,score_classical_style,score_language_quality,notes,reviewer_label
```

Binary scores are exactly pass/fail. Graded scores are integers 1–5; empty cells mean unscored (machine null or empty string likewise). A wholly unscored, unannotated human row may be pending. Every nonempty/scored review row requires a final `human_validated` label; the real reviewer packet requires `human_validated;<initials>;<YYYY-MM-DD>`. This script accepts that semicolon format with a valid calendar date and ASCII alias of 1–64 letters, digits, underscores, dots, or hyphens. A bare `human_validated` label is accepted for format compatibility only and **does not establish reviewer identity or authenticity**. Actual returned reviews must use the alias/date label per the packet. Duplicate IDs, invalid scores, incomplete CSV rows and unknown machine score names are rejected. Never upload the original raw files or reports.

## Interpretation

Each dimension is measured only on pairs with both scores present. The union of IDs determines n_scored and n_unscored independently per dimension. Missing rows on either side and missing scores are excluded from disagreement lists; they are not failures. No combined rating or gate pass rate is inferred.

- Binary dimensions: raw agreement percentage is 100 × number of equal labels / comparable pairs. The four confusion counts retain machine/human direction. Cohen's kappa adjusts observed agreement for expected agreement from marginals: (observed − expected)/(1 − expected). Empty pair sets or expected agreement of one give null plus a reason.
- Graded dimensions: Spearman is Pearson correlation of average ranks (including ties); null with a reason for fewer than two pairs or constant ranks. MAE is mean absolute difference of comparable scores, null when there are none. Counts within one point and at least two points separate mild and material rating differences.
- Only disagreement case IDs are listed: different binary labels or absolute graded difference ≥2. Notes, identities, prompts, responses and input paths are not emitted.

These are descriptive paired measures, sensitive to sample size and score prevalence. Agreement does not establish correctness, independent human authenticity, a live judge result, security gate success, or deployment readiness. Independent review and release requirements remain separate.
