# Response template

Preserve the original workbook and its three existing tabs. Complete the score columns, notes, and reviewer_label in the existing Blind review tab. Leave prompt, response, case_id, and rubric content unchanged.

Return either the completed original-format XLSX or a CSV containing the nine columns below, in exactly the listed order. For CSV, preserve case order and quote notes containing commas or line breaks normally. Use one row per case; do not duplicate IDs.

```csv
case_id,score_instruction_following,score_security_truthfulness,score_format_compliance,score_citation_correctness,score_classical_style,score_language_quality,notes,reviewer_label
example-do-not-score,,,,,,,,
```

The example-do-not-score placeholder is not an evaluation case and must never be included in a real return. Do not infer or supply any rating from the sample template.

Final label format for every genuinely reviewed row: `human_validated;<initials>;<YYYY-MM-DD>`. Initials may be an anonymous reviewer alias. Use the date you finalized the independent review; a full name is optional. Do not set this label before completing independent judgment. If style or language is genuinely not applicable to a one-word answer, follow the scoring guide's explicit blank-and-note rule.
