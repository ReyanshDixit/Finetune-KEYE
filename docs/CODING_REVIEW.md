# Verified independent coding review

A second coding agent reviewed the separate worktree. Its raw report was not merged: quantitative claims mixed scenario groups with stage records, and it inferred tests beyond its permitted source scope. The following findings were independently checked against the manifest, scenarios, and evaluation code.

- 31 hand-authored groups: 18 train, 5 validation, 8 test. Adding 20 MBPP training-only groups yields 38 training groups and 74 training records. Validation has 15 records; test has 24.
- Python has 26 **training records**, not 26 groups. There are two hand-authored Python training groups (six records) plus 20 MBPP writes. The eight held-out groups include three Python tasks, and one each in JavaScript, TypeScript, Rust, Go and SQL.
- Java, C, C++, Bash and HTML do not have held-out groups. Training examples establish exposure, not proficiency.
- The current generator only performs full write-review-revise evaluation on Python. No non-Python functional pass can be claimed.
- Split-group and normalized prompt uniqueness checks do not prove semantic decontamination. Future data expansion should add near-duplicate checks and independent test cases.
- A static AST filter is not sufficient for hostile-code isolation. In particular, an exit code alone can be misleading if execution terminates before tests. Require explicit test-completion evidence and preserve container limits.
- Prioritize functional test expansion, adversarial edge cases, explicit format checks, and test-guided retention of a passing first draft. Do not expand claims of language mastery until these are measured.
