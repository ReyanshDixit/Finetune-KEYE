# Functional evaluation candidate corpus v2

This is a separate, test-only staging corpus. All records are explicitly `heldout_candidate`, not approved held-out evaluation evidence or training data. I leave `data/coding/scenarios.jsonl` and the existing evaluation and training paths untouched. Do not feed these prompts, references or fixtures into training or use them to tune outputs or gate thresholds. Since this is a public candidate artifact with references, it is not a blind or secret evaluation set. Independent review and contamination checks are required before freezing a promotion benchmark.

The 212 new groups cover the count deficit against 20 per language in the historical eight-group corpus. Similar algorithmic concepts recur across languages; this is language coverage, not 212 globally independent problem types. The 784 checks are fixtures, not 784 independent cases.

Each JSONL row has `case_id`, `language`, `split`, `source`, `task`, `reference`, `cases`. Cases use one of three forms:

- Standalone programs: `stdin` and exact `stdout` strings; a documented empty output is valid. Inputs are bounded by each task.
- SQLite: synthetic `setup_sql`, ordered `expected_columns` and typed `expected_rows`; reference is a read-only query.
- Static HTML: closed `check` and `expected` strings for `count`, `attr`, `text`, `child` and `desc` selectors. This is structural checking, not browser or accessibility certification.

Run the non-executing validator from the repository root:

```sh
python3 -B scripts/validate_functional_v2.py
python3 -B -m unittest discover -s tests -p 'test_functional_v2.py' -v
```

The validator checks structure, exact language/file counts, fixture shapes and lexical duplication against canonical tasks, and emits SHA-256 per file. It does not execute reference or generated code, establish semantic diversity, validate a model, or establish human review. See [candidate verification](../../reports/eval/functional-v2-candidate-coverage.md) for reference test coverage and missing safe runner prerequisites. Use an independently reviewed, pinned, network-isolated runner before evaluating generated programs. Never run generated code on the host.

## Reproducing the static HTML reference checks

```sh
python3 -B scripts/verify_functional_html_references.py
python3 -B -m unittest discover -s tests -p 'test_functional_html_references.py' -v
```

I now reproduce the 103 static checks for the 20 authored HTML references in the committed candidate corpus. The command compares the entire candidate structural report to the recorded snapshot and rechecks the HTML file digest before parsing. Its bounded, allowlisted fragment parser checks literal attributes, stripped descendant text, element counts, immediate-child counts and descendant counts. Singular selectors must match exactly once and missing attributes fail. It rejects malformed explicit nesting, duplicates, unsupported tags and attributes, and references outside the corpus's local filename/fragment subset. It never renders HTML, launches a browser, fetches assets, or executes scripts.

This is a conservative parser for these authored references, not HTML5 conformance, a sanitizer, cross-site scripting certification, accessibility testing, or functional execution of generated outputs. It produces only `STATIC_CANDIDATE_REFERENCES_ONLY_NOT_RELEASE_EVIDENCE`. An unchanged snapshot and successful reference fixtures do not establish independent human review, model performance, new holdout admission, or promotion eligibility.
