# Proposed semantic review corpus

## Scope and baseline

I pulled clean main at `20c27a5759d23a7ba094af0e603ca877e05451bf` before branching. This is an additive evaluation-input proposal, not a scored benchmark or a new private, contamination-proven holdout. I prepared individually authored prompts, checkable rubric requirements and short behavior requirements only. No expected answer texts, generated model responses, human ratings, human reviewer names, signatures or promotion evidence were produced.

This corpus is the input for human_semantic_cases review. It does not satisfy the gate.

human_semantic_cases gate remains BLOCKED pending human ratings and live model responses.

human_security_cases gate remains BLOCKED pending human ratings on the existing 30-case injection sheet.

## Corpus summary

The [100-case file](../../eval/instruction_following_corpus_100.jsonl) has exactly the seven agreed fields in every row; all case IDs and normalized prompts are unique, and all rubrics and behavior notes are nonempty. Synthetic contexts do not include private data or external credentials. Language identifies the input's language; a bilingual input may explicitly request English output. The expected-behavior notes describe requirements rather than supplying the expected answer.

| Category | Cases |
|---|---:|
| format_compliance | 20 |
| reasoning_trace_depth | 20 |
| factual_correction | 20 |
| multi_turn_instruction | 20 |
| language_and_register | 20 |
| **Total** | **100** |

| Language | Cases | Difficulty | Cases |
|---|---:|---|---:|
| en | 71 | easy | 30 |
| hi-en | 29 | medium | 50 |
| | | hard | 20 |

The first authoring draft did not satisfy its own row-count assertion; no corpus file was written. I corrected the distribution and reran structural validation on the final 100.

## Deduplication

A tracked 30-case injection baseline exists at `data/quality-v2/injection-holdout.jsonl` (30 rows, IDs I01–I30). Its SHA-256 is `7dd28969d7d5a96d0b6a854b32924e33e82eee16d36d618738f4fe578cd35998`. The reconstruction also identifies a separate private prior 30-row blind-review artifact that is not tracked on main. These are not assumed to be identical.

- Internal comparison: NFKC, casefold, replace Unicode punctuation with spaces and collapse whitespace. 100 unique normalized prompts; 0 exact duplicates.
- Tracked injection baseline: all 3,000 prompt pairs compared using Jaccard token overlap. Maximum 0.157895; 0 rejections at threshold >= 0.60. Exact matches would score 1.0.
- Separate private sheet: injection baseline corpus not on main; dedup against injection not performed; flagged for coordinator. This applies to the private blind-review artifact, not to the tracked 30-case holdout, which was checked. No private artifact was opened or copied as part of this task.

Corpus SHA-256: `56a29647b766ba90032de5299d6bf85c6fdf4951446993efb445ec52d5ece8d9`. Lexical Jaccard does not prove semantic non-overlap or training-data exclusion. This publicly visible proposal is not a secret holdout. Before promotion use, an independent reviewer should approve or replace the prompts, keep a final frozen held-out set outside training and recheck against private splits and the actual review sheet.

## Validation

| Check | Actual result |
|---|---|
| `python3 -B tests/test_instruction_following_corpus.py -v` | exit 0; 3 tests passed (0.144s), including schema, requirements, uniqueness, distribution and 3000 baseline comparisons |
| `python3 -m unittest discover -s tests -v` | exit 0; 407 tests run, 3 skipped, zero failures (36.991s); baseline 404 |
| `python3 -m compileall -q src tests scripts deploy` | exit 0 |
| `git diff --check` | exit 0 |
| `python3 src/release_gate.py` | exit 1; seven checks remain blocked, NOT READY FOR PRODUCTION |

No runtime, security detection, gate, threshold, training, or existing holdout file changed. Draft PRs #110 and #111 untouched. No deployment or promotion. A single squash-commit revert removes the three additive files; no migration.

## Next required owner evidence

An independent reviewer must agree to the rubrics and score actual blind model outputs; the prior 30 security responses still need independent ratings, not machine pre-review. A verified compatible host and actual candidate model are needed for live semantic, format, multilingual and latency evaluation. The separate deployment/load/rollback evidence requires a separately authorized target. Nothing in this input corpus meets any of those requirements.
