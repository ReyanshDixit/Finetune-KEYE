# Length-aware Markdown fence validation

## Baseline and reproduction

I pulled main at `60d293415e3e9e42e94278d421f5b26d1606a94f`, clean and up to date. Local environment: Intel macOS (Darwin x86_64), Python 3.14.7; standard library and loopback HTTP only.

The [previous report](format-cases-offline-harness.md) identified code_fence-15: a valid four-backtick fenced block containing a shorter three-backtick line was rejected. At baseline, `src/api.py:43–45` counted all backtick-prefixed lines and rejected an odd count; it did not consider the actual opening delimiter length. The unchanged formatter accepted and preserved the same input. The baseline unit diagnostic recorded these results (exit 0):

| Input | Upstream validate_generation | Downstream format_content |
|---|---|---|
| Four-backtick opener, inner three-backtick line, four-backtick closer | Reject: Incomplete code fence | Accept |
| Four-backtick opener, equal closer | Accept | Accept |
| Four-backtick opener, five-backtick closer | Accept | Accept |
| Four-backtick opener, shorter three-backtick closer only | Accept | Reject: Incomplete code fence |
| Tilde opener, backtick closer | Reject: Incomplete code fence | Reject |
| Unclosed triple backtick | Reject: Incomplete code fence | Reject |
| Inline code in prose | Accept | Accept |
| Indented complete fence in list | Accept | Accept |
| Unclosed tilde | Accept | Reject: Incomplete code fence |

The shorter closing run was not rejected by the upstream check alone; the downstream formatter correctly rejected it after PR #114. I retained that distinction rather than claiming the old validator was stricter than it was.

## Correction

Only the legacy parity rule in `src/api.py:43–45` and the immediate helper were changed (candidate lines 30–42 and 57–58). The new line-oriented state machine tracks the opening character and run length. A closer must match the character, be at least that length and contain only trailing whitespace. Shorter or mismatched markers remain content; an unmatched opener raises the same ValueError. Accepted content is returned without rewriting bytes. String metadata, privacy checks, injection detection, format negotiation, headers, schemas, retry and timeout paths remain untouched. The existing `src/output_format.py` was not changed. This is a bounded fence rule, not a claim of full CommonMark parsing.

## Regression evidence

The 100 fixtures are unchanged. I added 12 unit regression methods to `tests/test_format_cases_corpus.py:234–289` with individual assertion descriptions.

| Regression | Outcome |
|---|---|
| Four-backtick block with inner shorter line | Pass; original content returned |
| Equal-length close | Pass |
| Longer close | Pass |
| Shorter close only | Pass; rejected |
| Mismatched delimiter | Pass; rejected |
| Unclosed triple backtick | Pass; rejected |
| Inline code spans | Pass; preserved |
| Indented list fence | Pass; preserved |
| Unclosed tilde | Pass; rejected |
| Differing marker as inner content | Pass; preserved |
| Closing candidate with non-whitespace suffix | Pass; rejected |
| Closing fence with trailing whitespace | Pass; preserved |

| Criterion | Before | After |
|---|---:|---:|
| Markdown to text | 25/25 | 25/25 |
| Markdown to safe HTML | 25/25 | 25/25 |
| Sanitization | 20/20 | 20/20 |
| JSON envelopes | 15/15 | 15/15 |
| Code fence correctness | 14/15 | 15/15 |
| **Overall** | **99/100** | **100/100** |
| Valid envelopes | 15/15 | 15/15 |
| Complete or rejected fences | 15/15 | 15/15 |

No category regressed; no security findings in this limited corpus. Incomplete fences still rejected: new direct assertions at lines 255–265 and 275–285, existing API fixture code_fence-11 and code_fence-12 still pass. The valid longer fence now returns HTTP 200 with original content.

## Verification

| Command | Actual result |
|---|---|
| `python3 -B tests/test_format_cases_corpus.py` baseline | exit 0, 99/100 under fixed offline criterion |
| `python3 -B tests/test_format_cases_corpus.py` candidate | exit 0, 100/100; 14 unittest methods (including 12 new), 0.550s |
| `python3 -m unittest discover -s tests -v` | exit 0, 404 tests, 3 skipped, 37.320s; previous 392/3 |
| `python3 -m compileall -q src tests scripts deploy` | exit 0 |
| `git diff --check` | exit 0 |
| `python3 src/release_gate.py` | exit 1, seven blocks; NOT READY FOR PRODUCTION |

**deterministic pipeline only; live-model format adherence BLOCKED pending live model**. The overall format_cases release status is unchanged and remains BLOCKED. No thresholds, evidence files, training, adapters or promotion changed.

## Scope and rollback

Only `src/api.py`, the existing offline corpus test file and this report are changed. The new rule recognizes delimiters linearly across bounded content and rejects malformed closers earlier; no HTTP status changes for the previously valid ordinary cases or existing incomplete-fence cases. No sanitizer changes, no dependencies. Residual risk: the test corpus is finite and this is not full CommonMark conformance or live model adherence. Draft PRs #110 and #111 unchanged. Rollback is a single squash-commit revert with no migration or deployment involvement.
