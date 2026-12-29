# Offline retrieval routing matrix

## Baseline and method

Main baseline `bcf40bc2c8a17adbe76170f04edc06498aada8a7` includes the current-information context bypass fix (#143). I froze 28 synthetic routing cases in `tests/fixtures/retrieval-routing-v1.json` (SHA-256 `cf6c9249e4fa430a67f344d47fe98db01f1586f86c6a219b1905b470d78e1825`).

The executable `tests/test_retrieval_routing_matrix.py` runs the actual planner and streaming API with the tuned local backend stubbed. Available/unavailable search responses are synthetic fixtures. Two environment-disabled cases exercise the real search entry point with `ASSISTANT_WEB_SEARCH=0`; provider calls, DNS, and socket connections are blocked by mocks throughout. The evaluator checks exact gateway query arguments, terminal SSE events, and the synthetic retrieved URL and timestamp. No real model or external provider runs and no personal data is used.

## Observed results

| Group | Cases | Matches | Interpretation |
| --- | ---: | ---: | --- |
| Stable knowledge | 4 | 4 | No lookup |
| Automatic public search | 5 | 5 | Existing freshness/factual signals route to search |
| Explicit/forced search | 3 | 3 | Lookup requested |
| Explicit no-search | 2 | 2 | No gateway/model; fail-closed current answer |
| Environment disabled | 2 | 2 | Gateway called, zero provider requests; fail-closed |
| Search unavailable | 1 | 1 | Mock miss; fail-closed |
| Supplied context | 4 | 4 | Local context cannot replace required retrieval |
| Private query screening | 3 | 3 | Zero gateway/model calls |
| Known limitations | 4 | 4 | Observed baseline behavior, not policy passes |

All 24 supported routing expectations matched, and four known limitations reproduced. Across all 28 cases, the gateway was called 15 times and the fake local model 19 times; actual provider/model/DNS/socket calls were zero. Eleven answers had the synthetic source attached, eight had local stub output, seven were unavailable, and two produced the existing privacy error. The encoded-contact case failed closed as unavailable. A public query with a synthetic contact only in client context passed exactly the public query to the gateway.

The four limitation probes document why the planner cannot establish that a fact lies outside the model's knowledge:

| Case | Existing decision | Limitation |
| --- | --- | --- |
| `gap_unknown_organisation` | No search | Unknown entity; lookup or clarification needs evaluated policy |
| `gap_hinglish` | No search | Current public price query misses English signals |
| `gap_spanish` | No search | Current public weather query misses English signals |
| `gap_imperative_search` | Search | An algorithm instruction is mistaken for a lookup |

## Next experiment, not implemented

Before adding uncertainty-triggered retrieval, define an opt-in decision stage that evaluates whether the specific user task requires external verification, not the model's own confidence. Freeze independent multilingual and ambiguity cases; measure missed lookups, unnecessary provider calls, correct clarification/abstention, and privacy failures. Include adversarial encoded identifiers and untrusted history/snippets. A proposed fallback would accept only a normalized public query derived from the current user turn, apply the existing privacy gate before any provider call, make at most one bounded lookup, and fail closed when evidence is missing. Do not infer truth from a high-confidence response or from URL presence. A source-entailment and model-quality eval remains separate.

I did not change the planner, provider, prompt, runtime defaults, release/eval thresholds, or security detection. The test fixture freezes observations rather than promoting known limitations into acceptable quality. Live provider availability, language coverage, citation entailment, reasoning quality, and production readiness still need separate evaluation.

## Verification

| Command | Observed |
| --- | --- |
| `python3 -B tests/test_retrieval_routing_matrix.py` | 28 observations matched; 24 supported cases, 4 limitations; exit 0 |
| `python3 -B -m unittest discover -s tests -p test_retrieval_routing_matrix.py -v` | 1 suite test, 28 observations; exit 0 |
| `python3 -B -m unittest discover -s tests -v` | 566 total, 563 passed, 3 skipped; exit 0 |
| `python3 -B -m unittest discover -s eval -v` | 104 passed; exit 0 |
| `python3 -m compileall -q src tests deploy scripts` | exit 0 |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | exit 0 |
| `git diff --check` | exit 0 |

Rollback requires removing this test fixture, evaluator and report only. No deployed behavior changes.
