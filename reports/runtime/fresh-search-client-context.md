# Fresh search with supplied context

## Reproduction and scope

I reproduced a retrieval-routing bypass at baseline `fb8e0fdc207f660b1275a28c479a9a15d8e4a21a`. The public streaming request accepts a list or object of client text snippets; `api/server.py` normalizes them into client context. At that baseline, `Runtime._collect_snippets` returned before running `tools.planner.plan_query` whenever supplied snippets were present. The SSE path could announce web search even though no search or citation validation actually occurred.

The request was synthetic, with no network call: `What is the latest price of copper?` and `retrieval=[{"text": "Synthetic client context, not fetched evidence."}]`. I used the existing `Conversation` test fixture with a fake local model and patched `orchestrator.runtime.search_and_fetch` to return `{"status":"search_unavailable","results":[]}`.

| Observation | Baseline | Corrected |
| --- | --- | --- |
| Search-function calls | 0 | 1 |
| Mock model calls | 1 | 0 |
| Answer | `An answer.` | `I don't know. Web search is unavailable, so I cannot confirm a current answer from retrieved sources.` |

I now plan Model One retrieval before deciding whether supplied context is enough. Stable queries still use supplied snippets without forcing search. If the existing planner requires search, the verified results follow the existing citation and context-budget checks, while supplied context receives separate IDs and loses any claimed source metadata or ranking, preventing it from impersonating retrieved evidence. The original query privacy checks, provider selection, URL policy, retrieval-time validation, citation verification, and no-provider refusal remain unchanged. Explicit `retrieval: false` still disables web requests. Live retrieval remains opt-in with `ASSISTANT_WEB_SEARCH=1`; neither snippets nor history are added to the provider query.

## Verification

| Command | Observed |
| --- | --- |
| `python3 -B -m unittest discover -s tests -p test_keye_conversation.py -v` | 18 tests, exit 0 |
| `python3 -B -m unittest discover -s tests -v` | 565 tests, 562 passed, 3 skipped, exit 0 |
| `python3 -B -m unittest discover -s eval -v` | 104 tests, exit 0 |
| `python3 -m compileall -q src tests deploy scripts services/orchestrator` | exit 0 |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | exit 0 |
| `git diff --check` | exit 0 |

The new tests cover list and object requests when search is unavailable, successful search with a synthetic verified result and separate client context, direct internal source-ID spoofing, and a stable question with supplied context remaining local. The successful-source test asserts that only the planned query is passed to the search function. The tests execute the actual planning and stream paths with stubbed model/search transport.

## Remaining limitations

The existing planner uses explicit requests, freshness and factual patterns; it does not reliably detect every gap in a language model's internal knowledge. Confidence or fluent output cannot establish truth. A follow-up should add separately evaluated uncertainty-triggered retrieval decisions with a frozen set of supported, unknown, current, and private queries, measure both unnecessary outbound searches and missed required lookups, and preserve opt-in public-query privacy. I did not add that routing heuristic in this change.

URL membership is not claim entailment, and a prior retrieval timestamp is not proof of live source freshness. No live provider access, model reasoning gain, independent review, production performance or release decision is proved by these tests. Additional required retrieval may increase latency and token usage, though existing request and context budgets remain unchanged. No dependency, model default, release/eval threshold, or detection logic changed. Revert this scoped commit if the corrected routing regresses.
