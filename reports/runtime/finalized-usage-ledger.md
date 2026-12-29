# Finalized usage accounting

I reproduced a mismatch between client-visible completion usage and aggregate monitoring on main `ae3c9f6ebd1b8aaf7e242fc186e063d591d9000a`. I used the existing offline fake search and model fixtures, asked the same synthetic freshness question twice, and verified that the first miss and second hit already returned identical citations and retrieval timestamps. The content loss originally described in issue #74 did not reproduce.

| Observation | Before | After |
| --- | ---: | ---: |
| Completion usage emitted on miss | 10 | 10 |
| Completion usage emitted on hit | 10 | 10 |
| Ledger count for miss | 3 | 10 |
| Ledger count for hit | 10 | 10 |
| Aggregate completion count | 13 | 20 |

The miss recorded raw fake-model usage before the existing finalization and then exposed the finalized count to the caller. I moved the ledger write below the existing finalization without changing the returned usage object, cache policy, response formatting, or contract fields.

I verified two HTTP 200 requests to a fresh loopback `POST /v1/chat/stream` and an HTTP 200 response from `GET /v1/metrics`. Both streams completed with identical text and a preserved fixture timestamp; the first response had 0 cached tokens, the second 221 cached tokens. The ledger recorded 442 prompt tokens, 20 completion tokens and 122 retrieval tokens. The metrics endpoint reported 2 requests, 0 errors, and mean completion count 10.0. The loopback server was stopped after the check.

I retained both a direct miss/hit regression and an HTTP stream/metrics regression in `tests/test_model_one_runtime.py`. The first regression failed on the unchanged runtime and passed after the patch. Reproduce the focused checks without a real model:

```sh
WEB_SEARCH_PROVIDER= MODEL_ONE_BACKEND=fake python3 -B -m unittest discover -s tests -p test_model_one_runtime.py -v
```

The figures above are runtime fixture accounting, not provider-billed tokens or measured live inference. Live Ollama stream counters, release thresholds, training settings, adapter defaults and security behavior are unchanged. This is a monitoring consistency fix; it does not satisfy production load, independent review, rollback, or deployment gates. If it regresses, revert this scoped patch.
