# Authenticated search admission

## Change and motivation

On baseline `45513d3abe3d117316d4e6557d59eaceee990258`, I found that `src/api.py` used its one-slot `search_slot` for authenticated `/v1/search` but not for opt-in retrieval through `/v1/chat/completions`. A chat retrieval could therefore enter while direct retrieval was active, or vice versa. I reused the existing nonblocking semaphore for chat retrieval, returned its existing `503 search_busy` error on contention, and released the slot after retrieval and evidence validation even on failure. No new rate limit, provider or model selection, threshold, or default is introduced. Generation admission remains separate.

## Metrics and verification

The tests use the actual authenticated HTTP server bound to `127.0.0.1` on an ephemeral port, with a synthetic key, a blocking injected search function and a fake generator. No real provider calls, model execution, external traffic or live service modifications occur. A controlled first request holds the search function while a request to the other route arrives.

| Check | Baseline | Candidate |
| --- | --- | --- |
| Direct search active, attempted chat retrieval | 200 (unexpected) | 3/3 `503 search_busy` |
| Chat retrieval active, attempted direct search | 200 (unexpected) | 3/3 `503 search_busy` |
| Unauthorized competing requests | Not separately measured | 2/2 `401`, no provider entry |
| Health and ordinary chat while retrieval active | Not separately measured | 2/2 each successful |
| Opposite route after release | Not separately measured | 2/2 successful |
| Provider exception, non-mapping result, malformed source | Not separately measured | 3/3 `503 search_unavailable`, no generation; 3/3 follow-up searches succeed |

I observed both old-baseline tests fail with HTTP 200 before the patch. The candidate confirms one search call per active phase and no entering provider or generation for rejected competing retrieval. Reproduce focused tests with `python3 -B -m unittest discover -s tests -p test_api.py -v` (22/22 pass on candidate). Additional checks: full Python suite 833 tests, 830 pass and 3 skipped; eval 124/124 pass; compileall, shell syntax, diff check, and protected-path comparison all passed. `python3 -B src/release_gate.py` remains exit 1 with seven blocked gates.

## Residual risk and uncertainty

This is the non-streaming authenticated development endpoint, distinct from the mobile streaming runtime under `api/server.py`. It proves local cross-route admission and release using synthetic dependencies, not provider latency, model quality, deployment-scale load, real rollback, production monitoring or independent human security review. The existing streaming admission drill is separate evidence. No production gate evidence was written.

## Rollback path

Revert the scoped changes to `src/api.py`, `tests/test_api.py`, and the API documentation and report. This would restore the demonstrated admission bypass; it is not a recommended production configuration. No migration is necessary.

## Decision and acceptance criteria

Accept after independent review and exact-head hosted checks. Retain the existing production gates and obtain reviewed load, rollback, monitoring, security and CI evidence before promotion.
