# Streaming chat request framing and bounded body reads

## Change and motivation

I audited clean main `865803bd8d0d657739a633fe5715ac2ebb9f6766`. The actual streaming route used `self.headers.get("Content-Length")` and `self.rfile.read(length)` without rejecting duplicate length headers, rejecting `Transfer-Encoding`, or bounding the body-read interval (`api/server.py:457–470` at baseline). The separate authenticated legacy API is not this route.

I reproduced the framing defect over a temporary loopback listener with a recording synthetic runtime and a 56-byte JSON body. Both requests were accepted and dispatched to the generator; neither required the pinned Ollama model or a network provider.

| Request | Baseline response | Baseline generation calls |
|---|---|---:|
| Two identical `Content-Length` fields | HTTP 200, synthetic generation event | 1 |
| `Content-Length` plus `Transfer-Encoding: chunked` | HTTP 200, synthetic generation event | 2 cumulative |

I now require exactly one decimal `Content-Length` and no `Transfer-Encoding`, reject empty or over-32-KiB bodies, and close connections with invalid framing before any model call. I enforce one ten-second monotonic body deadline with bounded reads; receiving another byte does not extend it. On deadline expiry or incomplete input I close the connection and return an SSE error (`timeout` or `invalid_request`) where the transport allows it. I restore the original socket timeout after completing the body read. The valid chat stream contract, vision body path, model, gate thresholds, and prompt detection are unchanged.

## Metrics and verification

- The new focused loopback tests cover nine malformed framing variants, the original two full-body reproductions, a short body, idle and slow-trickle deadlines, healthy service recovery and successful subsequent valid chat. Model invocation is recorded by the test double, not inferred from the HTTP status.
- The existing four SSE regression tests and twelve local vision tests passed unchanged. All use synthetic inputs; no model training or provider calls occurred.
- Final focused run `python3 -B -m unittest discover -s tests -p test_stream_request_framing.py -v`: exit 0, five tests. Existing `test_sse_streaming.py` and `test_local_vision.py` targeted invocations: exit 0, four and twelve tests respectively.
- Final `python3 -B -m unittest discover -s tests -v`: exit 0, 559 tests run (556 passed, 3 skipped), 58.032 s. `python3 -m compileall -q src tests deploy scripts api`, `bash -n run.sh && bash -n scripts/smoke-api.sh`, and `git diff --check`: exit 0.
- Initial focused tests passed after fixing the test client to avoid sending deliberately unread bytes in header-only rejection checks. Full-body cases separately tolerate a TCP connection reset while asserting no invocation. Initial full discovery exposed an import collision with `src/api.py`; I use the repository's explicit streaming-module import pattern in the rerun.

## Release evidence audit

`python3 -B src/release_gate.py` exited 1 at the baseline and candidate. The current two passing checks are `authenticated_api_smoke` (recorded 200/401/200) and `audited_dependencies`. The following seven remain blocked:

| Gate | Current evidence and limitation |
|---|---|
| `general_heuristic_floor` | `reports/golden-evaluation.json`: 12/20 tuned heuristic passes, not the required 100 representative cases. |
| `cpu_latency_100_samples` | Legacy `reports/benchmark.json`: only five tuned runs; latest pinned local preflight in `reports/runtime/keye-live-cpu-preflight.md`: five successes, p95 23191.38 ms, stopped before 100. |
| `human_semantic_cases` | Independent reviewed promotion evidence file absent; synthetic tests are not human ratings. |
| `human_security_cases` | Same independent-review blocker; machine-assisted labels are not human evidence. |
| `format_cases` | `reports/reliability/code-fence-validation-fix.md` records 100/100 offline deterministic fixtures, not live-model reviewed format. |
| `multilingual_functional_evidence` | Independent per-language execution evidence absent; no 20 verified held-out tasks per required language promotion claim. |
| `deployment_load_and_rollback_evidence` | This scoped local transport regression is not a deployment/load/rollback test and cannot certify operations. |

## Residual risk and uncertainty

This is a bounded-body and framing fix only, not a complete connection admission or HTTP parser hardening project. The ten-second deadline starts after the HTTP headers have been parsed. A client that never sends complete headers remains a separate local development limitation: header-read timeout, concurrency admission and rate limiting are not verified, and the server remains thread-per-connection without a configured active-thread cap. An unread malformed request body may cause TCP reset rather than reliably delivering an error event; it is still rejected without inference. No public deployment is authorized. Real model quality, live CPU sample count, independent review, promotion and operational evidence remain unchanged and unverified where stated.

## Rollback path

Revert the single squash commit to restore the previous streaming body parser; no migrations or model state changes. Keep all traffic loopback-only. Do not change the promotion thresholds, deployment state or default adapter.

## Decision and acceptance criteria

The scoped framing/deadline regression is ready for review only after all applicable CI passes. The production decision remains **NO-GO**. No release evidence file is created or modified.
