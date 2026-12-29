# SSE client-disconnect investigation

Baseline `ae2c08fbf59772e9e14c21b258c977d97d04f44b`, fresh main checkout. No runtime or test source changes. Previous refinement full-suite first run failed `tests/test_sse_streaming.py::ProgressiveSseTests::test_client_disconnect_stops_stream_without_server_error`; focused retry and full suite then succeeded. I repeated the exact command, serially, ten times on the same clean baseline: `python3 -m unittest discover -s tests -p test_sse_streaming.py -v`.

| Run | Exit code | Wall seconds (rounded) | Result |
|---:|---:|---:|---|
| 1 | 0 | 4 | 3 tests completed successfully |
| 2 | 0 | 3 | 3 tests completed successfully |
| 3 | 0 | 4 | 3 tests completed successfully |
| 4 | 0 | 3 | 3 tests completed successfully |
| 5 | 0 | 4 | 3 tests completed successfully |
| 6 | 0 | 3 | 3 tests completed successfully |
| 7 | 0 | 3 | 3 tests completed successfully |
| 8 | 1 | 4 | completed flag unexpectedly set |
| 9 | 0 | 4 | 3 tests completed successfully |
| 10 | 0 | 4 | 3 tests completed successfully |

Reproduced on run 8, exit 1, 3 tests in 3.017s, one failure (outer wall clock 4s):

```text
FAIL: test_client_disconnect_stops_stream_without_server_error (test_sse_streaming.ProgressiveSseTests.test_client_disconnect_stops_stream_without_server_error)
File "tests/test_sse_streaming.py", line 179, in test_client_disconnect_stops_stream_without_server_error
    self.assertFalse(self.runtime.completed.is_set())
AssertionError: True is not false
Ran 3 tests in 3.017s
FAILED (failures=1)
```

The other two tests in run 8 succeeded. Nine of ten whole invocations passed. The subsequent full suite completed 389 tests in 37.772s, 3 skips, exit 0. I did not suppress or retry away the single reproduction.

## Root-cause hypothesis, not a proven server defect

- `tests/test_sse_streaming.py:171-179` closes the client socket and immediately releases the gated fake runtime; it expects the fake runtime never to reach its completion flag. `tests/test_sse_streaming.py:68-88` sets completed after producing the final event and closed in finally.
- `api/server.py:312-320,331-350` writes/flushed chunks synchronously and only observes a disconnected client when a write raises. A graceful TCP close may not yet be observable at that instant; writes may be buffered or succeed before kernel notification. This could allow the fixture to finish normally despite the client closing. The observed assertion does not prove a server error, a specific packet sequence or an actual production cancellation failure; no network trace was captured.
- Root cause appears to involve the timing boundary between test socket close/release (`tests/test_sse_streaming.py:176-179`) and server disconnect/write detection (`api/server.py:341-349`); requires runtime-owner scope exception for fix if confirmed in runtime. Do not increase timeouts, weaken assertions or patch runtime based on this hypothesis alone. Future scoped investigation should use deterministic socket synchronization or transport fault injection to distinguish a test timing race from cancellation semantics, preserving stream cleanup and health behavior.

No source, test, runtime, training or threshold change was made. The intermittent failure remains an open reliability finding, not a production pass. Raw logs are locally retained; these are exact derived counts and failure excerpts.
