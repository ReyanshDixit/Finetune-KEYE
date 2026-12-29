# Deterministic SSE disconnect regression coverage

## Baseline and reproduction

Baseline: `acf992ba5d68027d67ac5d9100a8909a279ebf67`, clean and fast-forward current before editing. Environment: Intel macOS (Darwin x86_64), Python 3.14.7; local loopback, no live model or GPU needed.

The earlier [investigation](sse-disconnect-investigation.md) recorded nine successful full SSE test-module runs and one failing run (8/10 attempt number, exit 1). The recorded traceback is:

```text
FAIL: test_client_disconnect_stops_stream_without_server_error
tests/test_sse_streaming.py:179
    self.assertFalse(self.runtime.completed.is_set())
AssertionError: True is not false
Ran 3 tests in 3.017s
FAILED (failures=1)
```

Fresh serial baseline: **50/50 passed** (runs 1–50, every exit code 0; no retries). The historical failure did not recur in this sample. This is not evidence that the original race never happens.

Each repetition executed this exact focused command:

```sh
PYTHONPATH=tests python3 -B -m unittest test_sse_streaming.ProgressiveSseTests.test_client_disconnect_stops_stream_without_server_error -v
```

## Diagnosis

Classification: **test_race**, supported by the controlled transport experiment, not a new observed production defect. The baseline test closed the client socket and immediately released its gated generator. The writer in `api/server.py:312–320,331–350` only detects a peer disconnect when the transport reports an error. Socket closure alone is not a synchronization barrier for the server's next write.

I ran a controlled diagnostic using the actual handler and gated generator with a local socket pair: the mock writer closes the peer and releases the runtime on the first frame. In one case it continues to accept writes (simulating an unobserved close); in the other it raises BrokenPipeError on the next write. This is a deliberate transport simulation, not a second real kernel-race reproduction.

```text
peer closed; injected transport fault=False, completed=True, closed=True, writes=5
peer closed; injected transport fault=True, completed=False, closed=True, writes=2
```

Both assertions in the diagnostic passed (exit 0). The first control demonstrates why the old assertion could fail if writes keep succeeding. The second shows that the current server cancels once it observes a write error. This evidence does not establish a server-side cancellation defect, so I did not edit the runtime.

## Fix and verification

- Keep the actual loopback connection and first-frame assertion. Set a test-owned disconnect event before releasing the gated runtime; inject BrokenPipeError at the next chunk write and verify the fault is observed.
- Keep the original `self.assertFalse(self.runtime.completed.is_set())` assertion unchanged; check generator closure, health HTTP 200 and server-thread liveness. Ensure the client socket closes even on test failure.
- Add an independent no-network transport test using the actual handler and a mock writer. Cover BrokenPipeError, ConnectionResetError and ConnectionAbortedError during the second write; verify generator closure, no completion or terminal chunk, exactly two write attempts, two flushes, and connection cleanup.
- No existing timeout value changed; the new fault-observation assertion uses the existing two-second test budget. No retries, skips, expected failures or suppression were introduced.

| Check | Result |
|---|---|
| Fresh baseline focused test | 50/50 exit 0 |
| Post-fix focused test, serial | **100/100 exit 0**, runs 1–100, zero failures, no retries |
| SSE module (including new transport test) | 4 tests, exit 0 |
| `python3 -m unittest discover -s tests -v` | 390 tests run, 3 skipped, 0 failures; exit 0 (36.867s) |
| `python3 -m compileall -q src tests scripts deploy` | exit 0 |
| `git diff --check` | exit 0 |
| Literal original completion assertion | present |
| `python3 src/release_gate.py` | exit 1; 7 blocked criteria, unchanged; **NOT READY FOR PRODUCTION** |

The serial ledger records each run index and exit code separated by a tab, newline terminated. Baseline ledger SHA-256: `28e7bad3ab835364f5e7b815cb27693248c1e4dec5c9d3a179f8bf7db90fe5d5`. Candidate ledger SHA-256: `9f27d527d221bf3d3f70f0cfb0372d1abe2a1413fadcc3cb7464bcb4851b58c3`. All exit codes were zero.

## Scope, residual risk and rollback

Only `tests/test_sse_streaming.py` and this report are in scope. `api/server.py` unchanged; no threshold, schema, timeout or event-semantics change. The test now proves cancellation when a transport error is observed; it does not guarantee instant TCP-close detection across operating systems or cancellation of an arbitrary upstream computation that is not yielding. Existing first-frame and normal-completion coverage remains unchanged. Draft PRs #110 and #111 are untouched; no training, adapter promotion or deployment. Revert the single squash merge commit to restore the prior tests; no data migration.
