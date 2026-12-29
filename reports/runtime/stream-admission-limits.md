# Local streaming admission limits

## Change and motivation

I reproduced two independent concurrency defects on clean main `fb8e0fdc207f660b1275a28c479a9a15d8e4a21a`, using actual localhost sockets but a controlled synthetic generator. Two simultaneous POSTs both entered generation before either finished. Nineteen sockets sending an incomplete request line created nineteen live `process_request_thread` workers. This was the actual streaming route, not the already bounded legacy authenticated service in `src/api.py`.

| Condition | Baseline | New enforcement |
| --- | --- | --- |
| Active accepted connection workers | 19 observed, no configured cap | 16, semaphore admission before worker creation |
| Incomplete request headers | No application header deadline | Five seconds absolute monotonic deadline, starts again per keep-alive request |
| Socket write timeout | No configured timeout | Ten seconds per blocking socket write |
| Concurrent chat and/or vision | Independent chat streams and vision admission | One shared nonblocking inference slot, released on completion, exception or disconnect |
| Admission rate | No rate cap | One fixed-size token bucket, burst 32, refill 2/s, busy attempts do not spend tokens |

The existing ten-second absolute body deadlines, stream event schema, prompt/security policy, default model, and release thresholds remain unchanged. The default loopback binding and existing authentication boundaries do not change. Saturated transport connections receive HTTP 503 with `Retry-After: 1` where delivery succeeds. Once a chat request body is read and parsed, model admission failure is a retryable SSE error under the existing HTTP 200 stream contract; vision preserves HTTP 429 JSON, and its local-origin and header validation still precede model admission. GET health requires a free connection slot but not the inference slot or token bucket.

## Metrics and verification

The six focused synthetic tests exercise the connection cap at a reduced deterministic two-worker limit, header trickling and keep-alive expiry, shared chat/vision admission in both directions, deterministic rate-limit/refill without provider calls, and provider error, timeout, and disconnect recovery. A separate default-limit localhost reproduction observed exactly 16 active handler threads with 16 partial headers and HTTP 503 for all three excess connections before any extra worker was created. No actual model, GPU or external provider is involved.

- Focused `python3 -B -m unittest discover -s tests -p 'test_stream_admission.py' -v`: 6/6 passed, exit 0.
- Existing framing (5), SSE (4), and vision (14) tests passed. Final complete unit discovery `python3 -B -m unittest discover -s tests -v`: 567 run, 564 passed and 3 skipped, exit 0.
- Evaluation suite `python3 -B -m unittest discover -s eval -q`: 104/104 passed, exit 0.
- Python source compile, `bash -n run.sh`, `bash -n scripts/smoke-api.sh`, `git diff --check`, and protected-path diff (release gate, thresholds, prompt guard, model catalog, contracts): exit 0.
- `python3 -B src/release_gate.py`: exit 1, same seven blocked gates; authenticated API smoke and audited dependencies remain the only passes.

## Residual risk and uncertainty

This fixes local HTTP handler admission, not a deployment/load/rollback certification. The listen backlog remains a kernel hint. A connection rejected with unread bytes may reset rather than deliver the 503. The rate limit is aggregate per server, not per authenticated tenant; health can still be unavailable if every socket slot is exhausted. The ten-second write timeout is per blocking operation, not an absolute whole-generation deadline. An already running provider call or an uncancellable background worker may outlive a client disconnect or higher-level timeout. Direct Python callers and independent server processes are outside this local HTTP admission cap. Public exposure, independent review, measured real-model latency and deployment remain unverified. No release evidence is created or promoted.

## Rollback path

Revert only the squash commit to restore the previous local streaming admission behavior. No migrations, model/data changes or new dependencies. Keep the service local and retain the preceding chat request-framing fixes.

## Decision and acceptance criteria

Accept this scoped improvement only after exact-head independent review and hosted CI. Production stays **NO-GO**; this local synthetic transport evidence does not satisfy the release gate.
