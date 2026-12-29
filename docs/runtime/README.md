# Runtime

The streaming runtime serves loopback HTTP for health, adapter status, aggregate metrics, and `POST /v1/chat/stream`. Production and the local demo default to a local Ollama backend. Automated tests default to the offline fake model.

## Run locally

From the repository root:

```bash
python3 -m api
```

That starts `api/server.py` on `http://127.0.0.1:8091`. When `MODEL_ONE_BACKEND` is unset, the CLI uses `ollama`. Useful routes:

| Route | Purpose |
| --- | --- |
| `GET /healthz` | Liveness. Returns `{"status":"ok","mode":"ollama"}` or `{"status":"ok","mode":"fake"}`. |
| `GET /v1/models` | Public Model One identity plus the reserved `model-two` placeholder. |
| `GET /v1/adapters` | Read-only adapter id, checksum, and approval status. |
| `GET /v1/metrics` | Aggregate counts only. |
| `POST /v1/chat/stream` | Contracted SSE chat stream. |

`src/api.py` is a separate authenticated completions service. It is not this streaming runtime.

The chat stream accepts one decimal `Content-Length` from 1 to 32768 bytes and no `Transfer-Encoding`. It closes malformed connections before inference and enforces a ten-second absolute body-read deadline. A rejected request returns an SSE error when transport delivery is possible; a client sending unread malformed body bytes may see a reset. The streaming listener caps active connection workers at 16 (listen backlog 16), uses a five-second monotonic header-read deadline including idle keep-alive, and sets a ten-second socket write timeout. Chat and local vision share one nonblocking inference admission slot. A process-local token bucket permits up to 32 initial admissions, refilling at two per second; busy requests do not consume admission tokens. On overload, transport connections receive HTTP 503 when deliverable, chat receives a retryable SSE `model_busy` or `rate_limited` error, and vision receives HTTP 429 JSON. Health remains available when a connection slot is free. These controls protect this loopback development listener; they are not a production gateway, per-user quota, or guarantee of cancellation inside the provider.

## Backend selection

| Variable | Default | Meaning |
| --- | --- | --- |
| `MODEL_ONE_BACKEND` | `ollama` for `python3 -m api` and `api/server.py`; `fake` for library callers and tests | `ollama` or `fake`. Any other value is rejected. |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Local Ollama HTTP base URL. |
| `OLLAMA_MODEL` | `ollama_model` from `config/models.yaml` (`model-one`) | Exact local Ollama model tag. |
| `OLLAMA_TIMEOUT` | `60` | Seconds to wait for the local daemon. |

Public `/v1/models` and chat streams still identify the model as Model One. Base-model metadata stays hidden unless `EXPOSE_BASE_MODEL_METADATA=1`.

### Local demo with Ollama

Install a local model whose tag matches `OLLAMA_MODEL`, then start the daemon and the API:

```bash
export MODEL_ONE_BACKEND=ollama
export OLLAMA_HOST=http://127.0.0.1:11434
export OLLAMA_MODEL=model-one
python3 -m api
curl -s http://127.0.0.1:8091/healthz
```

A chat request looks like:

```bash
curl -sN http://127.0.0.1:8091/v1/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain a cache hit in one sentence."}],"max_output_tokens":16}'
```

For an opt-in short answer, request `max_output_tokens: 99` and ask for one direct sentence. This bounds provider generation, not total response length: deterministic harness answers and required citation suffixes can be additional text. A `message.completed` event with `finish_reason: length` is a partial answer, not a verified complete result. The runtime requests `think: false`; unexpected nonempty or malformed reasoning fields and textual reasoning markers fail closed rather than being emitted. This does not guarantee correctness, detect every possible unmarked reasoning trace, or promise zero latency. The default token budget stays unchanged.

The runtime posts to `{OLLAMA_HOST}/api/chat` with `"stream": true` and emits each NDJSON content piece as a `message.delta` frame. `POST /v1/chat/stream` flushes each SSE frame as it is produced. A client disconnect ends that response without taking down the loopback server. It keeps the Model One system prompt, inspects every user turn in the request history, wraps user text, injects retrieved pages as `<untrusted_evidence>`, and runs search/fetch before generation when the planner asks for search or the client sets `retrieval: true`.

If the daemon is down, the request times out, the host returns an HTTP error, or the local model tag is missing, the stream ends with `error` and `code: "model_unavailable"`. Connection and timeout failures set `retryable: true`. A missing model sets `retryable: false`. The live path never switches to fake mode.

### Fake-model mode

```bash
MODEL_ONE_BACKEND=fake python3 -m api
curl -s http://127.0.0.1:8091/healthz
```

Fake-model mode is deterministic and offline. `api/server.py` loads the checksum-verified fixture adapter `runtime-default`. Automated tests leave `MODEL_ONE_BACKEND` unset at the library boundary, so `make_server()` stays on `fake`. Fake-mode and cached-replay `message.delta` frames are contiguous slices of the stored completion, so a client can rebuild the answer with `"".join(deltas)`. Live Ollama streams keep every backend character, including trailing whitespace, and append only a missing citation suffix. When search was required and unavailable, the client receives the fail-closed rewrite once. That rewrite is not stored in the response cache. Response-cache keys keep the exact prompt whitespace, including newlines and code indentation.

## Benchmark

```bash
python3 scripts/runtime_benchmark.py
python3 scripts/model_one_benchmark.py
```

`scripts/model_one_benchmark.py` probes the local Ollama host. When the daemon or model is missing, it records `live_metrics_status: "blocked"` with the reason, runs the fake-mode measurements, and writes `reports/runtime/model-one-benchmark.json`. Token counts use the runtime whitespace splitter unless the live backend reports eval counts.

## Adapter promotion

`AdapterRegistry.hot_swap_from_manifest` reads a promotion manifest and refuses the swap when the file is missing or malformed, a checksum does not match, or `approval_status` is not `"approved"`. A refusal keeps the previous adapter and logs `adapter_promotion_refused` with a structured reason. The runtime default adapter is never changed by a swap.

The eval release gate currently writes a decision object with `decision`, `promotion_mode: "manual"`, and an optional `adapter_manifest` path. It does not write `approval_status: "approved"`. The runtime therefore still requires an explicit approved status before it will hot-swap.

## Environment variables

| Setting | Default |
| --- | --- |
| Bind host | `127.0.0.1` |
| Bind port | `8091` |
| `MODEL_ONE_BACKEND` | `ollama` for the local demo CLI; `fake` for tests |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` |
| `OLLAMA_MODEL` | `model-one` |
| Default adapter | `runtime-default` |
| Context window | `8192` in Model One mode |
| Max output tokens | `1024` in Model One mode |
| Safety margin | `16` |

Do not put API keys, bearer tokens, or other secrets in chat requests. Search still reads `WEB_SEARCH_PROVIDER` and `WEB_SEARCH_API_KEY` when fake mode is off. The runtime never returns those values in SSE frames.
