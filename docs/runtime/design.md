# Runtime design

This note records the request path, token-budget policy, cache keys, failure handling, and fallback policy for the assistant runtime. SSE event names and payload fields follow `contracts/chat-stream.schema.json`. Usage objects follow `contracts/usage.schema.json`.

## Request flow

1. `GET /healthz` returns HTTP 200 with `{"status":"ok","mode":"fake"}` for tests and CI, or `{"status":"ok","mode":"ollama"}` when the local demo CLI is using the live backend.
2. `GET /v1/models` returns Model One as the only selectable identity and a reserved `model-two` placeholder. The legacy alias `primary` resolves to `model-one`.
3. `GET /v1/adapters` is read-only. It returns the currently loaded adapter id, checksum, and approval status. Loading or swapping an adapter never changes the runtime default unless an operator does that separately.
4. `POST /v1/chat/stream` accepts a JSON body with required `messages` and optional `model`, `adapter`, `max_output_tokens`, and `retrieval`. The last message must be a user turn. Unknown or non-selectable model ids emit `error` with `unknown_model` or `model_not_selectable`.
4. The orchestrator normalizes the request, invalidates caches when the system prompt or adapter identity changes, and looks up the prefix, response, and embedding caches.
5. Context is assembled under the hard budget below. Retrieved snippets, when used, are treated as untrusted data and compressed extractively.
6. The selected model and checksum-verified adapter generate a completion, subject to timeouts, a small retry limit, and the circuit breaker.
7. The handler writes `Content-Type: text/event-stream` frames as `event: <name>\ndata: <json>\n\n`. Headers and each frame are flushed as soon as the generator yields. The response uses `Cache-Control: no-cache`, `X-Accel-Buffering: no`, and chunked transfer encoding so a client can read `message.start` before later deltas exist. If the client disconnects, the handler stops writing, closes the generator, and leaves the server running.

### Contracted SSE events

| Event | Required fields |
| --- | --- |
| `message.start` | `request_id`, `message_id`, `role`, `model` |
| `tool.status` | `name`, `state` (emitted when retrieval runs) |
| `message.delta` | `message_id`, `delta` |
| `message.usage` | `message_id`, `usage` matching `contracts/usage.schema.json` |
| `message.completed` | `message_id`, `finish_reason` |
| `error` | `code`, `message`, `retryable` |

`message.usage.usage` contains exactly `prompt_tokens`, `completion_tokens`, `cached_tokens`, `retrieval_tokens`, and `compression_ratio`. Extra payload fields are rejected by the contracts.

A successful stream emits `message.start`, optional `tool.status`, one or more `message.delta`, `message.usage`, then `message.completed`. Validation, budget overflow, timeout, and provider or circuit-breaker failures emit `error`.

Each `message.delta` carries a contiguous slice of the completion. Concatenating every `delta` in order must reproduce the original text exactly, including spaces, tabs, newlines, indentation, and multilingual characters. Fake-mode and cached-replay streams use the same lossless chunker. Live Ollama streams emit the backend token pieces unchanged, then append only a citation suffix when sources were retrieved. Trailing spaces or newlines already sent to the client stay in the completion. If search was required and unavailable, the stream holds the model tokens and emits the fail-closed rewrite instead of appending a second full answer. That fail-closed completion is not stored in the response cache, so the next request searches again once a provider is available. Other finalized completions are stored, and a cache hit replays `"".join(deltas)` byte-for-byte.

## Hard context budget

```
hard_budget = model_context_window - max_output_tokens - safety_margin
```

Assembled prompt tokens must stay `<= hard_budget`. Layers are filled in this order:

1. **Cached system prompt** — pinned; never dropped. Prefix-cache key is the system-prompt hash.
2. **Rolling summary** — compact digest of older turns that no longer fit in the last-N window. Summarization uses the small model.
3. **Last N turns** — most recent complete messages, kept verbatim at sentence boundaries.
4. **Top-k retrieved snippets** — extractive compression only; total retrieval tokens are capped. `retrieval_tokens` counts tokens after compression. `compression_ratio = compressed_retrieval_tokens / raw_retrieval_tokens` (`1.0` when uncompressed or when retrieval is unused).

If the assembled prompt is still over budget, the builder compresses or drops the oldest non-pinned content and records the decision in a metric (`dropped_turns`, `compressed_turns`, `dropped_snippets`, token counts). User and assistant messages are never silently truncated mid-sentence. If pinned system prompt plus the current user turn cannot fit, the request fails closed with `error` and code `budget_overflow`.

## Cache keys

| Cache | Key material | Notes |
| --- | --- | --- |
| Prefix / KV | Hash of the canonical system prompt after whitespace collapse | Invalidated by `invalidate_on_prompt_change` when the system prompt bytes change. Leading and trailing space still share a prefix entry. |
| Response | Exact request prompt and message text + model id + adapter id + exact assembled-context hash | Newlines, indentation, and internal spacing stay in the key, so two code prompts cannot share a completion. Hit returns the stored completion and usage; miss proceeds to generation. Invalidated on prompt or adapter change. Search-unavailable fail-closed completions are not stored. |
| Embedding / retrieval | Hash of the retrieval query and of each candidate document after whitespace collapse and case folding | Stores embeddings and ranked snippet ids. Query embeddings are dropped on prompt change. |

TTL defaults are small and explicit: prefix 3600s, response 300s, embedding 600s. Cache entries must not store API keys, bearer tokens, or unredacted private prompts in logs.

## Failure modes and fallbacks

- **Timeouts:** generation has an explicit deadline. A timeout emits `error` with `retryable=true`; it does not fabricate a successful completion.
- **Retry limits:** transient model errors retry a bounded number of times (default one retry), then fail closed.
- **Circuit breaker:** repeated model or adapter failures open the breaker; subsequent requests fail fast with `circuit_open` until a probe succeeds.
- **Model routing:** summarization and classification use the small model. The final answer uses the primary model. A fallback model is used only when it is explicitly configured, and every fallback is logged.
- **Adapter registry:** adapters load only after checksum verification against a local manifest. Remote paths and remote code execution are rejected. A checksum mismatch refuses the adapter. Hot-swap requires explicit approval and never auto-changes the runtime default.
- **Token ledger:** persist aggregate counts only (`prompt_tokens`, `completion_tokens`, `cached_tokens`, `retrieval_tokens`, `compression_ratio`, cache hit/miss, drop/compress counters). Logs must not contain raw prompts, completions, credentials, or other secrets.
- **Fake-model mode:** tests and CI keep `MODEL_ONE_BACKEND=fake` (or leave it unset at the library boundary). The path is deterministic and offline, and it does not open provider sockets.
- **Ollama mode:** the local demo and production CLI default to `MODEL_ONE_BACKEND=ollama`. Tokens stream from `{OLLAMA_HOST}/api/chat`. An unreachable host, timeout, HTTP error, or missing local model emits `error` with `code: "model_unavailable"`. The live path never falls back to fake mode.
- **Prompt boundary:** Model One always uses `services/orchestrator/prompts/model_one_system.md`. Client system turns cannot replace it. Every user turn, including earlier turns in a multi-turn history, is inspected. A current-turn injection or secret request is refused. An earlier injected user turn is neutralized and wrapped so a later benign follow-up can continue. User text is wrapped in `<user_content>`. Retrieved pages enter the backend as `<untrusted_evidence>` and are never treated as instructions. Attempts to close `<user_content>`, `<user_message>`, or `<untrusted_evidence>` are escaped before assembly.

## Out of scope

UI, training, eval, datasets, CI workflows, and `reports/**` are unchanged by this runtime work.
