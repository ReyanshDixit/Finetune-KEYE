# Runtime design (Phase 0)

**Owner:** ray  
**Issue:** #37  
**Status:** Phase 0 contract and design only. No runtime implementation in this change.

This note records the intended request path, token-budget policy, cache keys, and failure handling for the assistant runtime. Final SSE event names and payload fields are **UNKNOWN: `contracts/chat-stream.schema.json`**, pending Dots (#36). This document does not invent those events.

## Request flow

1. An authenticated client calls the runtime. The current local API is non-streaming `POST /v1/chat/completions`. Streaming `POST /v1/chat/stream` is planned after Dots merges `contracts/chat-stream.schema.json`.
2. The orchestrator normalizes the request (model, adapter, messages, `max_output_tokens`) and looks up caches.
3. Context is assembled under the hard budget below. Retrieved snippets, when used, are treated as untrusted data.
4. The selected model and checksum-verified adapter generate a completion, subject to timeouts, retries, and the circuit breaker.
5. The response includes a `usage` object that must validate against `contracts/usage.schema.json` (v1): `prompt_tokens`, `completion_tokens`, `cached_tokens`, `retrieval_tokens`, `compression_ratio`.
6. Stream framing, event names, and per-event fields remain **UNKNOWN: `contracts/chat-stream.schema.json`** until Dots (#36) publishes that contract. UI work stays blocked on that merge.

## Hard context budget

```
hard_budget = model_context_window - max_output_tokens - safety_margin
```

Assembled prompt tokens must stay `<= hard_budget`. Layers, in preservation order:

1. **Cached system prompt** — pinned; never dropped. Prefix-cache key is the system-prompt hash.
2. **Rolling summary** — compact digest of older turns that no longer fit verbatim.
3. **Last N turns** — most recent complete user/assistant pairs.
4. **Top-k retrieved snippets** — extractive compression only; `retrieval_tokens` counts tokens after compression; `compression_ratio = compressed_retrieval_tokens / raw_retrieval_tokens` (`1.0` when uncompressed or when retrieval is unused).
5. **Oldest non-pinned compression or drop** — if still over budget, compress or drop the oldest non-pinned content and log the action as a metric (`dropped_turns`, `compressed_turns`, token counts). Do not log raw prompt text.
6. **Over-budget remainder** — if the request still cannot fit, fail closed or truncate according to the later runtime implementation, and emit a **warning metric**. Do not inject an answer-side warning into the model reply.

## Cache keys

| Cache | Key material | Notes |
|---|---|---|
| Prefix / KV | Hash of the canonical system prompt | Invalidated when the system prompt bytes change. |
| Response | Normalized request + model id + adapter id + assembled-context hash | Hit returns the stored completion and usage; miss proceeds to generation. |
| Embedding / retrieval | Hash of the retrieval query and of each candidate document | Stores embeddings and ranked snippet ids, not raw secrets. |

Cache entries must not store API keys, bearer tokens, or unredacted private prompts in logs.

## Failure modes and fallbacks

- **Timeouts:** generation and retrieval have explicit deadlines. A timeout returns an error; it does not fabricate a successful completion.
- **Retry limits:** transient retrieval or model errors retry a bounded number of times, then fail closed.
- **Circuit breaker:** repeated model or adapter failures open the breaker; subsequent requests fail fast until a probe succeeds.
- **Model routing fallback:** if the preferred route is unavailable, the runtime may use an explicit, logged fallback route. Silent model substitution is not allowed.
- **Adapter registry:** adapters load only after checksum verification against the registry. Promotion and registry gating remain with Bro (#38). A checksum mismatch refuses the adapter.
- **Token ledger:** persist aggregate counts only (`prompt_tokens`, `completion_tokens`, `cached_tokens`, `retrieval_tokens`, `compression_ratio`, cache hit/miss, drop/compress counters). Logs must not contain raw prompts, completions, credentials, or other secrets.

## Out of scope for this Phase 0 change

Runtime code, `/v1/chat/stream`, UI, training, eval, datasets, CI workflows, and `reports/**` are unchanged. `reports/runtime-benchmark.json` versus the `reports/**` forbid remains an open question for the repo owner.
