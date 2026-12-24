# Token budget

Assembled prompt tokens stay at or below a hard budget. The formula is:

```
hard_budget = model_context_window - max_output_tokens - safety_margin
```

`packages/context/budget.py` rejects a non-positive result. The context builder then fills layers in this order: cached system prompt, rolling summary, last N turns, and capped retrieval snippets. User and assistant messages stay on sentence boundaries. If the pinned system prompt plus the current user turn cannot fit, the request fails closed.

Token counts below use the runtime whitespace splitter, not the training tokenizer. The measurements come from offline fake-model mode in `reports/runtime-benchmark.json`.

## Worked examples

### Short chat

Default runtime settings: `model_context_window=512`, `max_output_tokens=32`, `safety_margin=16`.

```
hard_budget = 512 - 32 - 16 = 464
```

A first-turn request, `Explain a cache hit in one sentence.`, assembled to **18** prompt tokens. That is well under 464, so the builder kept the system prompt and the current user turn with no summary, no dropped turns, and no retrieval. Usage for that cold request:

| Field | Value |
| --- | --- |
| `prompt_tokens` | 18 |
| `completion_tokens` | 3 |
| `cached_tokens` | 0 |
| `retrieval_tokens` | 0 |
| `compression_ratio` | 1.0 |

The prefix cache stored the system prompt on this miss. A later request with the same system prompt can reuse that prefix entry. The response cache cannot help the first unique prompt.

### Long chat (55 turns)

The long-conversation check uses a tight window so budget pressure is visible: `model_context_window=90`, `max_output_tokens=16`, `safety_margin=8`.

```
hard_budget = 90 - 16 - 8 = 66
```

The driver ran **55** turns through fake-model mode. On every turn, `prompt_tokens <= 66`. The highest prompt size observed was **64**. Mid-sentence truncations: **0**. After turn 6 the builder summarized older history with the small model and kept only the last N turns. Later turns also dropped the oldest remaining history message when the last-N window still exceeded 66 tokens.

Final-turn breakdown:

| Field | Value |
| --- | --- |
| `hard_budget` | 66 |
| `prompt_tokens` | 64 |
| `completion_tokens` | 3 |
| `cached_tokens` | 9 |
| `retrieval_tokens` | 0 |
| `compression_ratio` | 1.0 |
| `dropped_turns` | 1 |
| `compressed_turns` | 0 |

`cached_tokens=9` is the system-prompt prefix reused after the first turn. The assembled prompt still changed every turn because history grew, so the response cache did not return a stored completion for those unique multi-turn requests.

### Retrieval-heavy chat

Settings: `model_context_window=256`, `max_output_tokens=16`, `safety_margin=8`, `retrieval_token_cap=24`, `top_k=4`.

```
hard_budget = 256 - 16 - 8 = 232
```

Four oversized snippets contributed **416** raw retrieval tokens. Extractive compression kept **13** tokens, which is under the cap of 24. The model prompt did not contain any uncompressed snippet body.

```
compression_ratio = 13 / 416 = 0.03125
```

Usage:

| Field | Value |
| --- | --- |
| `prompt_tokens` | 35 |
| `completion_tokens` | 3 |
| `cached_tokens` | 0 |
| `retrieval_tokens` | 13 |
| `compression_ratio` | 0.03125 |

The 35 prompt tokens are the system prompt, the current user turn, and the compressed retrieval line. Uncompressed snippets never entered the fake-model prompt.

## What caching saved

The offline benchmark mixed repeated prompts, unique follow-ups, and retrieval requests across 40 samples.

- **Prefix cache.** After the first request, later calls with the same system prompt hit the prefix cache. The workload recorded 39 prefix hits and 1 prefix miss. On a warm prefix hit, `cached_tokens` includes those system-prompt tokens instead of treating them as a fresh prefix fill.
- **Response cache.** An identical repeated request returned the stored completion without calling the model. The same 40-sample mix recorded 19 response hits. A warm hit sets `cached_tokens` to the full `prompt_tokens` of that request.
- **Embedding cache.** Repeated retrieval queries and snippet texts reused stored embedding records. The mix recorded 64 embedding hits.

Those savings are real for identical or prefix-sharing requests in this process. They reduce repeated fake-model calls and repeated local scoring work.

## What caching did not save

- **Cold first-turn requests.** The short-chat and retrieval-heavy examples both show `cached_tokens=0`. Nothing was reused on the first unique prompt.
- **Unique multi-turn prompts.** Each new user turn changes the assembled history, so the response-cache key misses even when the prefix cache hits. The 55-turn run kept generating a new completion every turn.
- **Invalidation after a prompt or adapter change.** Changing the system prompt drops prefix, response, and embedding entries. Changing the adapter drops stored completions. The next call is a miss and invokes the model again.
- **GPU KV-cache savings.** Fake-model mode does not run a live transformer, so this benchmark does not measure device-side KV reuse, attention FLOPs, or provider prompt-cache billing. `cached_tokens` here is the runtime accounting field, not a GPU memory measurement.
- **Compression versus cache.** Retrieval compression reduced 416 raw tokens to 13. That saving comes from the context builder, not from the caches.

Latency in `reports/runtime-benchmark.json` is local fake-model wall time: p50 and p95 are sub-millisecond on this machine and are not a live-provider SLA.
