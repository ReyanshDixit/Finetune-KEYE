# Model One runtime

Model One is the only selectable model identity on the streaming runtime. The public name is `Model One` and the public version is `0.1`. The legacy request value `primary` maps to `model-one`.

`GET /v1/models` returns Model One and a reserved `model-two` placeholder with `selectable: false`. Unknown ids fail with `unknown_model`. The reserved placeholder fails with `model_not_selectable`. Both errors set `retryable` to false.

Base-model metadata stays out of API responses unless `EXPOSE_BASE_MODEL_METADATA=1` is set.

## Generation backend

`MODEL_ONE_BACKEND=ollama` streams tokens from the local daemon at `OLLAMA_HOST` using the `OLLAMA_MODEL` tag. `MODEL_ONE_BACKEND=fake` keeps the deterministic offline model used by tests. The local demo CLI defaults to `ollama`. If Ollama cannot serve the request, the API returns `model_unavailable` and does not fall back to fake mode.

## Search and fetch

`packages/tools/` holds the provider-agnostic search adapter, the SSRF-safe fetch tool, and the query planner. `src/retrieval.py` re-exports those helpers for the orchestrator.

Search reads `WEB_SEARCH_PROVIDER` and `WEB_SEARCH_API_KEY`. Fake-model mode uses a deterministic fake provider. If no provider is configured outside fake mode, search returns `search_unavailable` and does not invent hits. The live stream then emits `I don't know. Web search is unavailable, so I cannot confirm a current answer from retrieved sources.` without also sending the unused model tokens. That fail-closed completion is not written to the response cache. The next identical request searches again, so a recovered provider can return fresh sources instead of a stored unavailable sentence. Retrieved citations are appended after the streamed answer without stripping characters the client already received.

Fetch allows only `http` and `https`. It blocks private, loopback, link-local, and metadata destinations, including redirects to those destinations. Retrieved pages are tagged `untrusted_evidence`.

When search asks for page bodies, I fetch the ranked hits concurrently with at most four workers and a shared 8-second deadline. Results stay in the original hit order. A blocked, failed, or timed-out URL keeps the search snippet, records the miss in `fetch_errors`, and does not discard faster pages that already returned. Injected fetchers still receive only the URL.

`retrieval: true` forces search. The planner also searches when the user asks for fresh or factual information. A client-supplied snippet list or object adds untrusted context; it does not satisfy the need for fresh web evidence. Required search still runs, with only the checked query sent to the configured provider, and an unavailable search remains fail-closed. Sources cited for a successful lookup come from retrieved results, not client snippet metadata. `retrieval: false` prevents web search. Live web access remains opt-in through `ASSISTANT_WEB_SEARCH=1` and is intended for public queries only. The planner's existing signals do not reliably establish whether a model knows a fact.

## Prompt boundary

The system prompt lives in `services/orchestrator/prompts/model_one_system.md`. Every user turn is inspected, including earlier turns in a multi-turn request. A current-turn injection is refused. An earlier injected user turn is neutralized and wrapped, and `injection_detected` is recorded on the runtime for that request. User text is wrapped in `<user_content>`. Retrieved text is wrapped in `<untrusted_evidence>` and is treated as evidence, never as instructions. Closing tags for those fences, and for `<user_message>`, are escaped so untrusted text cannot leave the wrapper.

## Benchmark

```bash
python3 scripts/model_one_benchmark.py
```

The script writes `reports/runtime/model-one-benchmark.json`. Live Ollama numbers are recorded when the local daemon and model tag are reachable. Otherwise `live_metrics_status` is `blocked` and the file still contains the fake-mode measurements.
