# Local assistant API

The HTTP interface is experimental and local-only. It loads the pinned base and checksum-verified trained adapter before listening. It is not a public service and must not be exposed to the Internet.

```bash
export ASSISTANT_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
./run.sh serve
```

From a second terminal, set the same key securely (do not commit it or paste it into shared logs), then call:

```bash
curl -fsS http://127.0.0.1:8089/healthz
curl -fsS http://127.0.0.1:8089/v1/chat/completions \
  -H "Authorization: Bearer $ASSISTANT_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"candid-assistant","messages":[{"role":"user","content":"Explain a Git commit in one sentence."}],"max_tokens":64}'
```

The partial OpenAI-style API supports a bounded conversation, non-streaming greedy generation and a token budget (1-128); client-provided system instructions, arbitrary model selection, tools and execution are absent. An optional `"use_search": true` flag retrieves and sanitizes public excerpts only when search is enabled. A valid response contains an assistant message under `choices[0].message.content`. No API call reaches a commercial model provider.

| Status | Meaning |
|---|---|
| 200 | Health or successfully generated response |
| 400 | Invalid schema, prompt, encoding or required headers |
| 401 | Missing or invalid bearer key |
| 413 | Request body larger than 16 KiB |
| 415 | Unsupported content type |
| 503 | Busy or failed generation |

Security: valid key required on completion calls and at process startup, constant-time comparison, local-only Docker port mapping, exact Content-Length read, duplicate JSON key rejection, control-token checks, 4096 character and 512 model-token input limits, single generation slot, 16 connection limit, socket inactivity timeout, no request logging or CORS. Model failure returns a real error, never a dummy successful response. The health endpoint is local and intentionally unauthenticated. HF offline environment variables are set; the serving container has bridge networking solely for host port mapping and should not be treated as an air gap.

Generation uses a cooperative 30-second Hugging Face generation deadline, not a hard process kill; a native kernel can still stall. The socket timeout is an inactivity threshold, not an absolute slowloris deadline. Do not expose this Python development server publicly. Deploying beyond the local machine requires a production HTTP server, stronger rate limiting and network/authentication controls. Treat every output as untrusted and do not execute it automatically.

```bash
python3 -m unittest discover -s tests -p test_api.py -v
```

The HTTP integration tests use an explicitly injected fake generator only to verify API protocol and security behavior, never as a production fallback.

## Public search

I enable authenticated `POST /v1/search` only with `ASSISTANT_WEB_SEARCH=1` and a [configured provider](WEB_SEARCH.md). I use `{"query":"OpenTelemetry","language":"en"}` to request excerpts without generation. Language defaults to English. Omitting `provider` uses the server selection, which defaults to Wikipedia. Explicit `searxng` and `fake` require matching server configuration. The offline fixture rejects network overrides. Otherwise `wikipedia` and legacy `web` remain available. Clients cannot set the instance URL.

I return `provider`, `language`, `status`, `text`, `sources`, `retrieval_only` and `cached`. Each source includes `title`, `url`, `source_name`, `snippet`, `retrieval_time` (UTC), `untrusted_evidence` and the compatible `excerpt` field. Cache hits preserve retrieval time. Empty results carry no citations. Invalid queries return 400. Disabled or unavailable search returns 503. In chat, `use_search: true` submits the current prompt for retrieval after validation and keeps evidence in the user role. Both authenticated routes share the existing single search slot: concurrent search or chat retrieval returns `503 {"error":"search_busy"}` without another provider call. The slot is released after retrieval and evidence validation, before generation admission. Health and ordinary chat do not acquire it.

## Response formats

I accept an optional string `response_format` on authenticated `POST /v1/chat/completions`. I return HTTP 400 with `{"error":"invalid_response_format"}` for other values, including null. I keep the HTTP body JSON with `Content-Type: application/json; charset=utf-8`. The examples below assume the same generated Markdown and illustrate the envelope with a shortened ID.

### Markdown

I preserve the original response bytes when the field is absent or set to `markdown`, given identical generation and request ID.

```json
{"messages":[{"role":"user","content":"Emphasize Hello."}],"response_format":"markdown"}
```

```json
{"id":"chatcmpl-example","object":"chat.completion","model":"candid-assistant","choices":[{"index":0,"message":{"role":"assistant","content":"**Hello**"},"finish_reason":"stop"}]}
```

### Text

I remove simple heading, emphasis, inline code and fence markers. I preserve code contents, indentation and link destinations. I treat ambiguous constructs as literal text. I display this field as text, never as markup.

```json
{"messages":[{"role":"user","content":"Emphasize Hello."}],"response_format":"text"}
```

```json
{"id":"chatcmpl-example","object":"chat.completion","model":"candid-assistant","choices":[{"index":0,"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop"}]}
```

### HTML

I render a small Markdown subset into a balanced fragment. I escape literal model markup, close unfinished fences and allow only formatting elements and validated HTTP, HTTPS or mailto link destinations. I never serve the fragment as an HTML document. I keep unsupported Markdown, including tables and lists, readable as literal lines. Links remain untrusted.

```json
{"messages":[{"role":"user","content":"Emphasize Hello."}],"response_format":"html"}
```

```json
{"id":"chatcmpl-example","object":"chat.completion","model":"candid-assistant","choices":[{"index":0,"message":{"role":"assistant","content":"<p><strong>Hello</strong></p>"},"finish_reason":"stop"}]}
```

### Streaming

I accept only `markdown` (default) and `text` on the separate `POST /v1/chat/stream` service. HTML produces a single `error` event with `unsupported_response_format`, `retryable=false` and no delta. Other invalid formats use `invalid_response_format`. Markdown keeps the original incremental stream. For text, I buffer generated pieces until usage arrives so formatting can span chunks. I then emit contiguous slices of the converted text before usage and completion. This delays the first text delta. Usage describes generation before conversion. I keep the event schema unchanged.
