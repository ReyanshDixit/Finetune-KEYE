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

I return `provider`, `language`, `status`, `text`, `sources`, `retrieval_only` and `cached`. Each source includes `title`, `url`, `source_name`, `snippet`, `retrieval_time` (UTC), `untrusted_evidence` and the compatible `excerpt` field. Cache hits preserve retrieval time. Empty results carry no citations. Invalid queries return 400. Disabled or unavailable search returns 503. In chat, `use_search: true` submits the current prompt for retrieval after validation and keeps evidence in the user role.
