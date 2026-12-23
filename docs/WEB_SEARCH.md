# Free opt-in web retrieval

The assistant's ordinary local chat and training remain offline. The optional search feature accesses public English Wikipedia through its [official MediaWiki search API](https://www.mediawiki.org/wiki/API:Search) and [plain-text extracts API](https://www.mediawiki.org/wiki/Extension:TextExtracts). It needs no API key, subscription or paid compute. It is an encyclopedia search, not a general internet search engine, a live news service, or a guarantee of factual accuracy.

CLI:
```bash
python3 src/web_search.py "OpenTelemetry"
```

Authenticated local HTTP:
```bash
export ASSISTANT_API_KEY="$(openssl rand -hex 32)"
export ASSISTANT_WEB_SEARCH=1
./run.sh serve
```
In a second terminal with the same API key in its environment:
```bash
curl -sS http://127.0.0.1:8089/v1/search \
  -H "Authorization: Bearer $ASSISTANT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"OpenTelemetry"}'
```

The JSON response contains `provider`, `status`, `text`, `sources` and `retrieval_only`. Text is a plainly labelled collection of retrieved excerpts with numbered sources, not a model-generated answer. Wikipedia is credited and the originating articles are linked. Excerpts may contain inaccurate or adversarial text; the feature never treats them as commands, executes them, or feeds them into model instruction context. No results or provider failure is reported explicitly rather than fabricating an answer. Original chat requests never automatically trigger a search.

## Safety and privacy

- Only the explicitly submitted public query goes to Wikimedia. Do not use sensitive, private, or personal search queries. Basic secret and email detection is defense in depth, not a comprehensive privacy filter.
- Fixed HTTPS destination and certificate verification; no user-supplied URLs, redirects, cookies, custom proxy or page fetching. At most three 600-character excerpts and 128 KiB upstream response.
- Search is disabled by default. It uses the existing bearer auth, body limits, connection bounds, and one separate search slot. A provider/network failure returns 503 without details or generated fallback. Network I/O has an eight-second timeout budget; operating-system DNS and TLS setup are not a hard real-time deadline.
- No stored credentials, query history, scraped corpus or background searches. Do not pass retrieved extracts as trusted model instructions.
- The API User-Agent identifies the project and contact profile per [Wikimedia's policy](https://foundation.wikimedia.org/wiki/Policy:User-Agent_policy). Respect provider throttling; there is no automatic retry. Wikipedia content is subject to its licensing terms; this feature retrieves brief excerpts for display, with attribution and source links, and does not add them into training data.
- General web search and model-generated source-grounded summaries are intentionally not claimed. A future provider would require separate evaluation of privacy, licensing and cost; no paid service is enabled.

## Local verification

The unit suite tests disabled mode, bearer authentication, query validation, provider failure, source formatting, and untrusted content. A real public query is tested separately from offline CI; no network dependency is added to CI.
