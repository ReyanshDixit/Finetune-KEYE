# Free opt-in web retrieval

The assistant's ordinary local chat and training remain offline. The optional
search feature has two providers:

- Wikipedia across 36 explicitly selected editions, using the official
  MediaWiki search and extract APIs.
- A general web pipeline that queries public keyless search pages, fetches
  HTTPS result documents after SSRF checks, strips HTML and boilerplate,
  ranks excerpts, and sanitizes untrusted instructions.

Neither provider needs an API key. Neither is a guarantee of factual accuracy
or complete live-web coverage. Some public HTML search sites rate-limit
automated clients; the pipeline then falls back to the remaining providers.

CLI:
```bash
python3 src/web_search.py "OpenTelemetry"                 # default en
python3 src/web_search.py --language hi "कंप्यूटर"
python3 src/web_search.py --language ta "கணினி"
python3 src/retrieval.py "OpenTelemetry"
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

Choose a non-English edition explicitly by adding a field such as `"language":"hi"` and using a suitable public query in the same request. The English default is unchanged. Accepted codes (based on the [official Wikimedia edition list](https://meta.wikimedia.org/wiki/List_of_Wikipedias)):

```text
ar as bn de en es fa fr gu hi id it ja kn ko ml mr nl
or pa pl ps pt ru sd si sw ta te th tl tr uk ur vi zh
```

The selected edition supplies source-language excerpts. This is not language detection, automatic translation, or universal model language proficiency. A mixed-language query is sent as provided (apart from whitespace normalization); no inferred edition or fallback query is sent. Unsupported language codes are rejected rather than interpolated into hostnames.

The JSON response contains `provider`, `language`, `status`, `text`, `sources` and `retrieval_only`. Text is a plainly labelled collection of retrieved excerpts with numbered sources, not a model-generated answer. Wikipedia is credited and the originating articles are linked. Excerpts may contain inaccurate or adversarial text.

Default `/v1/search` remains retrieval-only and does not call the model. Chat
may set `"use_search": true` only when search is enabled. That path wraps
sanitized excerpts as untrusted user-level evidence. Retrieved text never
becomes a system or tool role. No results or provider failure is reported
explicitly rather than fabricating an answer. Original chat requests never
automatically trigger a search.

Authenticated web search:
```bash
curl -sS http://127.0.0.1:8089/v1/search \
  -H "Authorization: Bearer $ASSISTANT_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"OpenTelemetry","provider":"web"}'
```

## Safety and privacy

- Only the explicitly submitted public query goes to Wikimedia. Do not use sensitive, private, or personal search queries. Basic secret and email detection is defense in depth, not a comprehensive privacy filter. Validation permits linguistic zero-width joiners/non-joiners but checks a normalized joiner-free copy for probable secrets. Other control and format characters stay blocked.
- Immutable allowlist of HTTPS destinations and certificate verification; no user-supplied URLs, redirects, cookies, custom proxy or page fetching. At most three 600-character excerpts and 128 KiB upstream response.
- Search is disabled by default. It uses the existing bearer auth, body limits, connection bounds, and one separate search slot. A provider/network failure returns 503 without details or generated fallback. Network I/O has an eight-second timeout budget; operating-system DNS and TLS setup are not a hard real-time deadline.
- No stored credentials, query history, scraped corpus or background searches. Do not pass retrieved extracts as trusted model instructions.
- The API User-Agent identifies the project and contact profile per [Wikimedia's policy](https://foundation.wikimedia.org/wiki/Policy:User-Agent_policy). Respect provider throttling; there is no automatic retry. Wikipedia content is subject to its licensing terms; this feature retrieves brief excerpts for display, with attribution and source links, and does not add them into training data.
- Page fetches allow only public HTTPS on port 443, reject credentials in URLs, resolve and block private or local addresses, follow a small redirect budget, and cap response size and time.
- Literal and encoded loopback/private hosts are rejected, including IPv4-mapped IPv6, NAT64, decimal/hex/short IPv4 forms, and carrier-grade NAT. After DNS, the fetch connects to the already checked public address while verifying TLS against the original hostname.
- Wikipedia `fullurl` values are kept only when they stay on the selected allowlisted edition host. Display excerpts are sanitized the same way as grounded chat: injection-like sentences and high-confidence secrets are stripped or replaced.
- HTML cleaning removes scripts, styles, navigation, and common boilerplate, then normalizes whitespace. Relevance scoring and quality filters drop empty, repetitive, or weakly related excerpts. Duplicate URLs and near-identical extracts are removed.
- Before any grounded model context, injection-like sentences and high-confidence secrets are stripped or replaced. Display search still labels remaining text as unverified.
- No paid search API is enabled. Provider availability, licensing, and result quality still need operator review.

## Local verification

The offline unit suite tests disabled mode, bearer authentication, query and edition validation, real HTTPS transport routing against mocked responses for all 36 editions, provider failure including redirects, localized source attribution, and untrusted content. If Wikipedia is unavailable or returns a provider error, web search continues with the remaining public providers instead of aborting the whole request. Edition availability and relevance still depend on Wikimedia; mock success is not a claim of live upstream validation.

Live provider checks stay outside CI:

```bash
ASSISTANT_LIVE_RETRIEVAL=1 python3 scripts/live-retrieval-check.py "OpenTelemetry"
```

That diagnostic is opt-in, uses only a public query, and reports provider status. Offline unit tests continue to mock transport.
