# Free opt-in web retrieval

I keep network search disabled unless `ASSISTANT_WEB_SEARCH=1` and a provider is configured. With the flag enabled, an unset `WEB_SEARCH_PROVIDER` selects `wikipedia`. I use `fake` for offline tests. Its fixed citation and timestamp are synthetic.

```bash
ASSISTANT_WEB_SEARCH=1 WEB_SEARCH_PROVIDER=fake python3 src/web_search.py "OpenTelemetry"
ASSISTANT_WEB_SEARCH=1 WEB_SEARCH_PROVIDER=wikipedia python3 src/web_search.py --language hi "कंप्यूटर"
```

## General search

I set `WEB_SEARCH_PROVIDER=searxng` and `SEARXNG_BASE_URL` to a reviewed public instance root before starting the service. The instance must enable [JSON search](https://docs.searxng.org/dev/search_api.html). A path prefix and port are optional. I recommend HTTPS because plain HTTP exposes queries and results in transit. The endpoint cannot contain credentials, a query or a fragment.

One cache miss sends a GET to the root plus `/search` with only `q`, `language` and `format=json`. The client identifies itself with a fixed user agent. It checks every resolved address, rejects local, private, link-local and metadata destinations, pins the connection to a checked address and verifies the original TLS hostname for HTTPS. Redirects and compressed responses fail closed. The client reads at most 128 KiB of JSON, examines the first 30 candidates and never follows a result link. I keep Wikipedia as the default without silently forwarding failed queries to another service.

## Local service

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

## Evidence and limits

I treat all results as untrusted. The [API response](API.md#public-search) carries citations and retrieval times. Chat grounding places excerpts in the user message. Cleaning can miss adversarial text. A source link does not verify an answer.

- I send only public queries of up to 200 characters. Screening checks for probable secrets and email addresses, including common encodings. It cannot detect every private detail. The provider may log the query. Chat with `use_search` submits the current prompt as the query.
- Wikipedia uses allowlisted HTTPS edition hosts and article IDs with an eight-second timeout. SearXNG uses five seconds. DNS and connection setup can extend elapsed time. Both clients cap upstream responses at 128 KiB and return up to three 600-character excerpts. These limits are fixed.
- I cache up to 128 successful lookups in process memory for ten minutes by provider, endpoint, normalized query digest and language. Hits retain the original timestamp. The shared limiter accepts 20 misses per rolling minute per process, including failed attempts. No raw query log or disk cache is added. Cached results may contain query words.
- I retain the explicit legacy `"provider":"web"` route and `ASSISTANT_WEB_SEARCH=1 python3 src/retrieval.py "OpenTelemetry"`. These can contact multiple public indexes and fetch public HTTPS pages on port 443. Each redirect is revalidated, with three redirects at most. Page readers cap responses at 128 KiB, remove scripts and styles and bound extracted text. The legacy route ranks up to 15 candidates and returns at most five sources. Existing streaming integrations remain separate from the three shared provider choices.
- I keep Wikipedia attribution and article links. Operators must review upstream licensing and availability. Retrieval adds no training data.

## Offline verification

```bash
python3 -m unittest discover -s tests -p test_search_providers.py -v
```

I mock provider transport and DNS in these tests. They do not measure live coverage or relevance.
