# Local knowledge and bounded web fallback

## Configuration

This optional runtime path does not change model weights or training data. It is enabled when a local knowledge snapshot is configured, `KEYE_AGENTIC_RETRIEVAL=1` is set, or the request explicitly includes `use_web`. The native KeyE launcher enables this policy and public search by default, so its normal chat stream can automatically look up public facts without a separate search request. Other callers that omit these settings retain the previous search routing.

```sh
export KEYE_AGENTIC_RETRIEVAL=1
export ASSISTANT_WEB_SEARCH=1
export WEB_SEARCH_PROVIDER=searxng
export SEARXNG_BASE_URL=https://search.example.org
```

Replace the example URL with your own approved SearXNG origin or its application base path, not the `/search` endpoint. Configure the instance using its [official installation instructions](https://docs.searxng.org/admin/installation.html). Merge JSON output into its existing `settings.yml`:

```yaml
search:
  formats:
    - html
    - json
```

See the official [search settings](https://docs.searxng.org/admin/settings/settings_search.html) and [search API](https://docs.searxng.org/dev/search_api.html). Keep its existing rate limits and access protections. A manual public-query probe is:

```sh
curl --fail --max-time 10 --get 'https://search.example.org/search' \
  --data-urlencode 'q=Python programming language' \
  --data-urlencode 'format=json'
```

Only an operator-chosen public HTTPS endpoint on port 443, without credentials or query/fragment components, is accepted. Private/loopback addresses, private DNS resolutions, insecure TLS and redirects to disallowed addresses are not enabled by this upgrade. A localhost-only SearXNG instance is not supported by the existing SSRF boundary; do not disable that boundary to make it work. No community instance or paid provider is hardcoded. SearXNG forwards queries to its configured engines, so only public, non-sensitive requests can enter this path.

Set `KEYE_KNOWLEDGE_DIR`, `KEYE_KNOWLEDGE_ENCODER`, and `KEYE_KNOWLEDGE_RERANKER` to your local calibrated knowledge snapshot and matching model directories. The knowledge store has its own ingestion and calibration instructions.

## API

Existing endpoint: `POST /v1/chat/stream`, with the same SSE contract. New optional field:

| Field | Behavior |
| --- | --- |
| `use_web: true` | Permit a web fallback if operator-level external search is enabled and the request passes privacy, intent, and security validation. |
| `use_web: false` | Explicitly prohibit every external search path; local knowledge can still answer when its calibrated confidence is sufficient. |
| omitted | Use the configured runtime policy; operator-level search remains opt-in. |
| `retrieval: false` | Preserve the existing explicit no-retrieval contract; this takes precedence over `use_web: true`. |

The new field is strictly Boolean. Requests with local attachments cannot set it to true. Supplied private snippets are not sent to external providers. Plain greetings, identity, math and other non-lookup routes preserve existing local execution. Examples:

```json
{"messages":[{"role":"user","content":"What is Python?"}],"use_web":false}
```

```json
{"messages":[{"role":"user","content":"What are the latest Python releases?"}],"use_web":true}
```

## Unified provider boundary

The strict `search_providers.retrieve_provider(query, provider=...)` interface is shared by SearXNG, Mwmbl and Wikipedia. Each returns a provider name, `status` (`ok` or `no_results`) and `results`; unavailable providers raise a bounded transport error which the fallback controller handles. The existing `retrieve()`/legacy `sources` contract remains available for compatibility. The strict path does not reuse cached web results.

A normalized result has these fields:

| Field | Meaning |
| --- | --- |
| `title`, `excerpt` | Sanitized visible plain text, bounded to 150 and 600 characters before tighter model-context limits. |
| `url` | Original validated citation URL, never manufactured by the model. |
| `canonical_url` | Dedupe identity, not a replacement citation. |
| `provider`, `source_name` | Server-selected provider identity, not a provider-supplied claim. |
| `retrieved_at`, `retrieval_time` | Actual server retrieval timestamp in UTC; stored knowledge retains its ingestion timestamp. |
| `rank` | One-based position after filtering and deduplication. |
| `snippet` | Compatibility alias for the excerpt. |
| `source_type`, `untrusted_evidence`, `injection_filtered` | Explicit evidence trust flags; the strict path rejects injection-filtered rows. |

Canonical identities normalize DNS host casing, default ports and unreserved percent encodings, remove known tracking parameters and ordinary page fragments, and preserve unknown query parameters/order, significant SPA routes and Wikidata property anchors. They do not conflate different schemes, non-root trailing slashes or different query values. The first qualifying original URL is retained for citations. Web results from one page are deduplicated before the result cap, while distinct local chunks from the same document may remain separate evidence. Both raw and normalized strict evidence are checked for credential leakage, encoded boundary instructions and prompt injection. HTML and hidden executable content are removed without rendering or running it. Legacy partial-sanitization behavior remains compatible, but a discarded-instruction marker is preserved as metadata and cannot be laundered into strict evidence by truncation.

`use_web` is permission, not an instruction to search every turn. Ordinary conversation and non-lookup coding tasks continue locally; the existing `retrieval:true` flag retains its explicit-request semantics.

## Decision and verification

1. Classify the current prompt using the existing routing and privacy checks. Standalone public factual questions, definitions, named-topic explanations with factual subject cues, and current facts can enter the automatic path. Ambiguous contextual follow-ups and ordinary generative tasks are not added to that path. A project explicitly declared private or internal in the bounded conversation history remains local, even on a subsequent explicit lookup request. Screen the original prompt before rewriting or truncation, including encoded and sensitive content.
2. Query the local calibrated hybrid store. The internal result exposes `confidence`, `threshold` and `status`; high-confidence results with a valid timestamp, source URL, safe complete excerpt, and lexical relevance to the cleaned public query become evidence. An embedding match that fails these checks falls through to web search when allowed. Selection confidence is not an answer truth score or evidence that a query was present in the fine-tuning dataset. Uncalibrated or low-confidence data never authorizes factual output. Current officeholders and fresh facts require live evidence even if a static match scores well.
3. On a miss, check `use_web` and the operator policy. Try configured self-hosted SearXNG, then Mwmbl, then Wikipedia, stopping after a relevant valid result. Explicit Wikipedia-only queries stay Wikipedia-only. An invalid or missing SearXNG URL skips that provider; fake or unknown provider configuration never dispatches real network calls.
4. Enforce at most one local worker, a two-second local response deadline, the existing global two-search-worker limit and three-second aggregate web deadline. Divide the remaining deadline among remaining providers. A cold local load may continue warming in the one admitted daemon worker, but the requesting turn is not blocked indefinitely and another local worker is not spawned while it is busy. A provider may have roughly one second when all three are available; slow results may therefore be skipped. Cached responses are disabled for evidence in this path.
5. Accept at most three bounded excerpts, apply the existing safe URL/credential checks, sanitize instruction-like content, and require lexical relevance for both local and web snippets. This conservative relevance filter can reject legitimate semantic matches, especially long or multilingual requests. Retrieved material stays inside untrusted-context fences; private inputs and attachment content are not transmitted. Existing provider rate limiting and DNS pinning remain in place.
6. For the native runtime, use the existing JSON schema to generate an answer plus allowed source IDs. Before releasing any answer delta, require each complete factual sentence to match an actual retained excerpt sentence, with a single trailing citation list referencing all and only the cited evidence. Reject unsupported claims, swapped inline citations, unknown citation IDs, incomplete/oversized generations, and unsafe output. Append citations only from server-validated source metadata.

For the native Gemma runtime, a narrow standalone `Define …` or `What does … mean/stand for?` request may be answered directly with a clearly labeled verbatim source extract, only if a whole retained sentence directly defines the exact subject or matches its acronym expansion. The same citation membership, claim, output-security and source URL checks apply; no model-generated claim is implied. Other requests continue through the existing model and fail-closed checks.

The validator is deliberately extractive, not a semantic natural-language entailment model or independent fact-checker. Provider excerpts can still be inaccurate, misleading, or stale. The strict rule protects against invented claims but may refuse valid paraphrases, truncated snippets, or otherwise useful answers. No live provider response latency, factual accuracy, or semantic recall is certified by the offline tests. In particular this is not an unrestricted browsing agent: it uses bounded search excerpts, not arbitrary web page execution.

## Offline verification

```sh
python -m unittest discover -s tests -p 'test_agentic_retrieval.py' -v
python -m unittest discover -s tests -p 'test_auto_web_search.py' -v
python -m unittest discover -s tests -p 'test_search_normalization.py' -v
```

Tests use a real hybrid retrieval fixture store with injected deterministic encoder/index/reranker and mocked provider and model transports. They cover the local-answer route, three-provider fallback, disabled web, private queries, fresh data, citation mismatch, claim grounding, native/streamed output, bounded cold load and capacity. The normalization tests additionally cover all strict provider adapters, original citation identity, canonical dedupe before caps, HTML/encoded injection filtering, private URL rejection, invalid timestamps, fallback after rejected evidence and fresh-interpreter imports. No live network, GPU, or training run is required.
