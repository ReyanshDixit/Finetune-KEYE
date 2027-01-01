# Bounded public search (opt-in)

The normal local launcher keeps its existing free Wikimedia mode and configured provider overrides. Use `KEYE_FAST_SEARCH=1 python3 -m api.keye_chat` for a foreground search wait budget of 1.4 seconds. This is a latency-versus-availability experiment, not a new default or release claim. The existing current-role lookup may take 3–4 seconds when it needs spelling correction and multiple Wikimedia calls; fast mode can intentionally return "I could not verify this within the time budget" rather than invent evidence. Set `KEYE_FAST_SEARCH=0` (or unset it) for the established provider behavior.

The existing intent planner avoids small talk and local algorithm questions, and searches current/time-sensitive questions, public named officeholders, factual lookup cues and explicit web requests. It cannot prove that an arbitrary named person is a public figure or that the model knows a fact; no speculative private-name search is added. Fast mode rejects personal/internal/attachment context and retains existing probable-secret screening, injection guards, Off, attachment restrictions and provider rate caps. Only the checked query goes upstream. It never sends full chat history or an attachment. Other configured provider types retain their existing behavior, not this fast-path guarantee.

Two provider jobs maximum globally; no queued work. Each starts only if a slot is available, shares the caller's deadline and cancellation signal, retains validated nonempty URL/timestamp/source evidence only, and discards late results. Socket timeout and monotonic checks apply between requests and reads. A stalled platform DNS or header operation cannot be forcibly terminated by Python; its worker retains its slot until it exits. With both slots occupied, return unavailable immediately rather than creating more threads. Cancellation stops subsequent provider stages and cache writes. This bounds foreground wait, not every operating-system network call or end-to-end model generation.

Optional racing is explicit: `KEYE_FAST_SEARCH_SECONDARY=searxng` with the primary Wikimedia provider and an already configured valid public HTTPS `SEARXNG_BASE_URL`, or `KEYE_FAST_SEARCH_SECONDARY=wikipedia` with primary SearXNG. The provider's existing public-address, DNS pinning and redirect rules apply. Role queries do not race a generic excerpt provider. First structurally valid nonempty source result wins; structural validity is not proof of truth. No paid provider or key is introduced. Search and fetch status events remain the existing SSE contract.

Stable public educational lookups (definition, syntax, guide, etc.) in fast mode may use the existing normalized-whitespace query hash, exact language/provider identity and 3,600-second opt-in TTL (separate cache namespace; the ordinary path retains 600 seconds); the original retrieval timestamp is retained. Current/freshness/officeholder questions bypass cache. The normal runtime's uncached retrieval stays unchanged. Cache is never used for attachment payloads. Empty, invalid, canceled and expired results are not cached by the fast path.

## Synthetic measurement

Run `python3 -B scripts/benchmark_fast_search.py --output reports/runtime/search-latency.json`. This uses only loopback fixtures with synthetic delays and example-domain source identifiers; it does not call provider APIs or any model. Paired single-provider cases use identical delays and report both timing and outcome. Two-provider race cases deliberately differ in provider count and are not comparable as a pure latency improvement. The search-trigger fraction describes the scripted fixture mix, not actual user traffic. Actual provider performance and the production latency gate remain unverified by this experiment.

## Live continuation measurement

The fast path retains its default-off 1.4-second budget and global two-worker cap, original intent gate, private-query and public URL validation, and first-valid race. I isolated its validated cache entries from the ordinary cache (one hour vs the unchanged ordinary ten minutes). Stable educational lookup only; current facts, role lookups, private context and attachments remain uncached. A budget miss explicitly says "I could not verify this within the time budget" and returns no citation. Regression coverage checks the existing search started/completed events, no URL on timeout, positive and negative intent cases, invalid provider results, expiry, default isolation and privacy. Unknown entity lookup is limited to explicit public lookup/factual cues; automatic model-confidence detection or speculative search for arbitrary private people is not claimed.

On Dec 30 I measured nine fixed public or local prompts through `tools.planner.plan_query` and `orchestrator.retrieval.search_and_fetch` with `ASSISTANT_WEB_SEARCH=1 WEB_SEARCH_PROVIDER=wikipedia KEYE_FAST_SEARCH=1 KEYE_FAST_SEARCH_SECONDARY="" PYTHONPATH=src:packages:services` in a fresh Python process. Only case labels, hashes, timing and counts are saved in [search-latency.json](../../reports/runtime/search-latency.json), under continuation_live. No raw query or fetched text retained.

| Metric | Observed |
|---|---:|
| Search-triggered requests | 5/9 (55.56%) |
| p50 search ms | 995.268 |
| p95 search ms | 1433.991 |
| Successful retrieval responses | 4/5 (one cache hit) |
| Deadline / empty citations | 1/5 |
| Repeated stable lookup (cache hit) | 1.920 ms |

This is actual public provider retrieval timing, not total completion latency, truth validation, or traffic-wide performance. Race is covered by existing deterministic tests; no second live free provider is configured in this run. Synthetic earlier measurements remain in the same JSON. All 725 Python tests (3 skips), 104 evaluation tests and 50 focused search/provider/privacy/guard/SSE tests passed; protected source, threshold, contract and model configuration diff unchanged. No paid provider, secret transfer or default change.

The full native Gemma launcher enables the existing fast mode with a scoped three-second foreground search budget instead of the generic 1.4-second experiment. This accommodates variable public Wikimedia latency without changing global worker caps, rate limits, cancellation, validated cache policy, privacy screening or citation checks. Explicit public `Search Wikipedia for …` and `Search the web and explain what … is, with a source` wrappers are removed only after screening the original and planned queries, then the normalized query is screened again. No automatic general search provider or fake citations are introduced; Wikimedia is a public reference source, not a comprehensive live-news or real-time finance service.
