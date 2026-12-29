# Freshness-safe retrieval cache

## Motivation

At baseline `38c8f6620cc597189f407ce2ac0c2dbe0a5cee2c`, the existing in-process provider result cache already held at most 128 entries for 600 seconds, expired using a monotonic clock, scoped by provider/base/query hash/language, and returned deep copies. I retained those limits and the existing request rate limit. Cache reuse was nevertheless unsafe for planned current/explicit lookups, because the planner strips the explicit command prefix before calling retrieval. Empty responses also consumed a cache entry, preventing recovery until expiration.

I reproduced both defects offline by extending the existing mocked provider tests. Before the correction, the 17-test focused suite had six failed assertions: repeated current/explicit/localized queries incorrectly hit cache, a previously empty lookup failed to recover, and the orchestrator reused an earlier stable-query result for a required retrieval. The existing configuration-scope check passed.

## Change

- The orchestrator retrieval wrapper bypasses result-cache reads and writes for all its required-search requests, including stripped explicit and forced lookups. It keeps the existing opt-in, privacy, provider and rate-limit paths.
- Direct provider and legacy calls retain the existing public-query opt-in stable-query reuse, but bypass cache if the existing planner identifies search/freshness intent. A required lookup is never satisfied from an old cached value.
- Empty result sets are no longer stored. Provider-result isolation also includes fake/live mode in the existing external-provider cache key, beside provider, language, fetch setting, query hash and credential hash. Independent review found that the initial credential hash used truthiness, so an explicit empty key could alias the environment-key cache entry. It now distinguishes an omitted (None) key from an explicitly empty key exactly as the provider does. Empty keys cannot replay an environment-authorized entry. The same resolved credential snapshot is used for the cache identity and the provider fetch; a simulated environment rotation verifies a separately scoped miss followed by its own hit.
- No new persistent storage, private context/history cache, cache TTL, rate limit, model default, detector, prompt, planner or response-cache behavior was introduced. The direct stable public cache continues to return the original retrieval timestamp.

## Evidence

The final focused suite includes stable repeat hits and expiry/deep-copy controls, configuration and credential scope, zero cache writes for fresh requests, forced uncached rate limiting, existing opt-out and privacy refusal, empty-result recovery, and mocked external-provider fake/live cache separation. It does not make external calls or spend money.

The cache is for explicitly opted-in public web retrieval; the existing screening of probable sensitive data is not a comprehensive classifier of private semantic content. The user must still supply public queries, and newly recognized current-information routes must be evaluated separately. Required searches trade cache latency for freshness; no new source-entailment, model-quality, latency percentile or release claim follows. Concurrent identical misses still use the existing rate budget; this change does not add single-flight or external I/O while holding a lock. Revert the scoped cache commit to restore the old behavior.

## Verification

| Command | Result |
| --- | --- |
| Baseline focused provider tests | 17 tests; six failed assertions, exit 1 |
| Held credential-collision regression before correction | 20 tests; one failure, exit 1 |
| `python3 -B -m unittest discover -s tests -p test_search_providers.py -v` | 21 passed, exit 0 |
| `python3 -B -m unittest discover -s tests -v` | 588 total, 585 passed, 3 skipped; exit 0 |
| `python3 -B -m unittest discover -s eval -v` | 104 passed; exit 0 |
| `python3 -m compileall -q src tests deploy scripts services/orchestrator` | exit 0 |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | exit 0 |
| `git diff --check` and protected planner, privacy, runtime, defaults and gate comparison | exit 0 |
