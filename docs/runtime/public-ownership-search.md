# Grounded public ownership queries

I found that `plan_query("Who is the owner of X?")` previously returned `search=False`. That permitted an ungrounded answer about a time-sensitive corporate structure. The new narrow public-company ownership intent recognizes direct questions about the named X social-network interpretation and entities explicitly described as a company, corporation, platform, or similar organization. X is disambiguated for search, not assigned an owner by code. The user's original question remains intact in model context. Bare ambiguous personal names, historical questions, first-person claims, private subjects, and disabled web search do not gain this automatic public lookup. The existing claim guard still handles private ownership assertions before any model or provider call.

Only a current successful lookup with eligible sources adds a fixed presentation instruction to distinguish the reported legal owner or parent from executives, shareholders, or beneficial ownership, state an ambiguous interpretation, and acknowledge insufficient verification. No specific company or person's ownership is encoded in the instruction. Retrieval timestamps identify when evidence was obtained, not when its assertions were independently confirmed. URL membership and the existing citation checks remain provenance checks, not proof of factual entailment. Current ownership bypasses the existing search cache; no freshness, citation, release, or model setting changed.

I also reduced repeated HTTPS setup during the existing multi-stage Wikimedia current-role lookup. One verified TLS connection per allowlisted host can be reused only within a single lookup; every connection is closed on success, cancellation, or failure. Redirects remain rejected, certificate and hostname verification remain enabled, the original shared deadline and size bounds still apply at each stage, and no connection is shared between callers. This is transport optimization, not caching a current fact.

## Measured retrieval only

On 30 December 2026, on the existing Mac, three paired calls of the same public query (`Who is the CEO of Microsoft?`) ran through the existing validated role statement lookup, using old per-stage transport (`search(query, role_fetcher=_fetch)`) and new request-scoped transport (`search(query)`). All six returned one source. Pair order alternated; no model generation or private data was involved.

| Pair | Previous ms | Reused connection ms |
|---|---:|---:|
| 1 | 1919.83 | 1644.84 |
| 2 | 1923.67 | 1660.66 |
| 3 | 1886.45 | 1554.43 |
| Median | 1919.83 | 1644.84 |

Observed median improvement was 14.3% for this three-pair public retrieval diagnostic. It does not establish a generalized p95, an end-to-end response speedup, or truth of the provider statement. A separate explicit ownership search returned three provider results in 905.46 ms, with the first title matching the social network. Before routing, the same user question did not trigger search at all; those are not equivalent latency measurements. Existing fast-mode budgets, cache TTLs and provider selection remain unchanged. No paid provider or model switch.

## Verification

Focused: six new ownership and transport tests plus 52 existing fast-search, public provider, Wikimedia role and claim-truthfulness tests passed. Tests prove scoped routing and transport behavior; actual model adherence requires a live chat retest. Rollback: revert this scoped change to restore the previous planner and per-stage HTTPS transport.
