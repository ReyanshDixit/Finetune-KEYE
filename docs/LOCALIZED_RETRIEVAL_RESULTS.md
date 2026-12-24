# Localized public information retrieval

## Change and motivation

Add opt-in localized Wikipedia retrieval for 36 fixed supported language
editions, with English still the backward-compatible default. Users must
explicitly supply a public query and supported code. Native query text is
preserved; no automatic translation, personal chat upload or provider
fallback. Returned excerpts and source links are data, not instructions.

## Metrics and verification

Local unit tests test all allowlisted hosts against transport fixtures,
TLS host selection, source URLs, invalid language codes, authentication and
privacy checks. No external network dependency in CI.
A real public Hindi CLI lookup (synthetic query 'कंप्यूटर') completed
successfully; three excerpts linked to hi.wikipedia.org page IDs 71644,
184838 and 191853. See [retrieval docs](WEB_SEARCH.md).

## Residual risk and uncertainty

Only Hindi live retrieval was exercised; other editions were validated
offline, not by actual provider calls. Wikipedia may be inaccurate or
incomplete, and its text can contain adversarial material. No generic web
search, translation or model-based factual accuracy guarantee. Query
secret detection is partial; do not submit private information. The 36
lookup editions are not a claim of 36 languages of model fluency.

## Rollback path

Disable ASSISTANT_WEB_SEARCH or revert this PR, leaving the ordinary local
offline model path and default selection intact.

## Decision and acceptance criteria

Merge the code only after local and remote checks pass, without model
promotion or deployment. Keep retrieval explicitly opt-in, isolated from
chat generation, and bounded.
