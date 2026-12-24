# Security and privacy audit

Date: 2026-12-24. Scope: training/data pipelines, assistant runtime, optional
retrieval, and repository hygiene. This is an engineering review, not a
penetration test or production certification.

## Findings

| Area | Previous gap | Change |
|---|---|---|
| PII detection | Separate narrow regexes for email and a few key formats | Shared `src/privacy.py` covering email, phone, SSN, payment card, street address, and common secret formats |
| Logs | API already suppressed request logs | Redaction helper for any operational text; search/query paths reject sensitive queries |
| System prompt | Frozen analyst prompt has no privacy paragraph | Prompt text stays byte-identical; runtime refusals, dataset targets, and retrieval wrappers enforce privacy and injection boundaries |
| Dataset cleaning | quality-v2 and prepare.py rejected a few markers | New safety-v3 pipeline validates schema, deduplicates, filters PII/noise, and checks injection/privacy coverage |
| Prompt injection | Direct refusal existed; retrieval stayed display-only | Dataset now includes direct, indirect, extraction, and privacy-boundary targets; retrieved text is sanitized before any model context |
| Web search | Wikipedia intros only; no general web fetch or HTML cleaning | Multi-provider search, public-HTTPS fetch with SSRF checks, HTML/boilerplate stripping, relevance/quality filters, untrusted-content sanitization |
| Secrets in repo | No live credentials found in application source | Continue to keep `.env`, keys, and private chats out of Git |

## Runtime boundaries that remain

- Callers cannot supply a system, developer, or tool role.
- High-confidence override and secret-exfiltration prompts are refused.
- Generation still has no shell, file, or autonomous tool access.
- Search remains opt-in and disabled unless `ASSISTANT_WEB_SEARCH=1`.
- Default `/v1/search` stays retrieval-only. Grounded answers require an
  explicit `use_search` chat flag and still wrap excerpts as untrusted data.

## Residual risk

Adaptive jailbreaks, novel secret formats, and poisoned web pages can evade
heuristics. Small experimental models can still ignore training targets.
No public deployment or model promotion is authorized by this audit.
