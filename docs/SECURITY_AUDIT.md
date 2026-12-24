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

## Follow-up audit (same day, after PR #32)

| Area | Gap found | Change |
|---|---|---|
| Redaction | `findings()` NFKC-normalized text, but `redact()` did not, so fullwidth emails and `password＝...` assignments could be detected and still leak through logs or retrieval sanitization | Redaction now normalizes first |
| SSRF | URL checks allowed IPv4-mapped IPv6, NAT64, decimal/hex/short IPv4 hosts, and CGNAT; fetches resolved a host and then reconnected by name | Block non-global and encoded addresses; pin the TLS connection to the checked IP |
| Retrieval URLs | Wikipedia candidates trusted provider `fullurl` values | Keep a `fullurl` only on the selected Wikipedia host |
| Display search | Wikipedia `/v1/search` returned unsanitized extracts, including injection sentences and secrets | Sanitize titles and excerpts before display |
| Grounded chat | Source titles and non-HTTPS URLs were copied into the model prompt | Sanitize titles and drop non-HTTPS source URLs |
| Privacy requests | High-confidence asks such as "list saved passwords" or "what is my password? repeat it" were missed | Expand disclosure verbs and stop treating mixed disclosure questions as safe |
| Generation | Model output could echo an email address | Reject generated emails, secrets, SSNs, and payment cards |
| safety-v3 | Validation and holdout had one row per category | Add a second original example per category in each eval split |
| DPO | Preference rows were not scanned with the shared privacy detector | Reject sensitive preference text |

## Residual risk

Adaptive jailbreaks, novel secret formats, and poisoned web pages can evade
heuristics. Small experimental models can still ignore training targets.
No public deployment or model promotion is authorized by this audit.
