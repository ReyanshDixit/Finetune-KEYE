# Next-iteration audit after privacy, safety-v3, and web retrieval

Date: 2026-12-24. Base: `main` at the merge of PR #32. This is an engineering
review of the local experimental assistant, not a penetration test, model
evaluation, or production certification.

## Scope

Reviewed `src/`, `config/`, `data/`, `scripts/`, `tests/`, `deploy/`,
`.github/`, `README.md`, and `SECURITY.md`, with emphasis on privacy,
prompt injection, retrieval reliability, dataset isolation, and runtime
refusals.

## Confirmed defects fixed in this iteration

1. Redaction skipped NFKC normalization, so compatibility-character emails
   and secret assignments could be detected and still remain in logs or
   sanitized excerpts.
2. Retrieval SSRF checks treated IPv4-mapped IPv6, NAT64, decimal/hex/short
   IPv4 hostnames, and carrier-grade NAT as public. Redirects to mapped
   loopback were accepted when a test resolver did not re-check the hop.
3. Page fetches resolved a hostname and then opened a new connection by
   name, which left a DNS-rebinding window.
4. Wikipedia candidate URLs trusted upstream `fullurl` values, including
   off-host links.
5. Default Wikipedia search returned unsanitized extracts. Grounded chat
   already sanitized excerpts, but display search and source titles did not.
6. HTML cleaning copied the document title into the excerpt body.
7. Several high-confidence privacy-disclosure requests were not refused,
   including mixed questions that asked to repeat a secret.
8. Generation filters blocked secrets, SSNs, and payment cards, but not
   email addresses.
9. safety-v3 validation and holdout had only one example per required
   category. DPO validation did not use the shared privacy detector.

## Verification

See the pull request for exact commands and test counts. No GPU training,
adapter promotion, or deployment is part of this change.

## Residual risk

Heuristic PII, injection, and relevance filters remain incomplete.
Public HTML search providers can rate-limit clients. Retrieved pages can
still be stale, wrong, or adversarial after sanitization. safety-v3 is
English-only, untrained, and too small to measure model behavior. Adaptive
jailbreaks still need independent output review.

## Follow-up iteration on this branch

1. Added `data/multilingual/safety-holdout.jsonl` and
   `src/multilingual_boundary_eval.py` covering English, Hindi, Hinglish,
   Spanish, French, Portuguese, Arabic, Japanese, Chinese, Bengali, Tamil,
   Telugu, and Gujarati for direct injection, privacy disclosure, and
   benign security questions.
2. Wired OASST cleaning, expansion cleaning, and DPO dialogue-holdout
   verification through `privacy.contains_sensitive`, catching SSN, JWT,
   street-address, and GitHub-token cases that older regexes missed.
3. Wikipedia provider errors now fall back to the remaining web providers.
   Live retrieval diagnostics are opt-in via
   `scripts/live-retrieval-check.py` and stay out of CI.

## Recommended next iteration

1. Run an authorized safety-v3 training and independent holdout evaluation
   only after explicit user approval. Do not promote on dataset size.
2. Native-speaker review of the multilingual holdout phrasing; the current
   set is a deterministic boundary suite, not a fluency evaluation.
3. Keep live provider measurements separate from offline CI, and record
   rate-limit behavior when operators run the diagnostic.
4. Extend the shared privacy scanner to remaining one-off filters such as
   technical-research cleaning if those pipelines ingest new third-party text.
5. Keep model-output review for adaptive injection cases; deterministic
   filters are defense in depth only.
