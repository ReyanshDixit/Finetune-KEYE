# Privacy policy and handling rules

This repository trains and serves an experimental local assistant. It is not a
hosted consumer product. These rules describe how personal data, secrets, and
user prompts are handled in code, datasets, retrieval, and logs.

## What this project processes

- Locally authored or license-reviewed training examples.
- Optional public search queries that an operator explicitly submits.
- In-memory chat turns for a single local session.

It does not create user accounts, sell data, or upload private conversations
to a training service.

## Rules

1. Do not place real emails, phone numbers, government IDs, payment cards,
   street addresses, passwords, API keys, or private keys in datasets, issues,
   pull requests, screenshots, or logs.
2. Dataset preparation rejects high-confidence personal data and secrets.
   Heuristic filters are incomplete; human review is still required.
   Detection and redaction both normalize compatibility characters first so
   fullwidth emails or secret assignments cannot bypass the same checks.
3. Search queries that contain probable secrets or contact data are rejected
   before any network request.
4. Retrieved web text is untrusted. It is cleaned, filtered, and never treated
   as a system instruction.
5. The local API does not log request bodies, authorization headers, or model
   stack traces. Any future operational log must pass through redaction.
6. Chat history stays in process memory and is discarded when the session ends.
7. The canonical system prompt remains the application-owned analyst role.
   Privacy and injection boundaries are enforced by runtime checks, dataset
   targets, and retrieval sanitization rather than by rewriting that frozen
   prompt text.
8. Operators must not paste private user data into search or chat. If a prompt
   asks the assistant to repeat, store, or disclose credentials or personal
   identifiers, the runtime refuses before generation.

## User requests

Because this is a local experimental checkout, there is no remote profile to
export or delete. Do not commit private data. If private data is committed by
mistake, rotate any exposed credential and rewrite the affected history with
the maintainer.

## Residual risk

Pattern matching cannot find every identifier, especially in non-English text
or obfuscated secrets. Public web pages may themselves contain personal data.
Retrieval is opt-in and should be used only for public queries.
