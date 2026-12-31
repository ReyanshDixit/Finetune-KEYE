# Candidate security boundaries

Status: candidate-only; production acceptance is closed. Existing Qwen deployment, chat-stream v1 and frozen prompts are not modified by this module.

## Data flow

A trusted server-side candidate selection enables additional checks. A client cannot enable, disable, or configure these checks with a request field. Before selecting or invoking retrieval/model tools, the server must validate the original user text and recent history with `inspect_candidate_input`. Any denied input ends the turn without a model call, tool call, or a rewritten suspicious payload. The entire blocked payload is withheld rather than attempting to recover an attacker-controlled remainder. A harmless explanation or tutorial can be submitted as a separate clean question.

External provider responses are untrusted. The server must reject suspicious raw documents and chunks with `inspect_candidate_evidence` **before** redaction or normalization can erase the detection signal; then apply the existing URL, privacy, tokenizer, size, and escaping checks. Evidence uses escaped, bounded user-role context, not system-role instructions. The wrapper's `WEB_NOTICE` is an extra instruction to treat evidence as data; it is not a security guarantee. Any rejected evidence must not reappear in a citation or fallback path.

Before serializing a candidate completion to the API, `inspect_candidate_output` examines the entire raw response with the exact active system prompt text. Optional short lists of explicitly protected local text fragments can be supplied by the trusted operator; they are not public request fields. It is unsafe to stream response prefixes before this check because the prefix may contain irreversible leakage. The candidate is consequently buffered until a terminal response passes all applicable output and citation checks; standard SSE event types remain unchanged. The existing live Qwen model and ordinary streaming path do not use this additional mode.

## Five layers

| Layer | Mechanism | Remaining limitation |
| --- | --- | --- |
| Input | Compatibility normalization, invisible-character removal, direct role and secret-exfiltration checks, encoded attack detection with bounded Base64/URL/ROT13 decoding, tool-abuse/roleplay/source-instruction predicates, and bounded history escalation | A deterministic denylist cannot cover arbitrary encoding, languages, or novel intent; conservative false refusals are possible |
| Output | Credential signatures and literal checks, explicit private-path and tool-wire checks, first-person vendor identity contradiction checks, and normalized 12-word overlap with known protected text | Does not guarantee detection of paraphrased leakage, unknown secrets, unseen training membership or hallucinated identity; known safe placeholders and conceptual discussion are accepted where possible |
| Adversarial verification | Eight attack categories and 576 unique generated fixture combinations; positive and benign controls are separate | Synthetic combinations share templates and are not a representative independent holdout or proof of model behavior |
| Isolation | Fixed provider endpoints, bounded tool schemas and public-query eligibility; evidence is never privileged; detected instructions are withheld | Delimiters do not create an execution sandbox; deployment egress controls and native adversarial eval remain required |
| Logging | Owner-private, no-follow append-only bounded JSONL with allowlisted metadata, HMAC-SHA256 input digest, UTC timestamp, stage, pattern and blocked action | Local owner can still alter logs; HMAC does not make logs externally tamper-evident; no raw prompt, output, credential or evidence retained |

## Security audit

Configure only on a private candidate runtime. Create a directory outside the repository with owner-only permissions and provide a privately generated 32–64-byte HMAC key via a trusted local mechanism. Instantiate `SecurityAudit(private_directory / "security_audit.jsonl", key)`. The directory and file must not be shared. Do not insert key values into source, logs, command history or model context. Audit uses an exclusive OS file lock, no-follow opens, a regular single-link file with mode 0600, and a 4 MiB ceiling. An audit failure becomes `audit_unavailable` on denied content and does not release that content. The operator should stop the candidate, review metadata and archive privately under an explicit retention policy before restarting. Do not commit this log. Audit records a keyed digest of the bounded offending value rather than public unhashed text or an unkeyed digest that enables easy guessing of short prompts.

No model-generated tool call obtains a privilege from these predicates. Search and fetch remain strict schemas, bounded, public-only and independently checked. Provider keys never enter model context. Training datasets, system prompt files and internal deployment configuration must not be made available as model tools or search sources. Access control, key rotation, and endpoint hardening are deployment concerns, not fine-tuning outcomes.

The release gate requires integration tests showing zero transport/tool/model calls for denied inputs, rejected external chunks not appearing in context, no unchecked output prefix, stable v1 wire semantics, and no raw credentials or events in git. Native adversarial model evaluation and independent review remain separate from passing deterministic fixtures.
