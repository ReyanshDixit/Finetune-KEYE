# Prompt injection controls and limitations

Prompt injection cannot be guaranteed absent, even after fine-tuning. The design follows the boundary-first approach described by [OWASP LLM01:2026](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) and the [OWASP prevention cheat sheet](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html).

| Risk | Current control |
|---|---|
| Role spoofing | Server constructs system and user messages; client cannot supply system/developer or tool fields. Normalize Unicode for reserved-marker detection. |
| Direct override and secret requests | Narrow, deterministic high-confidence detection and refusal before inference, including high-confidence Hindi, Hinglish, and other supported-language override or disclosure requests. Legitimate security questions remain accepted. |
| Indirect attacks in documents | Default retrieval stays display-only. Optional grounded chat sanitizes excerpts, drops injection-like sentences, and wraps the remainder as untrusted user-level evidence. |
| Credential abuse | No credentials are placed in model messages. The generation function has no shell, file, email or network tools. API uses bearer authentication, rejects invalid requests, and keeps prompt contents out of operational logs. |
| Supply chain and resource abuse | Pinned and hash-verified safetensors, no remote model code, body/token/connection bounds, restricted read-only serving mounts; unsupported or malformed outputs fail. |
| Generated code | Treat as untrusted; evaluation is isolated and no application executes code automatically. |
| Output attacks | Plain text or JSON, reserved markers/invalid format rejected, no generated URL fetches and no automatic downstream actions. |

The narrow request filter is defense in depth only; adaptive, encoded, multilingual and ambiguous prompts can evade it. It is not a general-purpose classifier or a guarantee of refusal. Model-text accuracy and jailbreak resistance need independently reviewed adversarial evaluations. Production gates remain closed. No public hosting or external tool access is enabled.

The deployable demo defaults to no experimental generation. A private operator must explicitly opt in; source-only retrieval is available separately. This minimizes risk while the broader evaluation is incomplete.
