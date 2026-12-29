# Opt-in local visual observation in text chat

The text chat bridge accepts a user-supplied, unverified textual observation from local vision. It does not accept or process images, video frames, embeddings or base64 in the text model. It does not prove that the submitted observation is accurate or genuinely came from a vision model.

Enable explicitly with `KEYE_VISUAL_CHAT=1` on the existing pinned KEYE V1 local text runtime (`python3 -m api.keye_chat`). `/healthz` reports `visual_chat_enabled` as a configuration capability, not a live model readiness check. The bridge remains disabled by default and is unavailable in ordinary fake mode or on an unpinned or external model. `vision_frames_enabled` separately reflects whether the configured local vision instance permits the explicitly enabled Qwen frame analysis route.

The client must explicitly attach the observation and submit the question. It must not auto-submit vision output, put private raw observations into saved chat history, or silently reattach an observation on a later turn. The generated answer may contain details from the observation just as an ordinary answer may contain user-provided details; if the user has chosen to save chat history, that answer follows the existing history preference. The server does not store an observation record or an attachment identifier and has no cross-turn observation state.

```json
{
  "messages": [{"role": "user", "content": "What does this observation describe?"}],
  "retrieval": {
    "visual_observation": {
      "kind": "unverified_visual_observation",
      "text": "A synthetic green triangle is visible.",
      "verified": false
    }
  }
}
```

The attachment is accepted only on a local same-origin HTTP request, with exact fields and a nonempty valid text value of at most 2,048 UTF-8 bytes. Obvious image-data URIs, long contiguous base64-like strings, invalid Unicode/control characters and mixed retrieval fields are rejected. The bridge disables web search for that attached turn; a query requiring current web evidence fails closed under the existing unavailable-search behavior. The observation remains in a fixed local untrusted-evidence wrapper, with instructions neutralized and delimiting tags escaped. The canonical system prompt and user turn remain pinned; if the full observation cannot fit, the request fails rather than silently truncating or dropping it. No citation URL, retrieval timestamp, or verified-source claim is created. The model response is buffered by the existing URL-membership guard with an empty source allowlist; the response is prefixed with an unverified-observation caveat. This is not a general proof of factuality or a guarantee against all non-URL hallucinations.

The attached turn bypasses query/snippet embedding and response caches, and skips model-based history summarization. The approved live backend is restricted to the exact existing pinned `keye-v1-tuned:latest` digest and `http://127.0.0.1:11434`; each visual generation checks the model inventory and show response before its chat request and again before completion. Remote model flags and fingerprint drift fail closed. Redirects are disabled for this visual transport scope and ordinary backend behavior remains unchanged. A local daemon itself is a trusted boundary; these checks cannot prove that a deliberately compromised daemon behaves honestly.

## Verification

I ran one actual synthetic text-context smoke request on the existing pinned KEYE V1 model after checking local tag identity and that no other model was loaded. The observation was fictional text, not an image. Temporary loopback listener, `KEYE_VISUAL_CHAT=1`, web provider disabled, maximum 48 output tokens, pinned `keye_v3.md` system prompt. The endpoint returned HTTP 200 and SSE `message.start`, nine deltas, usage, and `message.completed` with `finish_reason: stop` in 3.972 seconds. The actual answer was: “Based only on an unverified local visual observation. The unverified observation describes a green triangle.” There was one text-model call and five loopback requests (tags and show before and after, and chat), no web tool events, zero sources, unchanged embedding and response cache statistics. The temporary HTTP listener was stopped afterward. This is only a single supplied-text bridge smoke; it is not live image recognition, an embedding test, human evaluation or a latency benchmark.

Ten focused tests use synthetic payloads, isolated localhost redirect checks, mocked provider transport and explicitly mocked fake-runtime gates. They cover payload shape, base64 and mixed fields, disabled/remote backend refusal, no caching or web query, untrusted fence and budget handling, local-origin boundary and health, pre/post fingerprint checks, no redirected request, and buffered rejection of drifted output. Full unit discovery ran 615 tests (612 passed, three skipped), exit 0; evaluation suite 104/104, exit 0. Source compilation, diff and protected-path checks passed. The release gate returned exit 1 with the same seven blocked checks. No threshold, default model, provider default, canonical API contract or promotion evidence changed. The production decision remains NO-GO.

Rollback: unset `KEYE_VISUAL_CHAT` (bridge off) or revert the scoped commit; no model or data migration. Browser attachment integration, independent human review, real-image result quality and full release verification are separate work.
