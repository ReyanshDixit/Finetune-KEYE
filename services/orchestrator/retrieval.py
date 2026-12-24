"""Offline retrieval corpus. Snippets are local, extractive, and untrusted."""
from __future__ import annotations

from .paths import PACKAGES  # noqa: F401
from context.tokens import count_tokens

LOCAL_CORPUS = (
    {
        "id": "runtime-budget",
        "text": "The hard context budget equals the model window minus max output tokens minus a safety margin. Retrieved snippets are compressed extractively before they enter the prompt.",
    },
    {
        "id": "runtime-cache",
        "text": "The prefix cache is keyed by the system prompt hash. The response cache is keyed by the normalized request, model, adapter, and assembled context hash.",
    },
    {
        "id": "runtime-adapter",
        "text": "Adapters load only after checksum verification. A checksum mismatch rejects the adapter and never changes the runtime default.",
    },
    {
        "id": "runtime-stream",
        "text": "The streaming API emits contracted server-sent events for start, delta, usage, completion, and error. Retrieval work emits a tool status event.",
    },
)


def _score(query, text):
    query_tokens = {token.lower() for token in (query or "").split() if token}
    if not query_tokens:
        return 0.0
    text_tokens = {token.lower() for token in text.split() if token}
    if not text_tokens:
        return 0.0
    return len(query_tokens & text_tokens) / float(len(query_tokens))


def retrieve_snippets(query, caches=None, top_k=4):
    """Return ranked local snippets. Uses the embedding cache when provided."""
    ranked = []
    for item in LOCAL_CORPUS:
        cached = caches.embedding.get(item["text"]) if caches is not None else None
        if cached is None:
            score = _score(query, item["text"])
            payload = {
                "id": item["id"],
                "text": item["text"],
                "score": score,
                "tokens": count_tokens(item["text"]),
            }
            if caches is not None:
                caches.embedding.set(item["text"], payload)
        else:
            payload = dict(cached)
            payload["score"] = _score(query, item["text"])
        ranked.append(payload)
    ranked.sort(key=lambda item: (-item["score"], item["id"]))
    return [
        {"id": item["id"], "text": item["text"], "score": item["score"]}
        for item in ranked[: max(0, int(top_k))]
    ]
