"""Extractive, sentence-aligned retrieval compression."""
from __future__ import annotations

from .tokens import count_tokens, join_sentences, split_sentences


def compression_ratio(compressed_retrieval_tokens, raw_retrieval_tokens):
    if type(compressed_retrieval_tokens) is not int or type(raw_retrieval_tokens) is not int:
        raise TypeError("token counts must be integers")
    if compressed_retrieval_tokens < 0 or raw_retrieval_tokens < 0:
        raise ValueError("token counts must be non-negative")
    if raw_retrieval_tokens == 0:
        return 1.0
    ratio = compressed_retrieval_tokens / raw_retrieval_tokens
    if ratio > 1.0:
        return 1.0
    return ratio


def _sentence_score(sentence, query_tokens):
    if not query_tokens:
        return 0
    words = {token.lower() for token in sentence.split()}
    return sum(1 for token in query_tokens if token in words)


def compress_text(text, max_tokens, query=""):
    """Keep whole sentences until max_tokens. Never cut a sentence."""
    if type(max_tokens) is not int or max_tokens < 0:
        raise ValueError("max_tokens must be a non-negative integer")
    raw_tokens = count_tokens(text)
    if raw_tokens <= max_tokens:
        return text.strip() if isinstance(text, str) else "", raw_tokens, False
    sentences = split_sentences(text)
    if not sentences:
        return "", 0, True
    query_tokens = [token.lower() for token in (query or "").split() if token]
    ranked = sorted(
        enumerate(sentences),
        key=lambda item: (-_sentence_score(item[1], query_tokens), item[0]),
    )
    chosen = []
    used = 0
    for index, sentence in ranked:
        size = count_tokens(sentence)
        if size == 0:
            continue
        if used + size <= max_tokens:
            chosen.append((index, sentence))
            used += size
    chosen.sort(key=lambda item: item[0])
    compressed = join_sentences(sentence for _, sentence in chosen)
    return compressed, count_tokens(compressed), True


def compress_retrieval(snippets, retrieval_token_cap, query=""):
    """Compress snippets extractively under an explicit retrieval token cap.

    Returns (compressed_snippets, raw_tokens, compressed_tokens, ratio, changed).
    """
    if type(retrieval_token_cap) is not int or retrieval_token_cap < 0:
        raise ValueError("retrieval_token_cap must be a non-negative integer")
    raw_tokens = 0
    normalized = []
    for snippet in snippets or ():
        if isinstance(snippet, str):
            text = snippet
            snippet_id = None
            score = 0.0
        elif isinstance(snippet, dict):
            text = snippet.get("text", "")
            snippet_id = snippet.get("id")
            score = float(snippet.get("score", 0.0) or 0.0)
        else:
            raise TypeError("snippet must be a string or mapping")
        if not isinstance(text, str):
            raise TypeError("snippet text must be a string")
        raw_tokens += count_tokens(text)
        normalized.append({"id": snippet_id, "text": text, "score": score})

    if raw_tokens == 0:
        return [], 0, 0, 1.0, False

    remaining = retrieval_token_cap
    compressed = []
    changed = False
    ordered = sorted(
        enumerate(normalized),
        key=lambda item: (-item[1]["score"], item[0]),
    )
    selected = []
    for index, snippet in ordered:
        if remaining <= 0:
            changed = True
            continue
        text, used, did_compress = compress_text(snippet["text"], remaining, query=query)
        if did_compress or used < count_tokens(snippet["text"]):
            changed = True
        if used == 0:
            changed = True
            continue
        selected.append((index, {"id": snippet["id"], "text": text, "score": snippet["score"]}))
        remaining -= used
    selected.sort(key=lambda item: item[0])
    compressed = [item[1] for item in selected]
    compressed_tokens = sum(count_tokens(item["text"]) for item in compressed)
    return (
        compressed,
        raw_tokens,
        compressed_tokens,
        compression_ratio(compressed_tokens, raw_tokens),
        changed,
    )
