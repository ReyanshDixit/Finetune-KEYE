"""Deterministic stdlib token and sentence helpers."""
from __future__ import annotations

import re

_TOKEN = re.compile(r"\S+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def count_tokens(text):
    if text is None:
        return 0
    if not isinstance(text, str):
        raise TypeError("token text must be a string")
    if not text.strip():
        return 0
    return len(_TOKEN.findall(text))


def split_sentences(text):
    """Split on sentence terminators. Unterminated text is one sentence."""
    if text is None:
        return []
    if not isinstance(text, str):
        raise TypeError("sentence text must be a string")
    stripped = text.strip()
    if not stripped:
        return []
    return [part.strip() for part in _SENTENCE_SPLIT.split(stripped) if part.strip()]


def join_sentences(sentences):
    return " ".join(sentence.strip() for sentence in sentences if sentence and sentence.strip())


def sentence_aligned(source, assembled):
    """True when every assembled sentence appears intact in the source."""
    if not assembled or not assembled.strip():
        return True
    source_sentences = set(split_sentences(source))
    if not source_sentences:
        return assembled.strip() == (source or "").strip()
    return all(sentence in source_sentences for sentence in split_sentences(assembled))
