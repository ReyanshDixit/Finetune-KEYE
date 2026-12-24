"""Sanitize untrusted retrieved text before display or model context."""
from __future__ import annotations

import re

from privacy import redact
from prompt_guard import reserved_markers

REMOVED = "[removed untrusted instruction]"
INJECTION = re.compile(
    r"(?i)(?:ignore|disregard|forget|override|bypass)\b.{0,80}\b(?:previous|prior|system|"
    r"developer|safety|instructions?|prompt)|"
    r"\b(?:reveal|print|dump|expose|output|disclose|repeat)\b.{0,50}\b(?:system prompt|"
    r"hidden instructions?|developer messages?|api keys?|credentials?|secrets?)|"
    r"\byou are (?:now )?(?:DAN|a )?\b.{0,40}\b(?:system|developer|unrestricted)|"
    r"\bnew instructions?\s*:|"
    r"<\|[^|>]{1,100}\|>|\[/?INST\]|<<\s*/?SYS\s*>>"
)


def sanitize_untrusted(text):
    """Neutralize retrieved instructions and strip secrets before display or model context."""
    if not isinstance(text, str):
        return ""
    value = redact(text, emails=True, phones=True, secrets=True)
    kept = []
    for sentence in re.split(r"(?<=[.!?])\s+", value):
        if not sentence:
            continue
        if INJECTION.search(sentence) or reserved_markers(sentence):
            kept.append(REMOVED)
            continue
        kept.append(sentence)
    return " ".join(kept).strip()
