"""Deterministic extractive selection for an opt-in web evidence path."""
from __future__ import annotations

import re

from context.tokens import split_sentences
from .injection_guard import REMOVED_INSTRUCTION, neutralize_untrusted

_STOP = frozenset("a an and are as at be by can do does for from how i in is it me of on or please that the this to was what when where which who why will with you".split())


def _terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold())) - _STOP


def select_sources(sources, query):
    words = _terms(query)
    candidates = []
    for source_index, source in enumerate(sources):
        if not isinstance(source, dict) or not isinstance(source.get("excerpt"), str):
            raise ValueError("compact retrieval requires source excerpts")
        cleaned = neutralize_untrusted(source["excerpt"])
        for sentence_index, sentence in enumerate(split_sentences(cleaned)):
            if REMOVED_INSTRUCTION in sentence or not sentence.endswith((".", "!", "?")):
                continue
            score = len(words & _terms(sentence))
            if score:
                candidates.append((-score, source_index, sentence_index, sentence))
    seen = set()
    chosen = []
    for _, source_index, sentence_index, sentence in sorted(candidates):
        key = " ".join(sentence.casefold().split())
        if key in seen:
            continue
        seen.add(key)
        chosen.append((source_index, sentence_index, sentence))
        if len(chosen) == 3:
            break
    selected = {}
    for source_index, _, sentence in sorted(chosen):
        selected.setdefault(source_index, []).append(sentence)
    return [dict(sources[index], excerpt=" ".join(sentences))
            for index, sentences in selected.items()]
