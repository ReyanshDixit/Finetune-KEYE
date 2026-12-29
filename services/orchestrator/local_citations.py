from __future__ import annotations

import re

_MARKER = "sources:"
_MARKER_RE = re.compile(_MARKER, re.I | re.ASCII)
_CITATION = re.compile(r"(?<!\w)sources:\s*[\s\S]*?https?://[^\s<>]+[\s\S]*?\(\s*retrieved\b", re.I)
_LITERAL = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~|`[^`\r\n]*`|\"[^\"\r\n]*\"|“[^”\r\n]*”|(?<!\w)'[^'\r\n]*'(?!\w)|‘[^’\r\n]*’")
_LITERAL_REQUEST = re.compile(r"\b(?:quote|repeat|echo|copy|verbatim|literal|example|format|code|json|markdown|xml|html|csv|regex)\b", re.I)


def unsupported_retrieval_claim(text, req):
    if req.get("sources") or not isinstance(text, str):
        return False
    prompt = req.get("raw_prompt") or ""
    if _LITERAL_REQUEST.search(prompt) and _CITATION.search(prompt) and text.strip() in prompt:
        return False
    literal_spans = [match.span() for match in _LITERAL.finditer(text)]
    for claim in _CITATION.finditer(text):
        closing = text.find(")", claim.end())
        claim_end = closing + 1 if closing != -1 else len(text)
        if not any(start <= claim.start() and claim_end <= end for start, end in literal_spans):
            return True
    return False


def cited_history(req):
    prompt = req.get("raw_prompt") or ""
    if req.get("sources") or _LITERAL_REQUEST.search(prompt):
        return False
    return any(item.get("role") == "assistant" and unsupported_retrieval_claim(item.get("content", ""), {})
               for item in req.get("messages", ()))


class LocalCitationTail:
    def __init__(self, enabled):
        self.enabled = enabled
        self.pending = ""
        self.holding = False
        self.previous = ""

    def _emit(self, text):
        if text:
            self.previous = text[-1]
        return text

    def _boundary(self, text, offset):
        before = text[offset - 1] if offset else self.previous
        return not (before.isalnum() or before == "_")

    def feed(self, delta, *, done=False):
        if not self.enabled:
            return delta
        text = self.pending + delta
        self.pending = ""
        if self.holding:
            self.pending = text
            return ""
        for match in _MARKER_RE.finditer(text):
            start = match.start()
            if self._boundary(text, start):
                self.pending = text[start:]
                self.holding = True
                return self._emit(text[:start])
        if not done:
            for size in range(min(len(text), len(_MARKER) - 1), 0, -1):
                if self._boundary(text, len(text) - size) and _MARKER.startswith(text[-size:].lower()):
                    self.pending = text[-size:]
                    return self._emit(text[:-size])
        return self._emit(text)

    def take_tail(self):
        text, self.pending = self.pending, ""
        return text
