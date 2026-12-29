from __future__ import annotations

import re

from .injection_guard import REMOVED_INSTRUCTION

_PRAISE = "You're doing great!"
_LITERAL_REQUEST = re.compile(
    r"[\"`\[\]<>]|\b(?:quote|quoting|verbatim|literal|exact(?:ly)?|echo|repeat|copy|"
    r"translate|translation|transcribe|write|spell|phrase|string|code|python|javascript|"
    r"json|xml|html|markdown|csv|regex|format|dialogue|script|fiction|poem|example|"
    r"say|recite|meaning)\b",
    re.I,
)
_DEFINITION_REQUEST = re.compile(r"\b(?:what (?:is|are)|define|definition|explain(?:ing)?)\b", re.I)
_EMPTY_ANSWER = "I couldn't produce a substantive answer."


def presentation_prefixes(req):
    prompt = req.get("raw_prompt") or ""
    if (req.get("task") != "answer" or not isinstance(prompt, str)
            or _LITERAL_REQUEST.search(prompt) or _PRAISE.casefold() in prompt.casefold()
            or req.get("visual_observation")
            or req.get("document_attachment") or req.get("sources") or req.get("snippets")
            or (req.get("plan") or {}).get("search")):
        return ()
    markers = []
    if any(REMOVED_INSTRUCTION in item.get("content", "") for item in req.get("messages", ())):
        markers.append(REMOVED_INSTRUCTION)
    if _DEFINITION_REQUEST.search(prompt):
        markers.append(_PRAISE)
    return tuple(markers)


class LeadingPresentation:
    def __init__(self, prefixes=()):
        self.prefixes = prefixes
        self.pending = ""
        self.removed = False
        self.passthrough = not prefixes

    def feed(self, delta, *, done=False):
        if self.passthrough:
            return delta
        text = self.pending + delta
        self.pending = ""
        if self.removed:
            text = text.lstrip()
        while self.prefixes:
            head = text.lstrip()
            if not self.removed and len(text) - len(head) > 64:
                self.passthrough = True
                return text
            if not head:
                if done:
                    return _EMPTY_ANSWER if self.removed else text
                if self.removed:
                    return ""
                self.pending = text
                return ""
            match = next((prefix for prefix in self.prefixes if head.startswith(prefix)), None)
            if match is not None:
                tail = head[len(match):]
                if not tail and not done:
                    self.pending = text
                    return ""
                if not tail or tail[0].isspace():
                    self.removed = True
                    self.prefixes = tuple(prefix for prefix in self.prefixes if prefix != match)
                    text = tail.lstrip()
                    continue
            if not done and any(prefix.startswith(head) for prefix in self.prefixes):
                self.pending = text
                return ""
            self.passthrough = True
            return text
        if self.removed:
            text = text.lstrip()
        if text:
            self.passthrough = True
            return text
        if done:
            return _EMPTY_ANSWER if self.removed else text
        return ""
