"""Bounded presentation hints for explicitly requested interactive responses."""
import re

_REQUEST = (
    r"^\s*(?:please\s+)?(?:(?:can|could|would)\s+you\s+)?(?:please\s+)?"
)
_DETERMINER = r"(?:(?:a|an|the|one)\s+)?"
_POLL = re.compile(
    _REQUEST
    + r"(?:offer|create|make|generate|present|show(?:\s+me)?|send(?:\s+me)?|give(?:\s+me)?|ask(?:\s+me)?)\s+"
    + _DETERMINER
    + r"(?:(?:simple|short|quick|single|interactive|clickable)\s+){0,4}poll\b",
    re.I,
)
_FLOW = re.compile(
    _REQUEST
    + r"(?:draw|render|create|make|generate|present|show(?:\s+me)?|give(?:\s+me)?)\s+"
    + _DETERMINER
    + r"(?:(?:simple|short|small|basic|interactive|visual|clear)\s+){0,4}flow\s*chart\b",
    re.I,
)
_HINGLISH_POLL = re.compile(
    r"^\s*(?:ek\s+)?(?:(?:interactive|clickable|simple)\s+)?poll\s+(?:banao|bhejo|dikhao)\b", re.I
)
_HINGLISH_FLOW = re.compile(
    r"^\s*(?:ek\s+)?(?:(?:simple|visual|basic)\s+)?flow\s*chart\s+(?:banao|dikhao)\b", re.I
)
_SOFTWARE_SUFFIX = re.compile(
    r"^\s+(?:application|app|component|widget|library|package|function|endpoint|api|server|code|"
    r"script|implementation|system|generator|renderer|editor|template|example|syntax)\b", re.I
)
_OTHER_FORMAT = re.compile(
    r"\b(?:in|as|using|with|via)\s+(?:(?:a|an|the|plain|raw)\s+)*"
    r"(?:mermaid|graphviz|plantuml|dot(?:\s+syntax)?|ascii|text|html|svg|javascript|typescript|python|"
    r"react|css|json|markdown table|code|pseudocode)\b|"
    r"\b(?:return|output|respond with|write)\s+(?:only\s+)?(?:a\s+)?"
    r"(?:json|code|html|xml|svg|plain text|mermaid)\b|"
    r"\b(?:don't|do not|without)\s+(?:make|include|show|use|render|create)\s+"
    r"(?:(?:an?|the|it|this|that)\s+)?(?:interactive|clickable|visual|poll|flow\s*chart)\b|"
    r"\b(?:not|non)[ -](?:interactive|clickable|visual)\b|\b(?:without|no)\s+(?:buttons|interactive controls)\b",
    re.I,
)
_MULTIPLE_ARTIFACTS = re.compile(
    r"\b(?:and|then|also)\s+(?:offer|create|draw|render|show|make|give|generate|present)\s+"
    r"(?:(?:a|an|the|me|one|another)\s+){0,3}(?:poll|flow\s*chart|code|program|script)\b", re.I
)

_OPTION_COUNT = re.compile(r"\b(\d{1,4}|zero|one|six|seven|eight|nine|ten|eleven|twelve)\s+(?:options?|choices?)\b", re.I)


def _poll_size_supported(prompt):
    for match in _OPTION_COUNT.finditer(prompt):
        value = match.group(1)
        if not value.isdecimal() or not 2 <= int(value) <= 5:
            return False
    return True


POLL_GUIDANCE = (
    "Response presentation: produce one complete Markdown fence labeled keye-choice, "
    'containing only JSON with keys "question" (plain text, at most 240 characters) and '
    '"options" (2 to 5 unique plain strings, at most 120 characters each). '
    "Use the requested question and options; no markup, links or answer reveal. Close the fence."
)
FLOW_GUIDANCE = (
    "Response presentation: produce one complete Markdown fence labeled keye-flow containing "
    'only JSON with keys "nodes" and "edges". Each of 2 to 12 nodes has exactly "id" '
    '(unique ASCII letter first, then letters, digits, _ or -, max 24 chars) and "label" '
    '(plain text, max 72 chars). Each of 1 to 24 edges has exactly "from" and "to" '
    '(valid different node ids), plus an optional "label" (plain text, max 30 chars). '
    "No repeated directed edges, links, markup or extra fields. Use the smallest graph that "
    "preserves the requested branches. Close the fence."
)


def response_format_guidance(prompt):
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 2000:
        return None
    if "```" in prompt or re.search(r"\bkeye-(?:choice|flow)\b", prompt, re.I):
        return None
    if _OTHER_FORMAT.search(prompt) or _MULTIPLE_ARTIFACTS.search(prompt):
        return None
    for pattern, guidance in (
        (_POLL, POLL_GUIDANCE), (_HINGLISH_POLL, POLL_GUIDANCE),
        (_FLOW, FLOW_GUIDANCE), (_HINGLISH_FLOW, FLOW_GUIDANCE),
    ):
        match = pattern.match(prompt)
        if match and not _SOFTWARE_SUFFIX.match(prompt[match.end():]):
            if guidance == POLL_GUIDANCE and not _poll_size_supported(prompt):
                return None
            return guidance
    return None
