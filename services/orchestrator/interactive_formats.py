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
_QUIZ = re.compile(
    _REQUEST
    + r"(?:quiz\s+me\s+with|test\s+me\s+with|ask\s+me|give\s+me|show\s+me|create|generate|present)\s+"
    + _DETERMINER
    + r"(?:(?:short|quick|single|interactive|clickable)\s+){0,4}(?:multiple[- ]choice|mcq)\s+question\b",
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
    r"\b(?:return|output|respond with|write|provide|give(?:\s+me)?)\s+"
    r"(?:(?:only|a|an|valid|raw|plain|fenced)\s+){0,5}(?:json|code|html|xml|svg|plain text|mermaid)\b|"
    r"\b(?:json|code|html|xml|svg|plain text|mermaid)\s+only\b|"
    r"\b(?:don't|do not|without)\s+(?:make|include|show|use|render|create)\s+"
    r"(?:(?:an?|the|it|this|that)\s+)?(?:interactive|clickable|visual|poll|flow\s*chart)\b|"
    r"\b(?:not|non)[ -](?:interactive|clickable|visual)\b|\b(?:without|no)\s+(?:buttons|interactive controls)\b",
    re.I,
)
_MULTIPLE_ARTIFACTS = re.compile(
    r"\b(?:and|then|also)\s+(?:offer|create|draw|render|show|make|give|generate|present)\s+"
    r"(?:(?:a|an|the|me|one|another)\s+){0,3}(?:poll|flow\s*chart|code|program|script)\b", re.I
)

_COUNT_WORDS = (
    r"zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|"
    r"ninety|hundreds?|thousands?|millions?|billions?|trillions?|quadrillions?|quintillions?|"
    r"dozens?|couple|half|googol|lakh|lac|crore"
)
_COUNT_ATOM = rf"(?:[+-]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:e[+-]?\d+)?|(?:{_COUNT_WORDS})\b)"
_COUNT_SEPARATOR = r"(?:\s+(?:and|or|to|through)\s+|\s*[-–—/]\s*|\s+)"
_COUNT_RUN = re.compile(
    rf"(?<!\w)(?:(?P<relation>more than|less than|fewer than|at least|at most|over|under|up to)\s+)?"
    rf"(?P<count>{_COUNT_ATOM}(?:{_COUNT_SEPARATOR}{_COUNT_ATOM})*)", re.I
)
_COUNT_TARGET = re.compile(
    r"\s+(?:(?:different|distinct|unique|possible|answer|response|learning|multiple-choice)\s+){0,2}"
    r"(?:options?|choices?)\b", re.I
)
_SUPPORTED_COUNTS = {"two", "three", "four", "five", "2", "3", "4", "5"}


def requested_choice_count(prompt):
    counts = {"two": 2, "three": 3, "four": 4, "five": 5, "2": 2, "3": 3, "4": 4, "5": 5}
    requested = {counts[match.group("count").casefold()] for match in _COUNT_RUN.finditer(prompt)
                 if _COUNT_TARGET.match(prompt, match.end()) and not match.group("relation")
                 and match.group("count").casefold() in counts}
    return next(iter(requested)) if len(requested) == 1 else (0 if requested else None)


def _poll_size_supported(prompt):
    for match in _COUNT_RUN.finditer(prompt):
        if not _COUNT_TARGET.match(prompt, match.end()):
            continue
        value = match.group("count").casefold()
        if match.group("relation") or value not in _SUPPORTED_COUNTS:
            return False
    return True


_POLL_ANSWER_REQUEST = re.compile(
    r"\b(?:show|reveal|give|provide|include|explain|identify|state|display|mark|indicate|"
    r"highlight|tell(?:\s+me)?)\s+(?:(?:me|us|the|a|an|which|what)\s+){0,4}"
    r"(?:(?:correct|right|best)\s+(?:answers?|options?|choices?)|answer key|answers?)\b|"
    r"\b(?:with|plus)\s+(?:(?:the|an?)\s+)?(?:answer key|"
    r"(?:explanation|rationale)\s+(?:of|for)\s+(?:the\s+)?(?:correct|right)\s+"
    r"(?:answers?|choices?|options?))\b",
    re.I,
)
_NEGATIVE_REQUEST = re.compile(r"\b(?:do not|don['’]t|never|not|without)\s+$", re.I)
_SELECTION_CONDITION = re.compile(
    r"\b(?:after|once|when)\s+(?:(?:i|we|the user)\s+(?:have\s+)?(?:choose|chose|select|selected|answer|answered)|"
    r"(?:my|the)\s+(?:selection|answer))\b", re.I
)


def _poll_answer_requested(prompt):
    for match in _POLL_ANSWER_REQUEST.finditer(prompt):
        preceding = prompt[max(0, match.start() - 120):match.start()]
        following = prompt[match.end():match.end() + 120]
        if not _NEGATIVE_REQUEST.search(preceding) and not _SELECTION_CONDITION.search(preceding + following):
            return True
    return False


POLL_GUIDANCE = (
    "Response presentation: produce one complete Markdown fence labeled keye-choice, "
    'containing only JSON with keys "question" (plain text, at most 240 characters) and '
    '"options" (2 to 5 unique plain strings, at most 120 characters each). '
    "Use the requested question and options; no markup, links or answer reveal. Close the fence."
)
POLL_SELECTION_GUIDANCE = (
    "The preceding interactive question has been answered. Respond to the selected option in natural "
    "prose. For a quiz, explain whether it is correct and why; for a preference poll, continue helpfully. "
    "Do not reconstruct the poll or return JSON."
)
FLOW_GUIDANCE = (
    "Response presentation: produce one complete Markdown fence labeled keye-flow containing "
    'only JSON with keys "nodes" and "edges". Each of 2 to 12 nodes has exactly "id" '
    '(unique ASCII letter first, then letters, digits, _ or -, max 24 chars) and "label" '
    '(plain text, max 72 chars). Each of 1 to 24 edges has exactly "from" and "to" '
    '(valid different node ids), plus an optional "label" (plain text, max 30 chars). '
    "No repeated directed edges, links, markup or extra fields. Use the smallest graph that "
    "preserves the requested branches. For conditions, use a decision node and label mutually exclusive "
    "branches; never chain mutually exclusive outcomes. Close the fence."
)


def response_format_guidance(prompt):
    if not isinstance(prompt, str) or not 1 <= len(prompt) <= 2000:
        return None
    if "```" in prompt or re.search(r"\bkeye-(?:choice|flow)\b", prompt, re.I):
        return None
    if _OTHER_FORMAT.search(prompt) or _MULTIPLE_ARTIFACTS.search(prompt):
        return None
    for pattern, guidance in (
        (_POLL, POLL_GUIDANCE), (_QUIZ, POLL_GUIDANCE), (_HINGLISH_POLL, POLL_GUIDANCE),
        (_FLOW, FLOW_GUIDANCE), (_HINGLISH_FLOW, FLOW_GUIDANCE),
    ):
        match = pattern.match(prompt)
        if match and not _SOFTWARE_SUFFIX.match(prompt[match.end():]):
            if guidance == POLL_GUIDANCE and (not _poll_size_supported(prompt) or _poll_answer_requested(prompt)):
                return None
            return guidance
    return None


_NATIVE_FENCE_REQUEST = re.compile(r"\breturn\s+only\s+(?:a\s+)?fenced\s+(keye-choice|keye-flow)\s+JSON\s+object\b", re.I)


def candidate_format_guidance(prompt):
    guidance = response_format_guidance(prompt)
    if guidance is not None or not isinstance(prompt, str) or not 1 <= len(prompt) <= 2000:
        return guidance
    matches = list(_NATIVE_FENCE_REQUEST.finditer(prompt))
    if len(matches) != 1:
        return None
    match = matches[0]
    preceding = prompt[:match.start()].rstrip()
    if preceding and preceding[-1] not in ".!?;":
        return None
    requested = POLL_GUIDANCE if match.group(1).casefold() == "keye-choice" else FLOW_GUIDANCE
    remaining = prompt[:match.start()] + prompt[match.end():]
    if re.search(r"\b(?:raw|plain|unfenced|non-interactive)\s+JSON\b|\b(?:without|no)\s+(?:a\s+)?(?:fence|code block)\b", remaining, re.I):
        return None
    return requested if response_format_guidance(remaining) == requested else None


def selection_followup_allowed(prompt, prior, *, candidate=False):
    if not (isinstance(prior, str) and 1 <= len(prior) <= 2000 and isinstance(prompt, str)):
        return False
    guidance = candidate_format_guidance if candidate else response_format_guidance
    if guidance(prompt) is not None or _OTHER_FORMAT.search(prompt):
        return False
    if guidance(prior) == POLL_GUIDANCE:
        return True
    if _OTHER_FORMAT.search(prior) or _MULTIPLE_ARTIFACTS.search(prior):
        return False
    return bool(
        re.search(r"\bkeye-choice\b", prior, re.I)
        and re.match(_REQUEST + r"(?:quiz\s+me|test\s+me)\b", prior, re.I)
        and not _poll_answer_requested(prior)
        and _poll_size_supported(prior)
    )
