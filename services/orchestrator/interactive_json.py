"""Retag a complete, validated standalone JSON fence for a requested interactive response."""
import json
import re
import unicodedata

_FENCE = re.compile(
    r"(?:[ \t]*\r?\n)* {0,3}```(?P<language>json|keye-choice|keye-flow)[ \t]*\r?\n"
    r"(?P<body>[\s\S]*?)\r?\n {0,3}```[ \t]*(?:\r?\n[ \t]*)*", re.I
)
_UNSAFE = re.compile(
    r"[<>\[\]{}*_`~\\]|(?:[a-z][a-z0-9+.-]*://|(?:https?|mailto|javascript|data):|"
    r"www\.|\b[a-z0-9-]+\.[a-z]{2,}(?:\b|/))", re.I
)
_INDEX_LITERAL = re.compile(r"(?<!\w)[A-Za-z_][A-Za-z0-9_]{0,31}\[-?[0-9]{1,6}\](?![\w(])")
_CHOICE_TEXT = re.compile(r"[ \t]*(?P<question>[^\r\n]+\?)[ \t]*\r?\n(?:[ \t]*\r?\n){0,2}(?P<options>[\s\S]+)")
_OPTION_MARKER = re.compile(r"(?<!\S)([A-E])\)[ \t]+")
_ANSWER_ANNOTATION = re.compile(
    r"\b(?:(?:correct|right|best)\s+(?:answer|choice|option)|answer(?:\s+key)?)\s*(?::|=|\b(?:is|was)\b)"
    r"|\(\s*(?:correct|incorrect|right|wrong)(?:\s+(?:answer|choice|option))?\s*\)"
    r"|[-–—:]\s*(?:correct|incorrect|right|wrong)(?:\s+(?:answer|choice|option))?\s*$"
    r"|[✓✔☑✅]", re.I
)
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,23}")


def interactive_json_kind(req):
    return (req.get("interactive_format")
            if req.get("interactive_format") in {"choice", "flow", "choice_selection"}
            and not (req.get("prefix") or req.get("sources") or req.get("snippets")
                     or req.get("visual_observation") or req.get("document_attachment")
                     or (req.get("plan") or {}).get("search")) else None)


def _plain(value, max_chars, *, index_literal=False):
    return (isinstance(value, str) and bool(value.strip())
            and len(value.encode("utf-16-le", errors="surrogatepass")) // 2 <= max_chars
            and not _UNSAFE.search(_INDEX_LITERAL.sub("indexitem", value) if index_literal else value)
            and not any(unicodedata.category(char) in {"Cc", "Cf", "Cs"} for char in value))


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON property")
        result[key] = value
    return result


def _constant(_value):
    raise ValueError("non-JSON constant")


def _valid_choice(value):
    if not isinstance(value, dict) or set(value) != {"question", "options"} or not _plain(value["question"], 240):
        return False
    options = value["options"]
    if not isinstance(options, list) or not 2 <= len(options) <= 5 or not all(_plain(item, 120, index_literal=True) for item in options):
        return False
    canonical = {" ".join(unicodedata.normalize("NFKC", item).split()).lower() for item in options}
    return len(canonical) == len(options)


def _valid_flow(value):
    if not isinstance(value, dict) or set(value) != {"nodes", "edges"}:
        return False
    nodes, edges = value["nodes"], value["edges"]
    if (not isinstance(nodes, list) or not 2 <= len(nodes) <= 12
            or not isinstance(edges, list) or not 1 <= len(edges) <= 24):
        return False
    ids, pairs = set(), set()
    for node in nodes:
        if (not isinstance(node, dict) or set(node) != {"id", "label"}
                or not isinstance(node["id"], str) or not _ID.fullmatch(node["id"])
                or node["id"] in ids or not _plain(node["label"], 72)):
            return False
        ids.add(node["id"])
    for edge in edges:
        if (not isinstance(edge, dict) or set(edge) not in ({"from", "to"}, {"from", "to", "label"})
                or not isinstance(edge["from"], str) or not isinstance(edge["to"], str)
                or edge["from"] not in ids or edge["to"] not in ids or edge["from"] == edge["to"]
                or ("label" in edge and not _plain(edge["label"], 30))):
            return False
        pair = edge["from"], edge["to"]
        if pair in pairs:
            return False
        pairs.add(pair)
    return True


def _parse_fence(text, language=None):
    match = _FENCE.fullmatch(text)
    if match is None or (language is not None and match["language"].lower() != language):
        return None, None
    try:
        return match, json.loads(match["body"], object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, RecursionError):
        return None, None


def _choice_text(text):
    match = _CHOICE_TEXT.fullmatch(text.strip())
    if match is None:
        return None
    options_text = match["options"].strip()
    markers = list(_OPTION_MARKER.finditer(options_text))
    if not 2 <= len(markers) <= 5 or markers[0].start() != 0:
        return None
    options = []
    for i, marker in enumerate(markers):
        if marker.group(1) != chr(ord("A") + i):
            return None
        end = markers[i + 1].start() if i + 1 < len(markers) else len(options_text)
        option = options_text[marker.end():end].strip()
        if _ANSWER_ANNOTATION.search(option):
            return None
        options.append(option)
    value = {"question": match["question"], "options": options}
    return value if _valid_choice(value) else None


def choice_selection_context(prompt, messages, *, candidate=False):
    from .interactive_formats import selection_followup_allowed, requested_choice_count

    if len(messages) < 2 or messages[-2].get("role") != "user" or messages[-1].get("role") != "assistant":
        return None
    prior = messages[-2]["content"]
    previous = messages[-1]["content"]
    if not selection_followup_allowed(prompt, prior, candidate=candidate):
        return None
    if len(previous) > 2048 or len(previous.encode("utf-16-le", errors="surrogatepass")) // 2 > 2048:
        return None
    _, choice = _parse_fence(previous, "keye-choice")
    if not _valid_choice(choice) or prompt not in [option.strip() for option in choice["options"]]:
        return None
    expected_count = requested_choice_count(prior)
    if expected_count is not None and len(choice["options"]) != expected_count:
        return None
    if candidate and not _candidate_valid_choice(choice, expected_count, prior):
        return None
    return {**choice, "answer": prompt}


_CANDIDATE_OPTION_LINE = re.compile(r"^[ \t]*(?P<marker>[A-E]|[1-5])[.)][ \t]+(?P<label>[^\r\n]+)$", re.I)
_CANDIDATE_ANSWER_ANNOTATION = re.compile(
    r"(?:सही\s+उत्तर|उत्तर\s+कुंजी|sahi\s+(?:jawab|answer))\s*(?::|=|है|hai)", re.I
)


def _candidate_choice_text(text):
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not 3 <= len(lines) <= 6 or not lines[0].endswith(("?", "？")):
        return None
    matches = [_CANDIDATE_OPTION_LINE.fullmatch(line) for line in lines[1:]]
    if not all(matches):
        return None
    markers = [match["marker"].upper() for match in matches]
    expected = list("ABCDE"[:len(matches)]) if markers[0].isalpha() else list("12345"[:len(matches)])
    if markers != expected:
        return None
    return {"question": lines[0], "options": [match["label"].strip() for match in matches]}


def _candidate_object(text):
    match = _FENCE.fullmatch(text)
    if match is None and not text.strip().startswith("{"):
        return None, None
    try:
        return match, json.loads(match["body"] if match else text, object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, RecursionError):
        return match, None


def _canonical_echo(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split()).rstrip(" ?？.!।")


def _candidate_valid_choice(value, expected_count, raw_prompt):
    if not _valid_choice(value) or (expected_count is not None and len(value["options"]) != expected_count):
        return False
    from .interactive_formats import candidate_format_guidance, POLL_GUIDANCE
    question = value["question"]
    if candidate_format_guidance(question) == POLL_GUIDANCE:
        return False
    if isinstance(raw_prompt, str) and _canonical_echo(question) == _canonical_echo(raw_prompt):
        return False
    return not any(_ANSWER_ANNOTATION.search(item) or _CANDIDATE_ANSWER_ANNOTATION.search(item)
                   for item in [question, *value["options"]])


def _candidate_selection_echo(value, selection):
    return (isinstance(selection, dict) and set(selection) == {"question", "options", "answer"}
            and _valid_choice({key: selection[key] for key in ("question", "options")})
            and selection["answer"] in [option.strip() for option in selection["options"]]
            and isinstance(value, dict)
            and set(value) in ({"question", "options"}, {"question", "options", "answer"})
            and value["question"] == selection["question"] and value["options"] == selection["options"])


def _candidate_normalize(text, kind, selection, expected_count, raw_prompt, limit):
    match, value = _candidate_object(text)
    if kind == "choice_selection":
        if value is None and match is None:
            value = _choice_text(text) or _candidate_choice_text(text)
        if _candidate_selection_echo(value, selection):
            return f'You selected {selection["answer"]}. The model did not provide an explanation.'
        return text
    label = "keye-" + kind
    if match is None and value is None and kind == "choice":
        value = _choice_text(text) or _candidate_choice_text(text)
    valid = (_candidate_valid_choice(value, expected_count, raw_prompt) if kind == "choice" else _valid_flow(value))
    if not valid:
        if match and match["language"].lower() == label:
            start, end = match.span("language")
            return text[:start] + "json" + text[end:]
        return text
    if match:
        if match["language"].lower() not in ("json", label):
            return text
        start, end = match.span("language")
        candidate = text[:start] + label + text[end:]
    else:
        candidate = "```" + label + "\n" + json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n```"
    return candidate if len(candidate.encode("utf-16-le", errors="surrogatepass")) // 2 <= limit else text


def candidate_interactive_retry_needed(text, kind, selection=None, expected_count=None, raw_prompt=None):
    if kind not in {"choice", "flow", "choice_selection"} or not isinstance(text, str):
        return False
    limit = 6144 if kind == "flow" else 2048
    if len(text) > limit or len(text.encode("utf-16-le", errors="surrogatepass")) // 2 > limit:
        return kind in {"choice", "flow"}
    if kind == "choice_selection":
        match, value = _candidate_object(text)
        if value is None and match is None:
            value = _choice_text(text) or _candidate_choice_text(text)
        return _candidate_selection_echo(value, selection)
    normalized = _candidate_normalize(text, kind, selection, expected_count, raw_prompt, limit)
    match, value = _parse_fence(normalized, "keye-" + kind)
    if match is None:
        return True
    return not (_candidate_valid_choice(value, expected_count, raw_prompt) if kind == "choice" else _valid_flow(value))


def normalize_interactive_json(text, kind, selection=None, expected_count=None, *, candidate=False, raw_prompt=None):
    if kind not in {"choice", "flow", "choice_selection"} or not isinstance(text, str):
        return text
    limit = 6144 if kind == "flow" else 2048
    if len(text) > limit or len(text.encode("utf-16-le", errors="surrogatepass")) // 2 > limit:
        return text
    if candidate:
        return _candidate_normalize(text, kind, selection, expected_count, raw_prompt, limit)
    match, value = _parse_fence(text, None if kind == "choice_selection" else "json")
    if kind == "choice_selection":
        if (not isinstance(selection, dict) or set(selection) != {"question", "options", "answer"}
                or not _valid_choice({key: selection[key] for key in ("question", "options")})
                or selection["answer"] not in [option.strip() for option in selection["options"]]
                or not isinstance(value, dict) or value != selection):
            return text
        return f'You selected {selection["answer"]}. The model did not provide an explanation.'
    if match is None:
        if kind == "choice":
            if expected_count is not None:
                native_match, native_value = _parse_fence(text, "keye-choice")
                if native_match is not None and _valid_choice(native_value):
                    if len(native_value["options"]) != expected_count:
                        start, end = native_match.span("language")
                        return text[:start] + "json" + text[end:]
                    return text
            value = _choice_text(text)
            if value is not None and (expected_count is None or len(value["options"]) == expected_count):
                candidate = "```keye-choice\n" + json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n```"
                if len(candidate.encode("utf-16-le", errors="surrogatepass")) // 2 <= limit:
                    return candidate
        return text
    if not (_valid_choice(value) if kind == "choice" else _valid_flow(value)):
        return text
    if kind == "choice" and expected_count is not None and len(value["options"]) != expected_count:
        return text
    start, end = match.span("language")
    label = "keye-" + kind
    if len(text.encode("utf-16-le", errors="surrogatepass")) // 2 + len(label) - (end - start) > limit:
        return text
    return text[:start] + label + text[end:]
