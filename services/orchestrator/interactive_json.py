"""Retag a complete, validated standalone JSON fence for a requested interactive response."""
import json
import re
import unicodedata

_FENCE = re.compile(
    r"(?:[ \t]*\r?\n)* {0,3}```(?P<language>json)[ \t]*\r?\n"
    r"(?P<body>[\s\S]*?)\r?\n {0,3}```[ \t]*(?:\r?\n[ \t]*)*", re.I
)
_UNSAFE = re.compile(
    r"[<>\[\]{}*_`~\\]|(?:[a-z][a-z0-9+.-]*://|(?:https?|mailto|javascript|data):|"
    r"www\.|\b[a-z0-9-]+\.[a-z]{2,}(?:\b|/))", re.I
)
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,23}")


def interactive_json_kind(req):
    return (req.get("interactive_format")
            if req.get("interactive_format") in {"choice", "flow"}
            and not (req.get("prefix") or req.get("sources") or req.get("snippets")
                     or req.get("visual_observation") or req.get("document_attachment")
                     or (req.get("plan") or {}).get("search")) else None)


def _plain(value, max_chars):
    return (isinstance(value, str) and bool(value.strip())
            and len(value.encode("utf-16-le", errors="surrogatepass")) // 2 <= max_chars
            and not _UNSAFE.search(value)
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
    if not isinstance(options, list) or not 2 <= len(options) <= 5 or not all(_plain(item, 120) for item in options):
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


def normalize_interactive_json(text, kind):
    if kind not in {"choice", "flow"} or not isinstance(text, str):
        return text
    limit = 2048 if kind == "choice" else 6144
    if len(text) > limit or len(text.encode("utf-16-le", errors="surrogatepass")) // 2 > limit:
        return text
    match = _FENCE.fullmatch(text)
    if match is None:
        return text
    try:
        value = json.loads(match["body"], object_pairs_hook=_object, parse_constant=_constant)
    except (ValueError, RecursionError):
        return text
    if not (_valid_choice(value) if kind == "choice" else _valid_flow(value)):
        return text
    start, end = match.span("language")
    label = "keye-" + kind
    if len(text.encode("utf-16-le", errors="surrogatepass")) // 2 + len(label) - (end - start) > limit:
        return text
    return text[:start] + label + text[end:]
