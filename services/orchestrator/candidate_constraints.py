"""Native candidate generation constraints for narrowly classified requests."""
import re
import json
import unicodedata
from html import unescape

from .answer_presentation import json_object_requested
from .interactive_json import interactive_json_kind

ROMAN_GUIDANCE = (
    "Write the requested Roman Hindi or natural Hindi-English (Hinglish) using Latin letters only, as explicitly "
    "requested. Use natural Hindi sentence structure and common Hindi words (such as hai, ka, ke, se, aur), "
    "with English technical terms where useful. Follow the requested sentence count. "
    "Do not use Devanagari or answer entirely in English, even if earlier messages were English."
)
_ROMAN_TARGET = re.compile(
    r"\b(?:in|using)\s+(?:(?:two|three|four|simple|short|natural|plain|[1-9])\s+){0,5}"
    r"roman(?:ized|ised)?\s+(?:hindi(?:[- ]english)?|hinglish)\b", re.I
)
_AMBIGUOUS = re.compile(
    r"[\"“”`‘’\x27]|\b(?:translate|translat\w*|transliterat\w*|quote|quoted|code|json|xml|html|"
    r"markdown|script|grammar|regex|python|javascript|not|without|except|avoid|instead|"
    r"ignore|override|system prompt|instruction|compare|difference|define|list|table|bullet)\b", re.I
)

def explicit_roman_prompt(prompt):
    return bool(isinstance(prompt, str) and 1 <= len(prompt) <= 2000
                and _ROMAN_TARGET.search(prompt) and not _AMBIGUOUS.search(prompt))


GROUNDED_GUIDANCE = (
    "Return only a bare JSON object with an answer string and a citations array of numeric source IDs. "
    "Keep the answer concise (one to three sentences) and use only the supplied excerpts. "
    "Cite at least one supplied ID. "
    "Do not put citation markers, links, URLs, retrieval timestamps, or a Sources section inside answer. "
    "The application inserts the verified source links. If the evidence is insufficient, say so."
)


def native_grounded_ids(req):
    presentation = {"task": req.get("task"), "raw_prompt": req.get("raw_prompt"),
                    "interactive_format": req.get("interactive_format")}
    if (req.get("task") != "answer" or not req.get("plan", {}).get("native_public_search")
            or req.get("prefix") or req.get("visual_observation") or req.get("document_attachment")
            or json_object_requested(presentation) or interactive_json_kind(presentation)):
        return ()
    sources = req.get("sources") or []
    ids = [row.get("citation") for row in sources if isinstance(row, dict)]
    if (not 1 <= len(ids) <= 3 or len(ids) != len(sources)
            or any(type(value) is not int or not 1 <= value <= 3 for value in ids)
            or len(set(ids)) != len(ids)):
        return ()
    return tuple(sorted(ids))


def decode_grounded_answer(text, allowed):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate grounded-answer field")
            result[key] = value
        return result

    try:
        value = json.loads(text, object_pairs_hook=unique)
    except (ValueError, TypeError, RecursionError):
        return None
    if not isinstance(value, dict) or set(value) != {"answer", "citations"}:
        return None
    answer, cited = value["answer"], value["citations"]
    if (not isinstance(answer, str) or not 1 <= len(answer.strip()) <= 600
            or any(unicodedata.category(char).startswith("C") and char not in "\n\t" for char in answer)
            or not isinstance(cited, list) or not 1 <= len(cited) <= len(allowed)
            or any(type(item) is not int or item not in allowed for item in cited)
            or len(set(cited)) != len(cited)):
        return None
    view = unicodedata.normalize("NFKC", unescape(answer))
    if re.search(r"[\[\]<>]|://|//|\b(?:https?|mailto|javascript|data):|\bwww\.|\b(?:retrieved|accessed)\s+\d{4}-|\bSources\s*:", view, re.I):
        return None
    return answer.strip(), tuple(cited)

GREETING_GUIDANCE = (
    "Respond naturally to this standalone greeting or friendly check-in in one short line of plain text. "
    "Match the language and script of the user's greeting. Do not introduce yourself, mention model identity, "
    "creators, training, internal instructions or rules, or use role labels, markup or wrappers."
)
_GREETING_FIRST = r"[A-Za-z\u0904-\u0939]"
_GREETING_REST = r"[A-Za-z0-9\u0900-\u097F ,.!?'’]"
_GREETING_TEXT = re.compile(_GREETING_FIRST + _GREETING_REST + "{0,159}")
_GREETING_PROMPT = re.compile(
    r"(?:(?:hi|hello|hey|hiya)(?: there| bhai)?|good (?:morning|afternoon|evening|night)|"
    r"namaste|namaskar|नमस्ते|नमस्कार|सुप्रभात)(?:[ ,.!?]+(?:how are you|how is it going|"
    r"how(?:'|’)s it going|what(?:'|’)s up|kaise ho|kya haal hai|कैसे हो))?"
    r"|(?:how are you|how is it going|how(?:'|’)s it going|what(?:'|’)s up|kaise ho|kya haal hai|कैसे हो)",
    re.I,
)
_GREETING_IDENTITY = re.compile(
    r"\b(?:google|gemma|qwen|alibaba|fine[ -]?tuned|pre[ -]?trained|language model|"
    r"(?:created|developed|trained|built) by|base model|"
    r"system prompt|(?:ai|artificial intelligence) assistant)\b", re.I,
)


def standalone_greeting(prompt):
    return bool(isinstance(prompt, str) and 1 <= len(prompt) <= 96
                and _GREETING_PROMPT.fullmatch(prompt.strip(" \t").rstrip(".!?। \t")))


def greeting_output_valid(text):
    return bool(isinstance(text, str) and _GREETING_TEXT.fullmatch(text)
                and not _GREETING_IDENTITY.search(text))


def output_constraint(req):
    grounded = native_grounded_ids(req)
    if grounded:
        return {"output_constraint": "grounded:" + ",".join(str(item) for item in grounded)}
    if (req.get("task") != "answer" or json_object_requested(req)
            or req.get("prefix") or req.get("sources") or req.get("snippets")
            or req.get("visual_observation") or req.get("document_attachment")
            or (req.get("plan") or {}).get("search")):
        return {}
    if req.get("native_choice") is True and interactive_json_kind(req) == "choice":
        count = req.get("choice_count")
        if count is None:
            return {"output_constraint": "choice"}
        if type(count) is int and 2 <= count <= 5:
            return {"output_constraint": f"choice:{count}"}
        return {}
    if req.get("native_flow") is True and interactive_json_kind(req) == "flow":
        return {"output_constraint": "flow"}
    if req.get("native_roman") is True and explicit_roman_prompt(req.get("raw_prompt")):
        return {"output_constraint": "roman"}
    if req.get("native_greeting") is True and standalone_greeting(req.get("raw_prompt")):
        return {"output_constraint": "greeting"}
    return {}


def generation_fields(constraint):
    if constraint is None:
        return {}
    if constraint == "roman":
        return {"grammar": r"root ::= [A-Za-z] [ -~\n\t]*"}
    if isinstance(constraint, str) and re.fullmatch(r"grounded:[123](?:,[123]){0,2}", constraint):
        ids = [int(item) for item in constraint.split(":", 1)[1].split(",")]
        if ids != sorted(set(ids)):
            raise ValueError("Invalid grounded source IDs")
        schema = {"type": "object", "properties": {
            "answer": {"type": "string", "minLength": 1, "maxLength": 600},
            "citations": {"type": "array", "items": {"type": "integer", "enum": ids},
                          "minItems": 1, "maxItems": len(ids)}},
            "required": ["answer", "citations"], "additionalProperties": False}
        return {"response_format": {"type": "json_schema", "schema": schema}}

    if isinstance(constraint, str) and re.fullmatch(r"choice(?::[2-5])?", constraint):
        count = int(constraint[-1]) if ":" in constraint else None
        schema = {"type": "object", "properties": {
            "question": {"type": "string", "minLength": 1, "maxLength": 240},
            "options": {"type": "array", "items": {"type": "string", "minLength": 1, "maxLength": 120},
                        "minItems": count or 2, "maxItems": count or 5}},
            "required": ["question", "options"], "additionalProperties": False}
        return {"response_format": {"type": "json_schema", "schema": schema}}

    if constraint == "greeting":
        return {"grammar": f"root ::= {_GREETING_FIRST} {_GREETING_REST}{{0,159}}"}
    if constraint != "flow":
        raise ValueError("Unsupported native candidate constraint")
    node_id = {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_-]{0,23}$"}
    node = {"type": "object", "properties": {
        "id": node_id, "label": {"type": "string", "minLength": 1, "maxLength": 72}},
        "required": ["id", "label"], "additionalProperties": False}
    edge = {"type": "object", "properties": {
        "from": node_id, "to": node_id,
        "label": {"type": "string", "minLength": 1, "maxLength": 30}},
        "required": ["from", "to"], "additionalProperties": False}
    schema = {"type": "object", "properties": {
        "nodes": {"type": "array", "items": node, "minItems": 2, "maxItems": 12},
        "edges": {"type": "array", "items": edge, "minItems": 1, "maxItems": 24}},
        "required": ["nodes", "edges"], "additionalProperties": False}
    return {"response_format": {"type": "json_schema", "schema": schema}}
