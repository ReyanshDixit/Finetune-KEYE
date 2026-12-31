"""Native candidate generation constraints for narrowly classified requests."""
import re

from .answer_presentation import json_object_requested
from .interactive_json import interactive_json_kind

ROMAN_GUIDANCE = (
    "Write the requested Roman Hindi or natural Hindi-English (Hinglish) using Latin letters only, as explicitly "
    "requested. Do not use Devanagari or switch entirely to English."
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


def output_constraint(req):
    if (req.get("task") != "answer" or json_object_requested(req)
            or req.get("prefix") or req.get("sources") or req.get("snippets")
            or req.get("visual_observation") or req.get("document_attachment")
            or (req.get("plan") or {}).get("search")):
        return {}
    if req.get("native_flow") is True and interactive_json_kind(req) == "flow":
        return {"output_constraint": "flow"}
    if req.get("native_roman") is True and explicit_roman_prompt(req.get("raw_prompt")):
        return {"output_constraint": "roman"}
    return {}


def generation_fields(constraint):
    if constraint is None:
        return {}
    if constraint == "roman":
        return {"grammar": r"root ::= [A-Za-z] [ -~\n\t]*"}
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
