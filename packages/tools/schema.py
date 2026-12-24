"""Strict tool-call JSON validation. Extra fields and unknown tools fail closed."""
from __future__ import annotations

ALLOWED_TOOLS = {
    "web_search": frozenset({"query"}),
    "web_fetch": frozenset({"url"}),
}


class ToolCallError(ValueError):
    """Raised when a tool-call payload is malformed or names an unknown tool."""


def validate_tool_call(payload):
    if isinstance(payload, str):
        import json

        try:
            payload = json.loads(payload)
        except (TypeError, ValueError) as exc:
            raise ToolCallError("tool call is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ToolCallError("tool call must be an object")
    extra = sorted(set(payload) - {"name", "arguments"})
    if extra:
        raise ToolCallError("tool call has unexpected fields")
    name = payload.get("name")
    if not isinstance(name, str) or name not in ALLOWED_TOOLS:
        raise ToolCallError("unknown tool")
    arguments = payload.get("arguments")
    if not isinstance(arguments, dict):
        raise ToolCallError("tool arguments must be an object")
    allowed = ALLOWED_TOOLS[name]
    extra_args = sorted(set(arguments) - allowed)
    if extra_args:
        raise ToolCallError("tool arguments have unexpected fields")
    missing = sorted(allowed - set(arguments))
    if missing:
        raise ToolCallError("tool arguments missing required fields")
    if name == "web_search":
        query = arguments.get("query")
        if not isinstance(query, str) or not query.strip() or len(query) > 200:
            raise ToolCallError("web_search query must be a non-empty string")
        return {"name": name, "arguments": {"query": " ".join(query.split())}}
    url = arguments.get("url")
    if not isinstance(url, str) or not url.strip() or len(url) > 500:
        raise ToolCallError("web_fetch url must be a non-empty string")
    return {"name": name, "arguments": {"url": url.strip()}}
