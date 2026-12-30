"""Non-executing diagnostics for captured KeyE Python responses."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import warnings

MAX_CAPTURE_BYTES = 2_000_000
MAX_SOURCE_BYTES = 64_000
MAX_EVENTS = 20_000
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)$")
PYTHON_LABELS = {"", "python", "py", "python3"}


CANONICAL_FIELDS = {
    "message.start": {"request_id": str, "message_id": str, "role": str, "model": str},
    "message.delta": {"message_id": str, "delta": str},
    "message.usage": {"message_id": str, "usage": dict},
    "message.completed": {"message_id": str, "finish_reason": str},
    "error": {"code": str, "message": str, "retryable": bool},
    "tool.status": {"name": str, "state": str},
}
TOKEN_FIELDS = {"prompt_tokens", "completion_tokens", "cached_tokens", "retrieval_tokens"}


def canonical_payload(kind, data):
    fields = CANONICAL_FIELDS.get(kind)
    if fields is None or data.keys() != fields.keys() or any(
        type(data[key]) is not expected for key, expected in fields.items()
    ):
        raise ValueError("invalid_canonical_payload")
    if kind == "message.usage":
        usage = data["usage"]
        if usage.keys() != TOKEN_FIELDS | {"compression_ratio"} or any(
            type(usage[key]) is not int or usage[key] < 0 for key in TOKEN_FIELDS
        ):
            raise ValueError("invalid_canonical_usage")
        ratio = usage["compression_ratio"]
        if type(ratio) not in (int, float) or not 0 <= ratio <= 1:
            raise ValueError("invalid_canonical_usage")


def capture_parts(capture):
    if isinstance(capture, dict):
        if ("events" in capture) == ("frames" in capture):
            raise ValueError("expected_one_capture_event_list")
        events = capture.get("events", capture.get("frames"))
    else:
        events = capture
    if not isinstance(events, list) or not 2 <= len(events) <= MAX_EVENTS:
        raise ValueError("invalid_event_count")
    message_id = None
    pieces = []
    finish = None
    layout = None
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("invalid_event")
        framed = "event" in event or "data" in event
        current_layout = "envelope" if framed else "flat_typed" if "type" in event else "legacy"
        if layout is not None and layout != current_layout:
            raise ValueError("mixed_event_layouts")
        layout = current_layout
        if framed:
            if (event.keys() != {"event", "data"} or not isinstance(event["event"], str)
                    or not isinstance(event["data"], dict) or "type" in event["data"]):
                raise ValueError("invalid_event_envelope")
            canonical_payload(event["event"], event["data"])
            event = {**event["data"], "type": event["event"]}
        choices = [
            key for key, field in (
                ("message.start", "request_id"), ("message.delta", "delta"),
                ("message.usage", "usage"), ("message.completed", "finish_reason"),
                ("error", "code"), ("tool.status", "state"),
            ) if field in event
        ]
        if len(choices) != 1 or ("type" in event and event["type"] != choices[0]):
            raise ValueError("ambiguous_or_conflicting_event")
        kind = choices[0]
        if finish is not None:
            raise ValueError("event_after_terminal")
        if kind == "message.start":
            if message_id is not None or not isinstance(event.get("message_id"), str) or not event["message_id"]:
                raise ValueError("invalid_start")
            message_id = event["message_id"]
        elif kind == "error":
            finish = "error"
        elif kind == "tool.status":
            if message_id is None:
                raise ValueError("missing_start")
        elif kind in ("message.delta", "message.usage", "message.completed"):
            if message_id is None or event.get("message_id") != message_id:
                raise ValueError("message_id_mismatch")
            if kind == "message.delta":
                if not isinstance(event.get("delta"), str):
                    raise ValueError("invalid_delta")
                pieces.append(event["delta"])
            elif kind == "message.usage" and not isinstance(event.get("usage"), dict):
                raise ValueError("invalid_usage")
            elif kind == "message.completed":
                finish = event.get("finish_reason")
                if not isinstance(finish, str) or finish not in {"stop", "length", "content_filter", "tool_calls", "error"}:
                    raise ValueError("unknown_finish_reason")
        else:
            raise ValueError("unknown_event")
    if message_id is None or finish is None:
        raise ValueError("missing_start_or_terminal")
    return "".join(pieces), finish


def extract_python(text):
    blocks = []
    opened = None
    saw_fence = False
    for line in text.splitlines():
        match = FENCE.fullmatch(line)
        if opened is None:
            if match:
                saw_fence = True
                marker, info = match.groups()
                opened = marker, info.strip().casefold(), []
        else:
            marker, label, lines = opened
            if match and match[1][0] == marker[0] and len(match[1]) >= len(marker) and not match[2].strip():
                if label in PYTHON_LABELS:
                    blocks.append("\n".join(lines))
                opened = None
            else:
                lines.append(line)
    if opened is not None:
        raise ValueError("unclosed_code_fence")
    if not saw_fence:
        return text
    if len(blocks) != 1:
        raise ValueError("expected_one_python_block")
    return blocks[0]


def dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = dotted(node.value)
        return f"{base}.{node.attr}" if base else ""
    return ""


def alias_map(tree):
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.asname:
                    aliases[item.asname] = item.name
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            for item in node.names:
                if item.name != "*":
                    aliases[item.asname or item.name] = f"{node.module}.{item.name}"
    return aliases


def network_flags(tree):
    aliases = alias_map(tree)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]

    def qualified(expr):
        name = dotted(expr)
        first, _, rest = name.partition(".")
        return aliases.get(first, first) + ("." + rest if rest else "")

    def enclosing(node, kinds):
        while node in parents:
            node = parents[node]
            if isinstance(node, kinds):
                return node
        return None

    flags = set()
    if not any(qualified(call.func) in {"os.getenv", "os.environ.get"} for call in calls) and not any(
        isinstance(node, ast.Subscript) and qualified(node.value) == "os.environ"
        for node in ast.walk(tree)
    ):
        flags.add("no_observed_environment_lookup")
    http_methods = {"get", "post", "put", "patch", "delete", "head", "options", "request"}
    direct_sync_calls = {
        "urllib.request.urlopen",
        *(f"{module}.{method}" for module in ("requests", "httpx") for method in http_methods),
    }
    for call in calls:
        if qualified(call.func) not in direct_sync_calls:
            continue
        scope = enclosing(call, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        if isinstance(scope, ast.AsyncFunctionDef):
            flags.add("direct_synchronous_http_call_in_async_function")
        if not any(kw.arg == "timeout" and isinstance(kw.value, ast.Constant)
                   and type(kw.value.value) in (int, float) and 0 < kw.value.value < float("inf")
                   for kw in call.keywords):
            flags.add("no_literal_positive_http_timeout")
        ancestor = enclosing(call, (ast.Try, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        if not isinstance(ancestor, ast.Try) or not ancestor.handlers:
            flags.add("no_observed_enclosing_http_exception_handler")
    return sorted(flags)


def diagnose(capture, max_lines=None, network=False, required_calls=()):
    result = {
        "classification": "static_diagnostic_not_execution_or_human_evidence",
        "executed": False,
        "status": "invalid_capture",
        "structural_failures": [],
        "review_flags": [],
    }
    try:
        text, finish = capture_parts(capture)
    except ValueError as exc:
        result["structural_failures"].append(str(exc))
        return result
    result["finish_reason"] = finish
    result["answer_sha256"] = hashlib.sha256(text.encode("utf-8", errors="surrogatepass")).hexdigest()
    if finish != "stop":
        result["structural_failures"].append("generation_did_not_stop_normally")
    try:
        if len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
            raise ValueError("answer_exceeds_static_budget")
        code = extract_python(text)
        if not code.strip():
            raise ValueError("empty_code")
        lines = len(code.splitlines())
        result["code_lines"] = lines
        if max_lines is not None and lines > max_lines:
            result["structural_failures"].append("code_line_limit_exceeded")
        tree = ast.parse(code, mode="exec")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            compile(tree, "<captured-code>", "exec", dont_inherit=True)
        if network:
            result["review_flags"].extend(network_flags(tree))
        observed = {dotted(node.func).rsplit(".", 1)[-1] for node in ast.walk(tree)
                    if isinstance(node, ast.Call)}
        if any(name not in observed for name in required_calls):
            result["review_flags"].append("one_or_more_requested_call_names_not_observed")
    except (SyntaxError, UnicodeError, ValueError, RecursionError, OverflowError) as exc:
        reason = str(exc) if type(exc) is ValueError and str(exc) in {
            "answer_exceeds_static_budget", "unclosed_code_fence", "expected_one_python_block", "empty_code"
        } else "invalid_python"
        result["structural_failures"].append(reason)
    result["status"] = ("structural_failure" if result["structural_failures"]
                        else "needs_review" if result["review_flags"]
                        else "complete_static_only")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--max-lines", type=int)
    parser.add_argument("--network-python", action="store_true")
    parser.add_argument("--require-call", action="append", default=[])
    args = parser.parse_args()
    if args.max_lines is not None and args.max_lines <= 0:
        parser.error("--max-lines must be positive")
    try:
        with args.capture.open("rb") as source:
            raw = source.read(MAX_CAPTURE_BYTES + 1)
        if len(raw) > MAX_CAPTURE_BYTES:
            raise ValueError("capture budget exceeded")
        capture = json.loads(raw)
    except (OSError, ValueError, RecursionError):
        print(json.dumps({"classification": "static_diagnostic_not_execution_or_human_evidence",
                          "executed": False, "status": "invalid_capture", "reason": "unreadable_or_oversize_capture"}))
        return 2
    result = diagnose(capture, args.max_lines, args.network_python, args.require_call)
    print(json.dumps(result, sort_keys=True))
    return 0 if result["status"] == "complete_static_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
