"""Live SSE contract tests for the offline runtime API. Stdlib only."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))

# Load api/server.py by path so src/api.py does not shadow the runtime package.
_SERVER_PATH = ROOT / "api" / "server.py"
_SPEC = importlib.util.spec_from_file_location("runtime_api_server", _SERVER_PATH)
_SERVER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SERVER)
make_server = _SERVER.make_server

STREAM_SCHEMA = json.loads((ROOT / "contracts" / "chat-stream.schema.json").read_text(encoding="utf-8"))
USAGE_SCHEMA = json.loads((ROOT / "contracts" / "usage.schema.json").read_text(encoding="utf-8"))
EVENT_DEFS = {
    "message.start": "start",
    "message.delta": "delta",
    "message.usage": "usage",
    "message.completed": "completed",
    "error": "error",
    "tool.status": "tool",
}


def parse_sse(payload):
    frames = []
    text = payload.decode("utf-8")
    for block in text.strip().split("\n\n"):
        if not block.strip():
            continue
        lines = block.splitlines()
        if len(lines) != 2 or not lines[0].startswith("event: ") or not lines[1].startswith("data: "):
            raise AssertionError("SSE frame must be event plus JSON data")
        frames.append({"event": lines[0][7:], "data": json.loads(lines[1][6:])})
    return frames


def _require_object(payload, spec, path):
    errors = []
    if not isinstance(payload, dict):
        return [path + " must be an object"]
    properties = spec.get("properties") or {}
    if spec.get("additionalProperties") is False:
        extra = sorted(set(payload) - set(properties))
        if extra:
            errors.append(path + " additional properties: " + ", ".join(extra))
    for field in spec.get("required") or ():
        if field not in payload:
            errors.append(path + " missing " + field)
    for field, value in payload.items():
        child = properties.get(field)
        if child is None:
            continue
        expected = child.get("type")
        if expected == "string" and not isinstance(value, str):
            errors.append(path + "." + field + " must be a string")
        elif expected == "boolean" and type(value) is not bool:
            errors.append(path + "." + field + " must be a boolean")
        elif expected == "integer" and type(value) is not int:
            errors.append(path + "." + field + " must be an integer")
        elif expected == "number" and type(value) not in (int, float):
            errors.append(path + "." + field + " must be a number")
        elif expected == "object":
            errors.extend(_require_object(value, child, path + "." + field))
        if "minimum" in child and isinstance(value, (int, float)) and value < child["minimum"]:
            errors.append(path + "." + field + " below minimum")
        if "maximum" in child and isinstance(value, (int, float)) and value > child["maximum"]:
            errors.append(path + "." + field + " above maximum")
    return errors


def validate_usage(payload):
    return _require_object(payload, USAGE_SCHEMA, "usage")


def validate_frame(frame):
    errors = []
    if not isinstance(frame, dict):
        return ["frame must be an object"]
    if set(frame) != {"event", "data"}:
        errors.append("frame must contain event and data only")
    event = frame.get("event")
    allowed = STREAM_SCHEMA["properties"]["event"]["enum"]
    if event not in allowed:
        errors.append("undeclared event")
        return errors
    def_name = EVENT_DEFS[event]
    spec = STREAM_SCHEMA["$defs"][def_name]
    data = frame.get("data")
    if event == "message.usage":
        errors.extend(_require_object(data, spec, "data"))
        if isinstance(data, dict) and "usage" in data:
            errors.extend(validate_usage(data["usage"]))
        return errors
    errors.extend(_require_object(data, spec, "data"))
    return errors


class ChatStreamContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = make_server(port=0)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.thread.join(timeout=3)
        cls.server.server_close()

    def _get(self, path):
        with urlopen(self.base + path, timeout=3) as response:
            return response.status, response.headers.get_content_type(), response.read()

    def _post_stream(self, payload):
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            self.base + "/v1/chat/stream",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(request, timeout=5) as response:
            return response.status, response.headers.get_content_type(), response.read()

    def _assert_frames(self, frames):
        self.assertTrue(frames)
        for frame in frames:
            with self.subTest(event=frame.get("event")):
                self.assertEqual(validate_frame(frame), [])

    def test_output_format_errors(self):
        for name, code in (("html", "unsupported_response_format"), (None, "invalid_response_format")):
            _, _, raw = self._post_stream({"messages": [{"role": "user", "content": "Hello"}], "response_format": name})
            frames = parse_sse(raw)
            self._assert_frames(frames)
            self.assertEqual([f["event"] for f in frames], ["error"])
            self.assertEqual(frames[0]["data"]["code"], code)
            self.assertFalse(frames[0]["data"]["retryable"])

    def test_text_across_deltas(self):
        from unittest.mock import patch
        from orchestrator.sse import start_event, delta_event, usage_event, completed_event

        def stream(request, rid, mid):
            yield start_event(rid, mid, "assistant", "model-one")
            for piece in ("# **He", "llo**  ", "世界\n", "  x"):
                yield delta_event(mid, piece)
            yield usage_event(mid, dict(prompt_tokens=1, completion_tokens=3, cached_tokens=0,
                                        retrieval_tokens=0, compression_ratio=1))
            yield completed_event(mid, "stop")

        with patch.object(self.server.api.runtime, "stream_sse", stream):
            for name, prefix in (("text", "Hello"), ("markdown", "# **Hello**")):
                _, _, raw = self._post_stream({"messages": [{"role": "user", "content": "Hello"}],
                                               "response_format": name})
                frames = parse_sse(raw)
                self._assert_frames(frames)
                self.assertEqual([f["event"] for f in frames][-2:], ["message.usage", "message.completed"])
                self.assertEqual("".join(f["data"].get("delta", "") for f in frames), prefix + "  世界\n  x")

    def test_healthz(self):
        status, content_type, body = self._get("/healthz")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "application/json")
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["status"], "ok")
        self.assertEqual(payload["mode"], "fake")

    def test_adapters_read_only_status(self):
        status, content_type, body = self._get("/v1/adapters")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "application/json")
        payload = json.loads(body.decode("utf-8"))
        self.assertEqual(payload["adapter_id"], "runtime-default")
        self.assertEqual(len(payload["checksum"]), 64)
        self.assertEqual(payload["approval_status"], "approved")
        self.assertTrue(payload["is_default"])
        before = payload["adapter_id"]
        _, _, again = self._get("/v1/adapters")
        self.assertEqual(json.loads(again.decode("utf-8"))["adapter_id"], before)

    def test_normal_stream_matches_contract(self):
        status, content_type, body = self._post_stream(
            {
                "messages": [{"role": "user", "content": "Explain a cache hit in one sentence."}],
                "model": "primary",
                "max_output_tokens": 16,
            }
        )
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/event-stream")
        frames = parse_sse(body)
        self._assert_frames(frames)
        events = [frame["event"] for frame in frames]
        self.assertEqual(events[0], "message.start")
        self.assertIn("message.delta", events)
        self.assertIn("message.usage", events)
        self.assertEqual(events[-1], "message.completed")
        self.assertNotIn("error", events)
        usage = next(frame["data"]["usage"] for frame in frames if frame["event"] == "message.usage")
        self.assertEqual(validate_usage(usage), [])

    def test_retrieval_stream_emits_tool_status(self):
        status, content_type, body = self._post_stream(
            {
                "messages": [{"role": "user", "content": "How is the hard context budget computed?"}],
                "retrieval": True,
                "max_output_tokens": 16,
            }
        )
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/event-stream")
        frames = parse_sse(body)
        self._assert_frames(frames)
        events = [frame["event"] for frame in frames]
        self.assertEqual(events[0], "message.start")
        self.assertIn("tool.status", events)
        tool = next(frame["data"] for frame in frames if frame["event"] == "tool.status")
        self.assertEqual(tool["name"], "retrieval")
        self.assertIn(tool["state"], {"started", "completed"})
        usage = next(frame["data"]["usage"] for frame in frames if frame["event"] == "message.usage")
        self.assertGreaterEqual(usage["retrieval_tokens"], 0)
        self.assertEqual(events[-1], "message.completed")

    def test_error_stream_matches_contract(self):
        status, content_type, body = self._post_stream({"model": "primary"})
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "text/event-stream")
        frames = parse_sse(body)
        self._assert_frames(frames)
        self.assertEqual(frames[-1]["event"], "error")
        self.assertEqual(frames[-1]["data"]["code"], "invalid_request")
        self.assertIs(frames[-1]["data"]["retryable"], False)

    def test_unknown_route_is_rejected(self):
        with self.assertRaises(HTTPError) as caught:
            urlopen(self.base + "/v1/unknown", timeout=3)
        self.assertEqual(caught.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
