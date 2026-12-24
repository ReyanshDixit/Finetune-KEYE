"""Contract tests using the existing pinned jsonschema dependency."""
import copy
import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from mock_sse import FIXTURES, make_server

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = ROOT / "contracts" / "chat-stream.schema.json"
USAGE = ROOT / "contracts" / "usage.schema.json"
SCHEMA = json.loads(CONTRACT.read_text(encoding="utf-8"))


def frames(payload):
    result = []
    for block in payload.decode("utf-8").strip().split("\n\n"):
        lines = block.splitlines()
        if len(lines) != 2 or not lines[0].startswith("event: ") or not lines[1].startswith("data: "):
            raise ValueError("fixture must have one event line and one JSON data line")
        result.append({"event": lines[0][7:], "data": json.loads(lines[1][6:])})
    return result


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.validator = Draft202012Validator(SCHEMA)
        self.success = frames((FIXTURES / "chat-success.sse").read_bytes())
        self.error = frames((FIXTURES / "chat-error.sse").read_bytes())

    def test_schema_is_valid(self):
        Draft202012Validator.check_schema(SCHEMA)
        self.assertEqual(SCHEMA["$defs"]["usage"]["properties"]["usage"], {"$ref": "usage.schema.json"})

    def test_non_usage_fixture_frames(self):
        for frame in self.success + self.error:
            if frame["event"] != "message.usage":
                with self.subTest(event=frame["event"]):
                    self.validator.validate(frame)
        self.assertEqual(self.success[0]["event"], "message.start")
        self.assertEqual(self.success[-1]["event"], "message.completed")
        self.assertEqual(self.error[-1]["event"], "error")

    def test_missing_and_unknown_fields_rejected(self):
        for frame in self.success + self.error:
            if frame["event"] == "message.usage":
                continue
            for key in frame["data"]:
                malformed = copy.deepcopy(frame)
                del malformed["data"][key]
                with self.subTest(event=frame["event"], missing=key):
                    self.assertFalse(self.validator.is_valid(malformed))
            malformed = copy.deepcopy(frame)
            malformed["data"]["undeclared"] = "no"
            self.assertFalse(self.validator.is_valid(malformed))
        self.assertFalse(self.validator.is_valid({"event": "unknown", "data": {}}))
        self.assertFalse(self.validator.is_valid({"event": "message.delta", "data": {"message_id": "x", "delta": 1}}))
        self.assertFalse(self.validator.is_valid({"event": "error", "data": {"code": "x", "message": "x", "retryable": "true"}}))

    def test_usage_resolves_real_sibling_contract(self):
        self.assertTrue(USAGE.is_file(), "BLOCKED: Ray's usage.schema.json must be merged")
        usage_schema = json.loads(USAGE.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(usage_schema)
        registry = Registry().with_resource("usage.schema.json", Resource.from_contents(usage_schema))
        validator = Draft202012Validator(SCHEMA, registry=registry)
        frame = next(f for f in self.success if f["event"] == "message.usage")
        validator.validate(frame)
        malformed = copy.deepcopy(frame)
        malformed["data"]["usage"]["prompt_tokens"] = -1
        self.assertFalse(validator.is_valid(malformed))


class MockTransportTests(unittest.TestCase):
    def test_fixture_server_bytes_and_unknown_route(self):
        with make_server() as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base = f"http://127.0.0.1:{server.server_port}"
                for route, name in (("/success", "chat-success.sse"), ("/error", "chat-error.sse")):
                    with urlopen(base + route, timeout=3) as response:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(response.headers.get_content_type(), "text/event-stream")
                        payload = response.read()
                        self.assertEqual(payload, (FIXTURES / name).read_bytes())
                        self.assertGreaterEqual(len(frames(payload)), 3)
                with self.assertRaises(HTTPError) as caught:
                    urlopen(base + "/unknown", timeout=3)
                self.assertEqual(caught.exception.code, 404)
            finally:
                server.shutdown()
                thread.join(timeout=3)


if __name__ == "__main__":
    unittest.main()
