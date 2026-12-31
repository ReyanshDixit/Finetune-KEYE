import http.client
import importlib.util
import json
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("refinement_server", ROOT / "api/server.py")
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)
from orchestrator.sse import start_event, delta_event, usage_event, completed_event, error_event


class FixtureRuntime:
    backend = "ollama"
    fake_mode = False
    mode = "ok"

    def note_request(self, **kwargs):
        pass

    def stream_sse(self, request, request_id, message_id):
        yield start_event(request_id, message_id, "assistant", "model-one")
        yield delta_event(message_id, "synthetic private answer")
        if self.mode == "failure":
            yield error_event("provider_error", "failed", True)
            return
        if self.mode != "missing_usage":
            yield usage_event(message_id, {"prompt_tokens": 12, "completion_tokens": 3})
        yield completed_event(message_id, "length" if self.mode == "truncated" else "stop")


class RefinementApiTests(unittest.TestCase):
    def setUp(self):
        self.runtime = FixtureRuntime()
        self.recorder = Mock()
        self.server = server.make_server(runtime=self.runtime, refinement=self.recorder)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self.close)
        self.origin = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(2)

    def post(self, headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request("POST", "/v1/chat/stream",
                         json.dumps({"messages": [{"role": "user", "content": "synthetic private prompt"}]}),
                         {"Content-Type": "application/json", "Connection": "close", **headers})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            return response.read()
        finally:
            conn.close()

    def test_consent_required_and_metadata_only(self):
        self.post({"Origin": self.origin})
        self.recorder.observe.assert_not_called()
        self.assertIn(b"message.completed", self.post({"Origin": self.origin, "X-KeyE-Refinement-Consent": "1"}))
        self.recorder.observe.assert_called_once()
        args, kwargs = self.recorder.observe.call_args
        self.assertEqual(len(args), 1)
        UUID(args[0])
        self.assertEqual(set(kwargs), {"consent", "latency_seconds", "context_tokens"})
        self.assertIs(kwargs["consent"], True)
        self.assertEqual(kwargs["context_tokens"], 12)
        self.assertGreaterEqual(kwargs["latency_seconds"], 0)
        self.assertNotIn("synthetic", str(self.recorder.observe.call_args))

    def test_reject_cross_origin_and_forwarded(self):
        for extra in ({}, {"Origin": "https://other.example"},
                      {"Origin": self.origin, "X-Forwarded-For": "203.0.113.2"}):
            self.post({"X-KeyE-Refinement-Consent": "1", **extra})
        self.recorder.observe.assert_not_called()

    def test_errors_missing_usage_and_truncation_not_observed(self):
        for mode in ("failure", "missing_usage", "truncated"):
            self.runtime.mode = mode
            self.post({"Origin": self.origin, "X-KeyE-Refinement-Consent": "1"})
        self.recorder.observe.assert_not_called()

    def test_fake_backend_never_observed(self):
        self.runtime.backend = "fake"
        self.post({"Origin": self.origin, "X-KeyE-Refinement-Consent": "1"})
        self.runtime.backend = "ollama"
        self.runtime.fake_mode = True
        self.post({"Origin": self.origin, "X-KeyE-Refinement-Consent": "1"})
        self.recorder.observe.assert_not_called()

    def test_recorder_failure_does_not_corrupt_chat(self):
        self.recorder.observe.side_effect = RuntimeError("private internal failure")
        body = self.post({"Origin": self.origin, "X-KeyE-Refinement-Consent": "1"})
        self.assertIn(b"message.completed", body)
        self.assertNotIn(b"private internal failure", body)
        self.assertEqual(self.server.api.refinement_failures, 1)


if __name__ == "__main__":
    unittest.main()
