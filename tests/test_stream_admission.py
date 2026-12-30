"""Loopback-only limits and recovery for the shared streaming inference runtime."""
import http.client
import importlib.util
import json
import socket
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("admission_runtime_server", ROOT / "api/server.py")
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


class BlockingRuntime:
    backend = "fake"

    def __init__(self):
        self.calls = 0
        self.errors = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self.fail = False

    def note_request(self, *, error=False):
        self.errors += int(error)

    def stream_sse(self, *_args):
        self.calls += 1
        self.entered.set()
        yield "event: test\ndata: {}\n\n"
        if not self.release.wait(3):
            raise RuntimeError("test timed out")
        if isinstance(self.fail, BaseException):
            raise self.fail
        if self.fail:
            raise RuntimeError("synthetic provider error")
        yield "event: done\ndata: {}\n\n"


class RecordingVision:
    def __init__(self):
        self.calls = 0

    def analyze(self, _payload):
        self.calls += 1
        return {"observation": "synthetic"}


class StreamAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.runtime = BlockingRuntime()
        self.vision = RecordingVision()
        with patch.object(server, "MAX_CONNECTIONS", 2):
            self.server = server.make_server(runtime=self.runtime, vision=self.vision)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.body = json.dumps({"messages": [{"role": "user", "content": "synthetic"}]})

    def tearDown(self):
        self.runtime.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def connect(self):
        slots = self.server.connection_slots
        self.assertTrue(slots.acquire(timeout=1.5), "previous connection handler did not release its slot")
        slots.release()
        return http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)

    def post(self, path="/v1/chat/stream", body=None):
        conn = self.connect()
        try:
            conn.request("POST", path, body=self.body if body is None else body,
                         headers={"Content-Type": "application/json", "Connection": "close"})
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def assert_health(self):
        conn = self.connect()
        try:
            conn.request("GET", "/healthz", headers={"Connection": "close"})
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["status"], "ok")
        finally:
            conn.close()

    def wait_for(self, predicate):
        deadline = time.monotonic() + 1.5
        while not predicate() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(predicate())

    def test_connection_cap_rejects_before_spawning_handler_and_recovers(self):
        cls = self.server.RequestHandlerClass
        setup = cls.setup
        started = []

        def tracked(handler):
            started.append(threading.get_ident())
            setup(handler)

        with patch.object(cls, "setup", tracked):
            sockets = [socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2)
                       for _ in range(2)]
            try:
                for conn in sockets:
                    conn.sendall(b"G")
                self.wait_for(lambda: len(started) == 2)
                for _ in range(4):
                    with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2) as extra:
                        response = bytearray()
                        while True:
                            part = extra.recv(1024)
                            if not part:
                                break
                            response.extend(part)
                        self.assertIn(b"HTTP/1.1 503", response)
                        self.assertIn(b"Retry-After: 1", response)
                self.assertEqual(len(started), 2)
            finally:
                for conn in sockets:
                    conn.close()
        slots = self.server.connection_slots

        def available():
            first = slots.acquire(blocking=False)
            second = first and slots.acquire(blocking=False)
            if second:
                slots.release()
            if first:
                slots.release()
            return second

        self.wait_for(available)
        self.assert_health()

    def test_header_trickle_and_idle_keepalive_have_absolute_deadline(self):
        with patch.object(server, "HEADER_SECONDS", .20):
            started = time.monotonic()
            with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2) as conn:
                conn.sendall(b"GET /healthz HTTP/1.1\r\nX-Trickle: ")
                for _ in range(5):
                    time.sleep(.06)
                    try:
                        conn.sendall(b"x")
                    except OSError:
                        break
                try:
                    self.assertEqual(conn.recv(1), b"")
                except ConnectionResetError:
                    pass
            self.assertLess(time.monotonic() - started, 1.0)
            conn = self.connect()
            try:
                conn.request("GET", "/healthz")
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                response.read()
                self.assertEqual(conn.sock.recv(1), b"")
            finally:
                conn.close()
        self.assert_health()

    def test_single_shared_inference_slot_rejects_chat_and_vision(self):
        self.runtime.release.clear()
        first = self.connect()
        try:
            first.request("POST", "/v1/chat/stream", body=self.body,
                          headers={"Content-Type": "application/json", "Connection": "close"})
            response = first.getresponse()
            self.assertEqual(response.status, 200)
            self.assertTrue(self.runtime.entered.wait(1))
            status, rejected = self.post()
            self.assertEqual(status, 200)
            self.assertIn(b'"code":"model_busy"', rejected)
            self.assertIn(b'"retryable":true', rejected)
            self.assertNotIn(b"event: test", rejected)
            status, rejected = self.post("/v1/vision/analyze", '{"image":"x","question":"y"}')
            self.assertEqual(status, 429)
            self.assertIn(b"busy", rejected)
            self.assertEqual(self.runtime.calls, 1)
            self.assertEqual(self.vision.calls, 0)
            self.assert_health()
            self.runtime.release.set()
            self.assertIn(b"event: done", response.read())
        finally:
            self.runtime.release.set()
            first.close()
        self.wait_for(lambda: not self.server.api.vision_admission.locked())
        self.assertIn(b"event: done", self.post()[1])
        self.assertEqual(self.runtime.calls, 2)

    def test_rate_limit_is_retriable_and_refills_without_provider_call(self):
        now = [7.0]
        self.server.api.request_bucket = server.RequestBucket(1, 2, lambda: now[0])
        for _ in range(2):
            self.assertIn(b"event: done", self.post()[1])
            self.wait_for(lambda: not self.server.api.inference_admission.locked())
        status, rejected = self.post()
        self.assertEqual(status, 200)
        self.assertIn(b'"code":"rate_limited"', rejected)
        self.assertIn(b'"retryable":true', rejected)
        self.assertEqual(self.post("/v1/vision/analyze", '{"image":"x","question":"y"}')[0], 429)
        self.assertEqual(self.runtime.calls, 2)
        self.assertEqual(self.vision.calls, 0)
        self.assertFalse(self.server.api.vision_admission.locked())
        self.assert_health()
        now[0] += 1.0
        self.assertIn(b"event: done", self.post()[1])
        self.assertEqual(self.runtime.calls, 3)

    def test_partial_vision_body_blocks_chat_then_releases_slot(self):
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2) as conn:
            conn.sendall((f"POST /v1/vision/analyze HTTP/1.1\r\nHost: 127.0.0.1:{self.server.server_port}\r\n"
                          "Content-Type: application/json\r\nContent-Length: 100\r\n\r\n{").encode())
            self.wait_for(lambda: self.server.api.inference_admission.locked())
            status, rejected = self.post()
            self.assertEqual(status, 200)
            self.assertIn(b'"code":"model_busy"', rejected)
            self.assertEqual(self.runtime.calls, 0)
            self.assertEqual(self.vision.calls, 0)
            conn.shutdown(socket.SHUT_WR)
            self.assertIn(b"400", conn.recv(1024).split(b"\r\n", 1)[0])
        self.wait_for(lambda: not self.server.api.inference_admission.locked())
        self.assertIn(b"event: done", self.post()[1])

    def test_provider_error_and_disconnect_release_slot(self):
        self.runtime.fail = True
        self.assertIn(b'"code":"provider_error"', self.post()[1])
        self.wait_for(lambda: not self.server.api.inference_admission.locked())
        self.runtime.fail = server.TimeoutExceeded("synthetic timeout")
        self.assertIn(b'"code":"timeout"', self.post()[1])
        self.wait_for(lambda: not self.server.api.inference_admission.locked())
        self.runtime.fail = False
        self.runtime.release.clear()
        self.runtime.entered.clear()
        original = self.server.RequestHandlerClass._write_chunk
        broken = threading.Event()
        write_count = [0]

        def write(handler, payload):
            write_count[0] += 1
            if write_count[0] == 2:
                broken.set()
                raise BrokenPipeError("synthetic disconnect")
            return original(handler, payload)

        with patch.object(self.server.RequestHandlerClass, "_write_chunk", write):
            first = self.connect()
            try:
                first.request("POST", "/v1/chat/stream", body=self.body,
                              headers={"Content-Type": "application/json"})
                first.getresponse()
                self.assertTrue(self.runtime.entered.wait(1))
                first.close()
                self.runtime.release.set()
                self.assertTrue(broken.wait(1))
                self.wait_for(lambda: not self.server.api.vision_admission.locked())
            finally:
                first.close()
        self.assertIn(b"event: done", self.post()[1])


if __name__ == "__main__":
    unittest.main()
