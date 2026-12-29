"""Streaming route framing and whole-body deadline on temporary loopback sockets."""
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
SPEC = importlib.util.spec_from_file_location("framing_runtime_server", ROOT / "api/server.py")
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


class RecordingRuntime:
    backend = "fake"
    fake_mode = True

    def __init__(self):
        self.calls = 0
        self.errors = 0

    def note_request(self, error=False):
        self.errors += int(error)

    def stream_sse(self, *_args):
        self.calls += 1
        yield "event: test\ndata: {}\n\n"


class StreamRequestFramingTests(unittest.TestCase):
    def setUp(self):
        self.runtime = RecordingRuntime()
        self.server = server.make_server(runtime=self.runtime)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.body = json.dumps({"messages": [{"role": "user", "content": "synthetic"}]}).encode()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def raw_request(self, fields, body=None, *, half_close=False):
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2) as conn:
            self.send_headers(conn, fields)
            conn.sendall(self.body if body is None else body)
            if half_close:
                conn.shutdown(socket.SHUT_WR)
            data = bytearray()
            while True:
                part = conn.recv(4096)
                if not part:
                    break
                data.extend(part)
        return bytes(data)

    def send_headers(self, conn, fields):
        conn.sendall(("POST /v1/chat/stream HTTP/1.1\r\nHost: localhost\r\n"
                      "Content-Type: application/json\r\n" + fields + "\r\n").encode())

    def assert_rejected(self, raw, code=b"invalid_request"):
        self.assertIn(b"Connection: close", raw)
        self.assertIn(b"event: error", raw)
        self.assertIn(b'"code":"' + code + b'"', raw)
        self.assertNotIn(b"event: test", raw)
        self.assertEqual(self.runtime.calls, 0)

    def test_reject_ambiguous_framing_and_close_even_with_keepalive(self):
        valid_length = f"Content-Length: {len(self.body)}\r\n"
        for fields in (valid_length * 2, valid_length + "Content-Length: 1\r\n",
                       valid_length + "Transfer-Encoding: chunked\r\n",
                       valid_length + "Transfer-Encoding:\r\n", "", "Content-Length: +4\r\n",
                       "Content-Length: 0\r\n", "Content-Length: 32769\r\n",
                       "Content-Length: 12345678901\r\n"):
            with self.subTest(fields=fields):
                self.assert_rejected(self.raw_request(fields, body=b""))
        self.assertEqual(self.runtime.errors, 9)

    def test_ambiguous_framing_with_full_body_never_reaches_model(self):
        length = f"Content-Length: {len(self.body)}\r\n"
        for fields in (length * 2, length + "Transfer-Encoding: chunked\r\n"):
            with self.subTest(fields=fields):
                request = ("POST /v1/chat/stream HTTP/1.1\r\nHost: localhost\r\n"
                           "Content-Type: application/json\r\n" + fields + "\r\n").encode()
                with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2) as conn:
                    conn.sendall(request + self.body)
                    data = bytearray()
                    while True:
                        try:
                            part = conn.recv(4096)
                        except ConnectionResetError:
                            break
                        if not part:
                            break
                        data.extend(part)
                self.assertNotIn(b"event: test", data)
                self.assertEqual(self.runtime.calls, 0)
        self.assertEqual(self.runtime.errors, 2)

    def test_incomplete_body_cannot_reach_model(self):
        self.assert_rejected(self.raw_request(f"Content-Length: {len(self.body)+1}\r\n", half_close=True))
        self.assertEqual(self.runtime.errors, 1)

    def test_idle_body_deadline_recovers_health(self):
        with patch.object(server, "CHAT_BODY_SECONDS", .2):
            started = time.monotonic()
            self.assert_rejected(self.raw_request(f"Content-Length: {len(self.body)+1}\r\n"), b"timeout")
            self.assertLess(time.monotonic() - started, 1.5)
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=2)
        try:
            conn.request("GET", "/healthz")
            response = conn.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["mode"], "fake")
        finally:
            conn.close()

    def test_trickle_does_not_extend_deadline_and_valid_body_still_works(self):
        with patch.object(server, "CHAT_BODY_SECONDS", .25):
            with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=2) as conn:
                self.send_headers(conn, f"Content-Length: {len(self.body)}\r\n")
                for byte in self.body[:5]:
                    try:
                        conn.sendall(bytes([byte]))
                    except OSError:
                        break
                    time.sleep(.07)
                text = bytearray()
                while True:
                    try:
                        part = conn.recv(4096)
                    except ConnectionResetError:
                        break
                    if not part:
                        break
                    text.extend(part)
                self.assert_rejected(bytes(text), b"timeout")
        raw = self.raw_request(f"Content-Length: {len(self.body)}\r\nConnection: close\r\n")
        self.assertIn(b"event: test", raw)
        self.assertEqual(self.runtime.calls, 1)


if __name__ == "__main__":
    unittest.main()
