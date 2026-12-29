"""Progressive SSE flush and client-disconnect handling for POST /v1/chat/stream."""
from __future__ import annotations

import http.client
import importlib.util
import json
import socket
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "packages"))
sys.path.insert(0, str(ROOT / "services"))

_SERVER_PATH = ROOT / "api" / "server.py"
_SPEC = importlib.util.spec_from_file_location("runtime_api_server_sse", _SERVER_PATH)
_SERVER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SERVER)
make_server = _SERVER.make_server

from orchestrator.sse import completed_event, delta_event, start_event, usage_event


def _decode_chunked(buffer):
    payload = bytearray()
    offset = 0
    while offset < len(buffer):
        newline = buffer.find(b"\r\n", offset)
        if newline < 0:
            break
        size_line = buffer[offset:newline].split(b";", 1)[0]
        try:
            size = int(size_line, 16)
        except ValueError:
            break
        offset = newline + 2
        if size == 0:
            break
        if offset + size > len(buffer):
            payload.extend(buffer[offset:])
            break
        payload.extend(buffer[offset : offset + size])
        offset += size
        if buffer[offset : offset + 2] == b"\r\n":
            offset += 2
        else:
            break
    return bytes(payload)


class GatedRuntime:
    fake_mode = True
    backend = "fake"

    def __init__(self):
        self.release = threading.Event()
        self.started = threading.Event()
        self.second_yielded = threading.Event()
        self.completed = threading.Event()
        self.closed = threading.Event()

    def note_request(self, error=False, cache_hit=False):
        return

    def stream_sse(self, request, request_id, message_id):
        try:
            yield start_event(request_id, message_id, "assistant", "model-one")
            self.started.set()
            self.release.wait(5)
            yield delta_event(message_id, "later chunk")
            self.second_yielded.set()
            yield usage_event(
                message_id,
                {
                    "prompt_tokens": 4,
                    "completion_tokens": 2,
                    "cached_tokens": 0,
                    "retrieval_tokens": 0,
                    "compression_ratio": 1.0,
                },
            )
            yield completed_event(message_id, "stop")
            self.completed.set()
        finally:
            self.closed.set()


class ProgressiveSseTests(unittest.TestCase):
    def setUp(self):
        self.runtime = GatedRuntime()
        self.server = make_server(port=0, runtime=self.runtime)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_port

    def tearDown(self):
        self.runtime.release.set()
        self.server.shutdown()
        self.thread.join(timeout=3)
        self.server.server_close()

    def _connect_stream(self, timeout=2.0):
        body = json.dumps(
            {"messages": [{"role": "user", "content": "Explain a cache hit in one sentence."}]}
        ).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", self.port), timeout=timeout)
        request = (
            b"POST /v1/chat/stream HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: " + str(len(body)).encode("ascii") + b"\r\n"
            b"Connection: keep-alive\r\n"
            b"\r\n" + body
        )
        sock.sendall(request)
        return sock

    def _read_until(self, sock, marker, timeout):
        deadline = time.monotonic() + timeout
        raw = b""
        while time.monotonic() < deadline:
            sock.settimeout(max(0.05, deadline - time.monotonic()))
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                chunk = b""
            if not chunk:
                if raw:
                    break
                continue
            raw += chunk
            header_end = raw.find(b"\r\n\r\n")
            if header_end < 0:
                continue
            decoded = _decode_chunked(raw[header_end + 4 :])
            if marker in decoded:
                return raw, decoded
        header_end = raw.find(b"\r\n\r\n")
        decoded = _decode_chunked(raw[header_end + 4 :]) if header_end >= 0 else b""
        return raw, decoded

    def test_first_sse_frame_is_readable_before_later_chunk(self):
        sock = self._connect_stream()
        try:
            self.assertTrue(self.runtime.started.wait(1.0))
            raw, decoded = self._read_until(sock, b"message.start", timeout=1.0)
            self.assertIn(b"HTTP/1.1 200", raw)
            self.assertIn(b"Content-Type: text/event-stream; charset=utf-8", raw)
            self.assertIn(b"Cache-Control: no-cache", raw)
            self.assertIn(b"X-Accel-Buffering: no", raw)
            self.assertIn(b"Transfer-Encoding: chunked", raw)
            self.assertNotIn(b"Content-Length:", raw.split(b"\r\n\r\n", 1)[0])
            self.assertIn(b"event: message.start", decoded)
            self.assertNotIn(b"later chunk", decoded)
            self.assertFalse(self.runtime.second_yielded.is_set())
            self.runtime.release.set()
            raw_rest, decoded_rest = self._read_until(sock, b"message.completed", timeout=2.0)
            combined = decoded + decoded_rest
            if b"later chunk" not in combined:
                header_end = (raw + raw_rest).find(b"\r\n\r\n")
                combined = _decode_chunked((raw + raw_rest)[header_end + 4 :])
            self.assertIn(b"later chunk", combined)
            self.assertIn(b"message.completed", combined)
            self.assertTrue(self.runtime.completed.wait(1.0))
        finally:
            sock.close()

    def test_client_disconnect_stops_stream_without_server_error(self):
        handler_class = self.server.RequestHandlerClass
        original_write = handler_class._write_chunk
        disconnect_requested = threading.Event()
        fault_observed = threading.Event()

        def write_chunk(handler, payload):
            if disconnect_requested.is_set():
                fault_observed.set()
                raise BrokenPipeError("controlled disconnect after first frame")
            return original_write(handler, payload)

        with mock.patch.object(handler_class, "_write_chunk", new=write_chunk):
            sock = self._connect_stream()
            try:
                self.assertTrue(self.runtime.started.wait(1.0))
                _raw, decoded = self._read_until(sock, b"message.start", timeout=1.0)
                self.assertIn(b"event: message.start", decoded)
                sock.close()
                disconnect_requested.set()
                self.runtime.release.set()
                self.assertTrue(fault_observed.wait(2.0))
                self.assertTrue(self.runtime.closed.wait(2.0))
                self.assertFalse(self.runtime.completed.is_set())
            finally:
                sock.close()
        health = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2.0)
        try:
            health.request("GET", "/healthz")
            reply = health.getresponse()
            payload = json.loads(reply.read().decode("utf-8"))
            self.assertEqual(reply.status, 200)
            self.assertEqual(payload["status"], "ok")
        finally:
            health.close()
        self.assertTrue(self.thread.is_alive())


class DeterministicSseTransportTests(unittest.TestCase):
    def test_write_failure_closes_generator_without_completion_or_terminator(self):
        for error in (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            with self.subTest(error=error.__name__):
                runtime = GatedRuntime()
                runtime.release.set()
                handler = object.__new__(_SERVER.make_handler(None))
                handler.close_connection = False
                handler._disable_nagle = mock.Mock()
                handler.send_response = mock.Mock()
                handler.send_header = mock.Mock()
                handler.end_headers = mock.Mock()
                handler.wfile = mock.Mock()
                handler.wfile.write.side_effect = [None, error("controlled write failure")]
                frames = runtime.stream_sse({}, "request-id", "message-id")

                handler._write_sse(frames)

                self.assertTrue(runtime.started.is_set())
                self.assertTrue(runtime.closed.is_set())
                self.assertFalse(runtime.second_yielded.is_set())
                self.assertFalse(runtime.completed.is_set())
                self.assertTrue(handler.close_connection)
                self.assertEqual(handler.wfile.write.call_count, 2)
                self.assertEqual(handler.wfile.flush.call_count, 2)
                writes = [call.args[0] for call in handler.wfile.write.call_args_list]
                self.assertIn(b"event: message.start", writes[0])
                self.assertIn(b"event: message.delta", writes[1])
                self.assertNotIn(b"0\r\n\r\n", writes)
                handler.send_response.assert_called_once_with(200)


class LiveRuntimeSseCompatibilityTests(unittest.TestCase):
    def test_fake_runtime_stream_still_returns_contract_events(self):
        server = make_server(port=0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            body = json.dumps(
                {
                    "messages": [{"role": "user", "content": "Explain a cache hit in one sentence."}],
                    "model": "primary",
                    "max_output_tokens": 16,
                }
            ).encode("utf-8")
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            conn.request(
                "POST",
                "/v1/chat/stream",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            response = conn.getresponse()
            payload = response.read()
            conn.close()
            self.assertEqual(response.status, 200)
            self.assertEqual(response.getheader("Transfer-Encoding"), "chunked")
            text = payload.decode("utf-8")
            self.assertIn("event: message.start", text)
            self.assertIn("event: message.delta", text)
            self.assertIn("event: message.completed", text)
        finally:
            server.shutdown()
            thread.join(timeout=3)
            server.server_close()


if __name__ == "__main__":
    unittest.main()
