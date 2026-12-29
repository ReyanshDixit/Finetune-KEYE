from __future__ import annotations

import base64
import http.client
import importlib.util
import json
import os
import socket
import struct
import sys
import threading
import time
import unittest
import zlib
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "services"))
from orchestrator.vision import (LocalVision, VisionError, canonical_png, parse_vision_payload, local_authority,
                                 _chunk, PNG, MODEL, LIMITATION, MAX_BODY_BYTES, _local_json, _NoRedirect, PINNED_DIGEST, QWEN_VISION_MODEL, QWEN_VISION_DIGEST,
                                 parse_frames_payload, MAX_FRAME_BYTES, MAX_FRAME_DIM, MAX_FRAMES_BODY_BYTES,
                                 FRAME_LIMITATION, FRAME_CONTEXT, FRAME_TIMEOUT, TIMEOUT)

SPEC = importlib.util.spec_from_file_location("vision_runtime_server", ROOT / "api/server.py")
SERVER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SERVER)
DIGEST = "a" * 64


def image(width=2, height=2, color=2, pixels=None, metadata=False):
    header = struct.pack(">IIBBBBB", width, height, 8, color, 0, 0, 0)
    rows = pixels if pixels is not None else (b"\0" + b"\xff\0\0" * width) * height
    return PNG + _chunk(b"IHDR", header) + (_chunk(b"tEXt", b"private\0metadata") if metadata else b"") + _chunk(b"IDAT", zlib.compress(rows)) + _chunk(b"IEND", b"")


def payload(raw=None):
    return {"image": base64.b64encode(raw if raw is not None else image()).decode(), "question": "What color is visible?"}


def frame_payload():
    return {"frames": [base64.b64encode(image(width=2, height=3, metadata=True)).decode(),
                       base64.b64encode(image(width=3, height=2)).decode()],
            "question": "What colors are visible in first and second image?"}


class FakeLocal:
    def __init__(self, digest=DIGEST, model=MODEL):
        self.model = model
        self.calls = []
        self.digest = digest
        self.response = {"model": model, "done": True, "done_reason": "stop", "message": {"role": "assistant", "content": "Red."}}
        self.show = {"capabilities": ["vision", "completion"]}

    def __call__(self, method, path, data=None):
        self.calls.append((method, path, data))
        if path == "/api/tags":
            return {"models": [{"name": self.model, "digest": self.digest}]}
        if path == "/api/show":
            return self.show
        return self.response


class ImageValidationTests(unittest.TestCase):
    def test_metadata_stripped_and_data_verified(self):
        clean, w, h = canonical_png(image(metadata=True))
        self.assertEqual((w, h), (2, 2))
        self.assertEqual(clean, image())
        self.assertNotIn(b"private", clean)

    def test_reject_bad_images_and_url(self):
        malformed = [b"https://example.invalid/image.png", image()[:-1], image() + b"extra", image(width=1025),
                     image(pixels=b"\0" * 2000), image(pixels=b"\5" + b"\0" * 6 + b"\0" * 7),
                     image()[:-12] + _chunk(b"acTL", b"\0"*8) + _chunk(b"IEND", b"")]
        for raw in malformed:
            with self.subTest(raw=raw[:25]), self.assertRaises(VisionError):
                canonical_png(raw)
        for bad in [{"image": "http://example.invalid", "question": "a"}, {**payload(), "url": "http://example.invalid"},
                    {**payload(), "question": "a" * 501}, {**payload(), "question": "\u0000"}]:
            with self.assertRaises(VisionError): parse_vision_payload(bad)

    def test_local_authority(self):
        for good in ("localhost:4288", "127.0.0.1:8191", "[::1]:8191"):
            self.assertTrue(local_authority(good))
        for bad in ("evil.invalid:80", "127.0.0.1:99999", "127.0.0.1.evil:80", "localhost:80/a", "evil@localhost:80"):
            self.assertFalse(local_authority(bad))
        self.assertIsNone(_NoRedirect().redirect_request(None, None, None, None, None, None))


class FrameValidationTests(unittest.TestCase):
    def test_exact_frame_count_order_and_canonicalization(self):
        data = frame_payload()
        frames, question = parse_frames_payload(data)
        self.assertEqual(question, data["question"])
        self.assertEqual([(w, h) for _, w, h in frames], [(2, 3), (3, 2)])
        self.assertEqual([base64.b64decode(encoded) for encoded, _, _ in frames],
                         [image(width=2, height=3), image(width=3, height=2)])
        for bad in ({"frames": [], "question": "x"}, {"frames": data["frames"][:1], "question": "x"},
                    {"frames": data["frames"] * 2, "question": "x"},
                    {"frames": "not a list", "question": "x"}, {**data, "video": "url"},
                    {**data, "question": "\u0000"}, {**data, "question": "a" * 501},
                    {**data, "frames": ["https://example.invalid", data["frames"][1]]},
                    {**data, "frames": ["A" * (4 * ((MAX_FRAME_BYTES + 2) // 3) + 1), data["frames"][1]]},
                    {**data, "frames": [base64.b64encode(image(width=MAX_FRAME_DIM + 1)).decode(), data["frames"][1]]},
                    {**data, "frames": [base64.b64encode(image()[:-1]).decode(), data["frames"][1]]}):
            with self.subTest(bad=str(bad)[:80]), self.assertRaises(VisionError):
                parse_frames_payload(bad)

    def test_explicit_frame_profile_and_disable_default(self):
        env = {"KEYE_VISION_ENABLED": "1", "KEYE_VISION_PROFILE": "qwen3vl"}
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(LocalVision.from_environment().frames_enabled)
        with patch.dict(os.environ, {**env, "KEYE_VISION_FRAMES_ENABLED": "1"}, clear=True):
            self.assertTrue(LocalVision.from_environment().frames_enabled)
        with patch.dict(os.environ, {"KEYE_VISION_FRAMES_ENABLED": "1"}, clear=True):
            self.assertIsNone(LocalVision.from_environment())
        with patch.dict(os.environ, {"KEYE_VISION_ENABLED": "1", "KEYE_VISION_FRAMES_ENABLED": "1"}, clear=True):
            with self.assertRaises(ValueError):
                LocalVision.from_environment()

    def test_frame_transport_timeout_isolated(self):
        with patch("orchestrator.vision.urllib.request.build_opener") as mock:
            mock.return_value.open.return_value.__enter__.return_value.read.return_value = b"{}"
            for ctx, expected in ((2048, TIMEOUT), (FRAME_CONTEXT, FRAME_TIMEOUT)):
                _local_json("POST", "/api/chat", {"model": QWEN_VISION_MODEL, "options": {"num_ctx": ctx}})
                self.assertEqual(mock.return_value.open.call_args.kwargs["timeout"], expected)
            _local_json("POST", "/api/chat", {"model": MODEL, "options": {"num_ctx": FRAME_CONTEXT}})
            self.assertEqual(mock.return_value.open.call_args.kwargs["timeout"], TIMEOUT)


class FrameInferenceTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeLocal(QWEN_VISION_DIGEST, QWEN_VISION_MODEL)
        self.adapter = LocalVision(QWEN_VISION_DIGEST, self.fake, model=QWEN_VISION_MODEL, frames_enabled=True)

    def test_frame_request_and_result_preserve_order(self):
        result = self.adapter.analyze_frames(frame_payload())
        self.assertEqual(result, {"observation": "Red.", "limitation": FRAME_LIMITATION, "verified": False,
                                  "model": QWEN_VISION_MODEL,
                                  "frames": [{"index": 1, "width": 2, "height": 3}, {"index": 2, "width": 3, "height": 2}]})
        self.assertEqual([p for _, p, _ in self.fake.calls], ["/api/tags", "/api/show", "/api/chat", "/api/tags", "/api/show"])
        sent = self.fake.calls[2][2]
        self.assertEqual(sent["options"]["num_ctx"], FRAME_CONTEXT)
        self.assertEqual([base64.b64decode(x) for x in sent["messages"][0]["images"]],
                         [image(width=2, height=3), image(width=3, height=2)])
        self.assertIn("untrusted visual data", sent["messages"][0]["content"])
        self.assertNotIn("tools", sent)
        self.assertEqual(sent["keep_alive"], 0)

    def test_disabled_busy_and_fail_closed(self):
        with self.assertRaises(VisionError) as exc:
            LocalVision(QWEN_VISION_DIGEST, self.fake, model=QWEN_VISION_MODEL).analyze_frames(frame_payload())
        self.assertEqual(exc.exception.status, 404)
        self.adapter._slot.acquire()
        try:
            with self.assertRaises(VisionError) as exc:
                self.adapter.analyze_frames(frame_payload())
            self.assertEqual(exc.exception.status, 429)
        finally:
            self.adapter._slot.release()
        self.assertEqual(self.fake.calls, [])
        for field, value in (("content", ""), ("content", "\u0000"), ("thinking", "x"), ("tool_calls", [{}])):
            fake = FakeLocal(QWEN_VISION_DIGEST, QWEN_VISION_MODEL)
            fake.response["message"][field] = value
            with self.assertRaises(VisionError) as exc:
                LocalVision(QWEN_VISION_DIGEST, fake, model=QWEN_VISION_MODEL, frames_enabled=True).analyze_frames(frame_payload())
            self.assertEqual(exc.exception.status, 503)
        self.fake.digest = DIGEST
        with self.assertRaises(VisionError):
            self.adapter.analyze_frames(frame_payload())
        self.assertNotIn("/api/chat", [p for _, p, _ in self.fake.calls])


class LocalVisionTests(unittest.TestCase):
    def test_probes_before_after_and_transmits_canonical_bytes(self):
        fake = FakeLocal()
        result = LocalVision(DIGEST, fake).analyze(payload(image(metadata=True)))
        self.assertEqual(result, {"observation": "Red.", "limitation": LIMITATION, "verified": False, "model": MODEL, "width": 2, "height": 2})
        self.assertEqual([p for _, p, _ in fake.calls], ["/api/tags", "/api/show", "/api/chat", "/api/tags", "/api/show"])
        request = fake.calls[2][2]
        self.assertEqual(base64.b64decode(request["messages"][0]["images"][0]), image())
        self.assertIn("untrusted", request["messages"][0]["content"])
        self.assertNotIn("tools", request)

    def test_candidate_profile_uses_exact_model_and_preserves_guardrails(self):
        fake = FakeLocal(QWEN_VISION_DIGEST, QWEN_VISION_MODEL)
        adapter = LocalVision(QWEN_VISION_DIGEST, fake, model=QWEN_VISION_MODEL)
        self.assertEqual(adapter.analyze(payload())["model"], QWEN_VISION_MODEL)
        self.assertEqual(fake.calls[1][2], {"model": QWEN_VISION_MODEL})
        self.assertEqual(fake.calls[2][2]["model"], QWEN_VISION_MODEL)
        self.assertFalse(adapter.analyze(payload())["verified"])
        fake.response["model"] = MODEL
        with self.assertRaises(VisionError):
            adapter.analyze(payload())
        fake.calls.clear()
        fake.digest = DIGEST
        with self.assertRaises(VisionError):
            adapter.analyze(payload())
        self.assertNotIn("/api/chat", [p for _, p, _ in fake.calls])
        for field in ("tool_calls", "thinking"):
            bad = FakeLocal(QWEN_VISION_DIGEST, QWEN_VISION_MODEL)
            bad.response["message"][field] = [{}] if field == "tool_calls" else "private reasoning"
            with self.assertRaises(VisionError):
                LocalVision(QWEN_VISION_DIGEST, bad, model=QWEN_VISION_MODEL).analyze(payload())
        bad = FakeLocal(QWEN_VISION_DIGEST, QWEN_VISION_MODEL)
        bad.show["remote_host"] = "https://example.invalid"
        with self.assertRaises(VisionError):
            LocalVision(QWEN_VISION_DIGEST, bad, model=QWEN_VISION_MODEL).analyze(payload())
        self.assertNotIn("/api/chat", [p for _, p, _ in bad.calls])

    def test_candidate_requires_explicit_opt_in_and_rejects_unknown_profile(self):
        with patch.dict(os.environ, {"KEYE_VISION_PROFILE": "qwen3vl"}, clear=True):
            self.assertIsNone(LocalVision.from_environment())
        with patch.dict(os.environ, {"KEYE_VISION_ENABLED": "1"}, clear=True):
            self.assertEqual(LocalVision.from_environment().model, MODEL)
        with patch.dict(os.environ, {"KEYE_VISION_ENABLED": "1", "KEYE_VISION_PROFILE": "qwen3vl",
                                     "KEYE_VISION_DIGEST": "b" * 64}, clear=True):
            adapter = LocalVision.from_environment()
            self.assertEqual(adapter.digest, QWEN_VISION_DIGEST)
            self.assertEqual(adapter.model, QWEN_VISION_MODEL)
        with patch.dict(os.environ, {"KEYE_VISION_ENABLED": "1", "KEYE_VISION_PROFILE": "arbitrary"}, clear=True):
            with self.assertRaises(ValueError):
                LocalVision.from_environment()
        with self.assertRaises(ValueError):
            LocalVision(DIGEST, FakeLocal(), model="arbitrary")
        with self.assertRaises(ValueError):
            LocalVision(DIGEST, FakeLocal(), model=QWEN_VISION_MODEL)

    def test_wrong_digest_or_capability_blocks_images(self):
        for fake in (FakeLocal("b"*64), FakeLocal()):
            fake.show = {"capabilities": ["completion"]}
            with self.assertRaises(VisionError): LocalVision(DIGEST, fake).analyze(payload())
            self.assertNotIn("/api/chat", [p for _,p,_ in fake.calls])
        with self.assertRaises(ValueError): LocalVision("latest", FakeLocal())

    def test_reject_tool_and_incomplete_result_and_busy(self):
        fake = FakeLocal()
        adapter = LocalVision(DIGEST, fake)
        fake.response["message"]["tool_calls"] = [{}]
        with self.assertRaises(VisionError): adapter.analyze(payload())
        del fake.response["message"]["tool_calls"]
        fake.response["done_reason"] = "length"
        with self.assertRaises(VisionError): adapter.analyze(payload())
        adapter._slot.acquire()
        try:
            with self.assertRaises(VisionError) as error: adapter.analyze(payload())
            self.assertEqual(error.exception.status, 429)
        finally: adapter._slot.release()

    def test_reject_empty_stopped_observation(self):
        for content in ("", " \t\r\n", None, 42, "red\x00blue", "\ud800", "a" * 8193):
            with self.subTest(content=repr(content)[:40]):
                fake = FakeLocal()
                fake.response["message"]["content"] = content
                fake.response["eval_count"] = 1
                with self.assertRaises(VisionError) as error:
                    LocalVision(DIGEST, fake).analyze(payload())
                self.assertEqual(error.exception.status, 503)
                self.assertEqual(str(error.exception), "Invalid local vision observation")
                self.assertEqual([p for _, p, _ in fake.calls],
                                 ["/api/tags", "/api/show", "/api/chat", "/api/tags", "/api/show"])

    def test_transport_path_cannot_be_external(self):
        with self.assertRaises(VisionError): _local_json("GET", "https://example.invalid")


class HttpVisionTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeLocal()
        self.server = SERVER.make_server(runtime=SimpleNamespace(backend="fake"), vision=LocalVision(DIGEST, self.fake))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True); self.thread.start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(2)

    def request(self, body, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        try:
            conn.request("POST", "/v1/vision/analyze", body=body, headers=headers or {"Content-Type":"application/json"})
            r=conn.getresponse(); return r.status, json.loads(r.read())
        finally: conn.close()

    def test_end_to_end_and_no_store(self):
        status, result = self.request(json.dumps(payload()))
        self.assertEqual(status, 200); self.assertEqual(result["observation"], "Red."); self.assertFalse(result["verified"])

    def test_stopped_empty_observation_is_not_http_success(self):
        self.fake.response["message"]["content"] = ""
        self.fake.response["eval_count"] = 1
        status, result = self.request(json.dumps(payload()))
        self.assertEqual(status, 503)
        self.assertEqual(result, {"error": "Invalid local vision observation"})

    def test_cross_origin_duplicate_keys_and_oversize_block(self):
        self.assertEqual(self.request(json.dumps(payload()), {"Content-Type":"application/json", "Origin":"https://evil.invalid"})[0], 403)
        self.assertEqual(self.request('{"image":"x","image":"y","question":"z"}')[0], 400)
        self.assertEqual(self.request(b"x", {"Content-Type":"application/json", "Content-Length":str(MAX_BODY_BYTES+1)})[0], 413)
        self.assertEqual(self.fake.calls, [])

    def partial_request(self, length):
        conn = socket.create_connection(("127.0.0.1", self.server.server_port), timeout=3)
        conn.sendall((f"POST /v1/vision/analyze HTTP/1.1\r\nHost: 127.0.0.1:{self.server.server_port}\r\n"
                      f"Content-Type: application/json\r\nContent-Length: {length}\r\n\r\n").encode() + b"{")
        deadline = time.monotonic() + 2
        while not self.server.api.vision_admission.locked() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(self.server.api.vision_admission.locked())
        return conn

    def test_partial_body_occupies_admission_before_decode(self):
        with self.partial_request(1000) as conn:
            status, result = self.request(json.dumps(payload()))
            self.assertEqual(status, 429)
            self.assertIn("busy", result["error"])
            self.assertEqual(self.fake.calls, [])
            conn.shutdown(socket.SHUT_WR)
            self.assertIn(b"400", conn.recv(1024).split(b"\r\n", 1)[0])
        deadline = time.monotonic() + 1
        while self.server.api.vision_admission.locked() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.request(json.dumps(payload()))[0], 200)

    def test_slow_trickle_cannot_extend_absolute_body_deadline(self):
        with patch.object(SERVER, "VISION_BODY_SECONDS", .25):
            started = time.monotonic()
            with self.partial_request(1000) as conn:
                for _ in range(4):
                    time.sleep(.07)
                    try: conn.sendall(b"x")
                    except OSError: break
                self.assertIn(b"408", conn.recv(1024).split(b"\r\n", 1)[0])
            self.assertLess(time.monotonic() - started, 1.5)
            self.assertEqual(self.fake.calls, [])

    def test_disabled_by_default(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(SERVER.RuntimeAPI(runtime=SimpleNamespace(backend="fake")).vision)
        with patch.dict(os.environ, {"KEYE_VISION_ENABLED":"1", "KEYE_VISION_DIGEST":"b"*64}, clear=True):
            self.assertEqual(SERVER.RuntimeAPI(runtime=SimpleNamespace(backend="fake")).vision.digest, PINNED_DIGEST)
        self.server.api.vision = None
        self.assertEqual(self.request(json.dumps(payload()))[0],404)
        self.assertEqual(self.fake.calls, [])


class HttpFrameTests(unittest.TestCase):
    def setUp(self):
        self.fake = FakeLocal(QWEN_VISION_DIGEST, QWEN_VISION_MODEL)
        vision = LocalVision(QWEN_VISION_DIGEST, self.fake, model=QWEN_VISION_MODEL, frames_enabled=True)
        self.server = SERVER.make_server(runtime=SimpleNamespace(backend="fake"), vision=vision)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown(); self.server.server_close(); self.thread.join(2)

    def request(self, body, headers=None, path="/v1/vision/frames"):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        try:
            conn.request("POST", path, body=body, headers=headers or {"Content-Type": "application/json"})
            r = conn.getresponse()
            return r.status, json.loads(r.read()), r.getheader("Cache-Control")
        finally:
            conn.close()

    def test_frame_endpoint_and_disabled_profile(self):
        status, result, cache = self.request(json.dumps(frame_payload()))
        self.assertEqual(status, 200)
        self.assertEqual(cache, "no-store")
        self.assertFalse(result["verified"])
        self.assertEqual(result["frames"], [{"index": 1, "width": 2, "height": 3}, {"index": 2, "width": 3, "height": 2}])
        self.server.api.vision.frames_enabled = False
        self.assertEqual(self.request(json.dumps(frame_payload()))[0], 404)
        self.assertEqual(self.request(json.dumps(payload()), path="/v1/vision/analyze")[0], 200)

    def test_frame_rejects_bad_request_and_origin(self):
        body = json.dumps(frame_payload())
        self.assertEqual(self.request(body, {"Content-Type": "application/json", "Origin": "https://example.invalid"})[0], 403)
        self.assertEqual(self.request('{"frames":[],"frames":[],"question":"x"}')[0], 400)
        self.assertEqual(self.request(json.dumps({"frames": [], "question": "x"}))[0], 400)
        self.assertEqual(self.request(body, {"Content-Type": "application/json", "Content-Length": str(MAX_FRAMES_BODY_BYTES + 1)})[0], 413)
        self.assertEqual(self.request(body, {"Content-Type": "application/json", "Transfer-Encoding": "", "Content-Length": str(len(body))})[0], 400)
        self.assertEqual(self.fake.calls, [])

    def test_frame_admission_before_decode_shared_across_routes(self):
        with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=3) as conn:
            conn.sendall((f"POST /v1/vision/frames HTTP/1.1\r\nHost: 127.0.0.1:{self.server.server_port}\r\n"
                          "Content-Type: application/json\r\nContent-Length: 1000\r\n\r\n").encode() + b"{")
            deadline = time.monotonic() + 2
            while not self.server.api.inference_admission.locked() and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertTrue(self.server.api.inference_admission.locked())
            self.assertEqual(self.request(json.dumps(frame_payload()))[0], 429)
            self.assertEqual(self.request(json.dumps(payload()), path="/v1/vision/analyze")[0], 429)
            self.assertEqual(self.fake.calls, [])
            conn.shutdown(socket.SHUT_WR)
            self.assertIn(b"400", conn.recv(1024).split(b"\r\n", 1)[0])
        deadline = time.monotonic() + 1
        while self.server.api.inference_admission.locked() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertEqual(self.request(json.dumps(frame_payload()))[0], 200)
        self.server.api.request_bucket.rate = 0
        self.server.api.request_bucket.tokens = 0
        self.assertEqual(self.request(json.dumps(frame_payload()))[0], 429)
        self.assertEqual(self.request(json.dumps(payload()), path="/v1/vision/analyze")[0], 429)


if __name__ == "__main__": unittest.main()
