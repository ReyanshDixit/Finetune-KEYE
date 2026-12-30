import http.client
import json
import os
import signal
import subprocess
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from test_local_vision import SERVER, image, payload, MAX_BODY_BYTES
from orchestrator.native_ocr import LocalOCR, OCR_LIMITATION, OCR_MODEL, OCR_TIMEOUT, CLEANUP_TIMEOUT, _recognize
from orchestrator.vision import VisionError


class NativeOCRTest(unittest.TestCase):
    def test_opt_in_platform_and_helper(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(LocalOCR.from_environment())
        with patch.dict(os.environ, {"KEYE_NATIVE_OCR": "1"}, clear=True):
            with patch("orchestrator.native_ocr.sys.platform", "linux"):
                self.assertIsNone(LocalOCR.from_environment())
            with patch("orchestrator.native_ocr.sys.platform", "darwin"), patch("orchestrator.native_ocr.Path.is_file", return_value=True):
                self.assertIsInstance(LocalOCR.from_environment(), LocalOCR)

    def test_canonical_png_text_only_and_no_text(self):
        runner = Mock(return_value=b"ORANGE 314\nSecond line")
        ocr = LocalOCR(runner)
        reply = ocr.analyze(payload(image(metadata=True)))
        runner.assert_called_once_with(image())
        self.assertEqual(reply, {"observation": "ORANGE 314\nSecond line", "limitation": OCR_LIMITATION,
                                 "verified": False, "model": OCR_MODEL, "width": 2, "height": 2})
        runner.return_value = b""
        self.assertEqual(ocr.analyze(payload())["observation"], "No readable text recognized.")
        for invalid in (b"\xff", b"bad\x00text", b"a" * 8193, 12):
            runner.return_value = invalid
            with self.assertRaises(VisionError) as err: ocr.analyze(payload())
            self.assertEqual(err.exception.status, 503)
        runner.reset_mock()
        with self.assertRaises(VisionError): ocr.analyze(payload(b"not png"))
        runner.assert_not_called()

    def test_fixed_subprocess_no_shell_and_timeout(self):
        with patch("orchestrator.native_ocr.subprocess.Popen") as popen, \
             patch("orchestrator.native_ocr.os.killpg") as killpg:
            process = popen.return_value
            process.pid = 12345
            process.returncode = 0
            process.communicate.return_value = (b"ORANGE 314", None)
            self.assertEqual(_recognize(b"test-png"), b"ORANGE 314")
            args, kwargs = popen.call_args
            self.assertEqual(args[0][0], "/usr/bin/swift")
            self.assertTrue(args[0][1].endswith("native/macos_ocr.swift"))
            self.assertTrue(kwargs["start_new_session"])
            self.assertNotIn("shell", kwargs)
            process.communicate.assert_called_once_with(input=b"test-png", timeout=OCR_TIMEOUT)
            killpg.assert_not_called()
            process.communicate.reset_mock()
            process.communicate.side_effect = [subprocess.TimeoutExpired(args[0], OCR_TIMEOUT), (b"", None)]
            with self.assertRaises(VisionError) as err: _recognize(b"x")
            self.assertEqual(err.exception.status, 503)
            killpg.assert_called_once_with(12345, signal.SIGKILL)
            self.assertEqual(process.communicate.call_args.kwargs, {"timeout": CLEANUP_TIMEOUT})

    def test_timeout_group_already_exited_and_pipe_cleanup(self):
        with patch("orchestrator.native_ocr.subprocess.Popen") as popen, \
             patch("orchestrator.native_ocr.os.killpg", side_effect=ProcessLookupError):
            process = popen.return_value
            process.pid = 12345
            process.communicate.side_effect = [subprocess.TimeoutExpired("swift", OCR_TIMEOUT),
                                               subprocess.TimeoutExpired("swift", CLEANUP_TIMEOUT)]
            with self.assertRaises(VisionError): _recognize(b"x")
            process.stdin.close.assert_called_once(); process.stdout.close.assert_called_once()
            process.wait.assert_called_once_with(timeout=CLEANUP_TIMEOUT)
            process.communicate.side_effect = None
            process.communicate.return_value = (b"z" * 8193, None)
            process.returncode = 0
            with self.assertRaises(VisionError): _recognize(b"x")

    def test_http_same_origin_limits_and_shared_admission(self):
        runner = Mock(return_value=b"OCR TEST")
        with patch.dict(os.environ, {}, clear=True):
            server = SERVER.make_server(runtime=SimpleNamespace(backend="fake"), ocr=LocalOCR(runner))
        t = threading.Thread(target=server.serve_forever, daemon=True); t.start()
        def request(method, path, body=None, headers=None):
            conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=4)
            try:
                conn.request(method, path, body, headers or {})
                r = conn.getresponse(); return r.status, json.loads(r.read()), r.getheader("Cache-Control")
            finally: conn.close()
        content = {"Content-Type": "application/json"}
        body = json.dumps(payload())
        try:
            self.assertTrue(request("GET", "/healthz")[1]["ocr_enabled"])
            status, data, cache = request("POST", "/v1/vision/ocr", body, content)
            self.assertEqual(status, 200); self.assertFalse(data["verified"]); self.assertEqual(cache, "no-store")
            self.assertEqual(data["observation"], "OCR TEST")
            for headers, expected in (({**content, "Origin":"https://evil.invalid"}, 403),
                                       ({**content, "Host":"remote.invalid:443"},403),
                                       ({**content, "Content-Length":str(MAX_BODY_BYTES + 1)},413),
                                       ({**content, "Transfer-Encoding":"chunked"},400)):
                self.assertEqual(request("POST", "/v1/vision/ocr", body, headers)[0], expected)
            self.assertEqual(request("POST", "/v1/vision/ocr", '{"image":"a","image":"b","question":"x"}', content)[0],400)
            with server.api.inference_admission:
                self.assertEqual(request("POST", "/v1/vision/ocr", body, content)[0],429)
            runner.assert_called_once()
        finally: server.shutdown(); server.server_close(); t.join(2)
