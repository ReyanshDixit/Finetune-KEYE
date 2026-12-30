"""Explicit integration smoke for a built private mobile preview; no model calls."""
import http.client
import json
import os
import re
import struct
from pathlib import Path
import subprocess
import sys
import threading
import time
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from api.server import build_runtime, make_server

HOST = "keye.example-tailnet.ts.net"
PORT = os.environ.get("KEYE_SMOKE_HTTPS_PORT", "443")
AUTHORITY = HOST if PORT == "443" else HOST + ":" + PORT
ORIGIN = "https://" + AUTHORITY
WEB = ROOT / "apps/web"


class PrivateMobilePreview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env = dict(os.environ, KEYE_PRIVATE_MOBILE_HOST=HOST, KEYE_PRIVATE_MOBILE_PORT=PORT)
        subprocess.run(["npm", "run", "build", "--", "--mode", "keye-mobile"], cwd=WEB, env=env, check=True)
        cls.api = make_server(port=8191, runtime=build_runtime(backend="fake"))
        cls.addClassCleanup(cls.api.server_close)
        threading.Thread(target=cls.api.serve_forever, daemon=True).start()
        cls.addClassCleanup(cls.api.shutdown)
        cls.preview = subprocess.Popen(["node", "node_modules/vite/bin/vite.js", "preview", "--mode",
                                        "keye-mobile", "--port", "4288", "--strictPort"],
                                       cwd=WEB, env=env)
        cls.addClassCleanup(cls.stop_preview)
        for _ in range(50):
            if cls.preview.poll() is not None:
                raise RuntimeError("preview exited")
            try:
                if cls.request("GET", "/")[0] == 200:
                    return
            except OSError:
                time.sleep(0.1)
        raise RuntimeError("preview did not become ready")

    @classmethod
    def stop_preview(cls):
        cls.preview.terminate()
        try:
            cls.preview.wait(timeout=5)
        except subprocess.TimeoutExpired:
            cls.preview.kill()
            cls.preview.wait()

    @staticmethod
    def request(method, path, host=AUTHORITY, origin=None, payload=None, binary=False):
        headers = {"Host": host}
        if origin is not None:
            headers["Origin"] = origin
        body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(payload)
        connection = http.client.HTTPConnection("127.0.0.1", 4288, timeout=5)
        try:
            connection.request(method, path, body, headers)
            response = connection.getresponse()
            data = response.read()
            return response.status, dict(response.getheaders()), data if binary else data.decode()
        finally:
            connection.close()

    def test_built_page_health_and_stream(self):
        status, _, page = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("manifest.webmanifest", page)
        self.assertNotIn("/src/main.tsx", page)
        manifest = json.loads(self.request("GET", "/manifest.webmanifest")[2])
        self.assertEqual(manifest["display"], "standalone")
        self.assertEqual(manifest["name"], "K")
        self.assertIn('href="/icons/k-180.png"', page)
        for src, side in [("/icons/k-180.png", 180)] + [(icon["src"], int(icon["sizes"].split("x")[0])) for icon in manifest["icons"]]:
            icon_status, _, image = self.request("GET", src, binary=True)
            self.assertEqual(icon_status, 200)
            self.assertEqual(image[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(struct.unpack(">II", image[16:24]), (side, side))
        for src in re.findall(r'(?:src|href)="(/assets/[^"]+)"', page):
            self.assertEqual(self.request("GET", src, binary=True)[0], 200)
        self.assertEqual(json.loads(self.request("GET", "/healthz")[2])["mode"], "fake")
        status, headers, body = self.request("POST", "/v1/chat/stream", origin=ORIGIN,
                                             payload={"messages": [{"role": "user", "content": "Synthetic test"}]})
        self.assertEqual(status, 200)
        self.assertTrue(headers.get("Content-Type", headers.get("content-type", "")).startswith("text/event-stream"))
        self.assertIn("event:", body)
        self.assertIn("event: message.completed", body)

    def test_denies_untrusted_host_origin_and_routes(self):
        self.assertEqual(self.request("GET", "/", host="untrusted.test")[0], 403)
        for origin in (None, "null", "https://untrusted.test", "http://" + HOST):
            self.assertEqual(self.request("POST", "/v1/chat/stream", origin=origin, payload={})[0], 403)
        for path in ("/v1/vision/analyze", "/v1/vision/frames", "/api/unknown"):
            self.assertEqual(self.request("POST", path, origin=ORIGIN, payload={})[0], 403)
        self.assertEqual(self.request("GET", "/@fs/etc/passwd")[0], 403)
        self.assertEqual(self.request("GET", "/v1/metrics")[0], 403)
        self.assertEqual(self.request("GET", "/src/main.tsx")[0], 403)
        self.assertEqual(self.request("GET", "/assets/../index.html")[0], 403)

    def test_attachment_guard_is_not_bypassed(self):
        for kind in ("document_attachment", "visual_observation"):
            status, _, body = self.request("POST", "/v1/chat/stream", origin=ORIGIN, payload={
                "messages": [{"role": "user", "content": "Synthetic test"}],
                "retrieval": {kind: {}}})
            self.assertEqual(status, 200)
            self.assertIn("local same-origin request", body)
            self.assertNotIn("event: message.delta", body)


if __name__ == "__main__":
    unittest.main()
