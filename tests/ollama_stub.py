"""Loopback stub that speaks Ollama /api/tags and NDJSON /api/chat."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class StubOllama:
    def __init__(self, *, model="model-one", chunks=None, missing_model=False, host="127.0.0.1"):
        self.model = model
        self.chunks = list(chunks or ["Hello", " from", " stub"])
        self.missing_model = missing_model
        self.requests = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, _format, *_args):
                return

            def do_GET(self):
                if self.path.split("?", 1)[0] != "/api/tags":
                    self.send_error(404)
                    return
                models = [] if stub.missing_model else [{"name": stub.model}]
                body = json.dumps({"models": models}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if self.path.split("?", 1)[0] != "/api/chat":
                    self.send_error(404)
                    return
                length = int(self.headers.get("Content-Length", "0") or 0)
                raw = self.rfile.read(length) if length else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                stub.requests.append(payload)
                if stub.missing_model:
                    body = json.dumps({"error": "model not found"}).encode("utf-8")
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for index, piece in enumerate(stub.chunks):
                    done = index == len(stub.chunks) - 1
                    frame = {
                        "model": stub.model,
                        "message": {"role": "assistant", "content": piece},
                        "done": done,
                    }
                    if done:
                        frame["prompt_eval_count"] = 12
                        frame["eval_count"] = len(stub.chunks)
                    line = (json.dumps(frame) + "\n").encode("utf-8")
                    self.wfile.write(f"{len(line):X}\r\n".encode("ascii") + line + b"\r\n")
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer((host, 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def host_url(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.thread.join(timeout=3)
        self.server.server_close()
