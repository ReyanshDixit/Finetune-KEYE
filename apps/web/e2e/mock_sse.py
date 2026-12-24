"""Deterministic loopback-only SSE fixture server; never calls a model."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
ROUTES = {"/success": "chat-success.sse", "/error": "chat-error.sse"}


class MockStreamHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        fixture = ROUTES.get(self.path)
        if fixture is None:
            self.send_error(404)
            return
        payload = (FIXTURES / fixture).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        try:
            for frame in payload.split(b"\n\n"):
                if frame:
                    self.wfile.write(frame + b"\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, _format, *_args):
        pass


def make_server(port=0):
    return ThreadingHTTPServer(("127.0.0.1", port), MockStreamHandler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    with make_server(args.port) as server:
        print(f"Mock SSE fixture server: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
