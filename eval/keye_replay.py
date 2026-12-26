"""Reproduce controlled API comparisons in an isolated loopback server."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

from keye_benchmark import ROOT, api_turn, cases, evaluate, request, summary

BASELINE = "4744ce45fdc47faf57c719503edfd5cf6c97215b"
TAG = "keye-v1-tuned:latest"
DIGEST = "c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244"


def runtime(baseline):
    checkout = Path.cwd() if baseline else ROOT
    sys.path.insert(0, str(checkout))
    if baseline:
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        if head != BASELINE or subprocess.call(["git", "diff", "--quiet", "HEAD"]):
            raise ValueError("Use a clean original checkout")
        os.environ.update(OLLAMA_MODEL=TAG, OLLAMA_HOST="http://127.0.0.1:11434", OLLAMA_TIMEOUT="100")
        from api.server import build_runtime

        rt = build_runtime(backend="ollama")
    else:
        from api.keye_chat import verified_runtime

        rt = verified_runtime()
    from api.server import make_server

    return rt, make_server, checkout


def expected_system(checkout, baseline):
    filename = "model_one_system.md" if baseline else "keye_v3.md"
    return (checkout / "services/orchestrator/prompts" / filename).read_text(encoding="utf-8").strip()


def replay(rows, baseline, limit):
    with request(11434, "api/tags") as reply:
        if not any(m["name"] == TAG and m["digest"] == DIGEST for m in json.load(reply)["models"]):
            raise ValueError("Expected the verified pilot tag and digest")
    rt, make_server, checkout = runtime(baseline)
    original = rt.primary_model._stream_chat
    system = expected_system(checkout, baseline)
    calls = []

    def observe(body):
        roles = [item["role"] for item in body["messages"]]
        if (body["model"] != TAG or roles.count("system") != 1 or roles[0] != "system"
                or body["messages"][0]["content"] != system):
            raise RuntimeError("Unexpected tag, system prompt or role order")
        controls = {"temperature": 0, "seed": 42, "num_ctx": 2048}
        if baseline:
            body["options"].update(controls)
        elif not controls.items() <= body["options"].items():
            raise RuntimeError("Decoding controls differ")
        obs = {"done": False}
        calls.append(obs)
        for frame in original(body):
            if frame.get("done"):
                obs.update(done=True, finish=frame.get("done_reason"), tokens=frame.get("eval_count"),
                           prompt_tokens=frame.get("prompt_eval_count"), decode_ns=frame.get("eval_duration"))
            yield frame

    rt.primary_model._stream_chat = observe
    with make_server(port=0, runtime=rt) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            for item in evaluate(rows, lambda h, n: api_turn(server.server_port, h, n), limit):
                item.update(system_sha256=hashlib.sha256(system.encode()).hexdigest(),
                            provider_calls=calls.copy(), digest=DIGEST)
                yield item
                calls.clear()
        finally:
            server.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--split", choices=("regression", "generalization"), default="regression")
    parser.add_argument("--ids", nargs="+")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = cases(args.split)
    if args.ids:
        rows = [row for row in rows if row["id"] in args.ids]
        if len(rows) != len(args.ids):
            parser.error("unknown or duplicate case ID")
    if not 1 <= args.limit <= 1024:
        parser.error("choose a bounded generation limit")
    results = []
    with os.fdopen(os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as sink:
        for result in replay(rows, args.original, args.limit):
            print(json.dumps(result, ensure_ascii=False), file=sink, flush=True)
            results.append(result)
    print(json.dumps(summary(results), indent=2))
    if any(row["status"] in {"error", "interrupted", "fail"} for row in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
