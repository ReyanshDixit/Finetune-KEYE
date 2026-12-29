"""Measure the two local HTTP paths with offline fixtures."""
import argparse
import http.client
import json
import math
import platform
import secrets
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from api.server import build_runtime, make_server
from context.tokens import count_tokens
from orchestrator.fake_model import FakeModel
from src.api import LocalServer

REPORT = ROOT / "reports/runtime/latency-benchmark.json"
TOPICS = ("photosynthesis", "the water cycle", "gravity", "fractions", "a lunar eclipse",
          "compound interest", "electric circuits", "recycling", "supply and demand", "ocean tides")
TASKS = ("Explain {} simply.", "Give two examples of {}.", "Summarize {} in one sentence.",
         "What is a misconception about {}?", "Give a short analogy for {}.",
         "Explain {} in Hindi.", "Describe {} in Spanish.", "Why does {} matter?",
         "Write a quiz question about {}.", "List three facts about {}.")
CODING = ("reverse a list", "sort integers", "count words", "parse a date", "remove duplicates",
          "validate a port", "merge two maps", "read a file", "find a maximum", "sum a sequence")
LANGUAGES = ("Python", "JavaScript", "Rust", "TypeScript", "Go", "Java", "Ruby", "C++", "C#", "Kotlin")


def workloads():
    general = [task.format(topic) for task in TASKS for topic in TOPICS]
    coding = [f"Write a short {lang} function to {task}." for lang in LANGUAGES for task in CODING]
    return {"general": general, "coding": coding, "concurrent": general[::2] + coding[1::2]}


@contextmanager
def serving(server):
    with server:
        worker = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            worker.join()


def read_stream(response, start):
    first = usage = None
    length = 0
    completed = False
    for line in response:
        if not line.startswith(b"event: "):
            raise ValueError("invalid event")
        event = line[7:].strip()
        data = response.readline()
        if not data.startswith(b"data: ") or response.readline() not in (b"\n", b"\r\n"):
            raise ValueError("invalid frame")
        elapsed = time.perf_counter() - start
        payload = json.loads(data[6:])
        if event == b"message.delta":
            if first is None:
                first = elapsed
            length += len(payload["delta"])
        elif event == b"message.usage":
            usage = payload["usage"]
        elif event == b"message.completed":
            completed = True
        elif event == b"error":
            return {"error": payload["code"]}
    if not (completed and usage and length and first is not None):
        raise ValueError("incomplete response")
    return {"ttft_ms": first * 1000, "prompt": usage["prompt_tokens"],
            "completion": usage["completion_tokens"], "chars": length}


def measure(prompt, port, key):
    stream = key is None
    headers = {"Content-Type": "application/json"}
    options = {"max_output_tokens": 64, "retrieval": False} if stream else {"max_tokens": 64}
    if not stream:
        headers["Authorization"] = "Bearer " + key
    route = "/v1/chat/stream" if stream else "/v1/chat/completions"
    body = json.dumps({"messages": [{"role": "user", "content": prompt}], **options})
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        start = time.perf_counter()
        conn.request("POST", route, body, headers)
        response = conn.getresponse()
        if response.status != 200:
            return {"error": str(response.status)}
        if stream:
            row = read_stream(response, start)
            if "error" in row:
                return row
            elapsed = time.perf_counter() - start
        else:
            raw = response.read()
            elapsed = time.perf_counter() - start
            text = json.loads(raw)["choices"][0]["message"]["content"]
            if not text.strip():
                raise ValueError("empty response")
            row = {"total_ms": elapsed * 1000, "prompt": count_tokens(prompt),
                   "completion": count_tokens(text), "chars": len(text)}
        return dict(row, tokens_per_second=row["completion"] / elapsed)
    except TimeoutError:
        return {"error": "timeout"}
    except (OSError, http.client.HTTPException, ValueError, KeyError, IndexError, TypeError) as exc:
        return {"error": type(exc).__name__}
    finally:
        conn.close()


def distribution(values):
    ordered = sorted(values)
    return {f"p{p}": round(ordered[math.ceil(len(ordered) * p / 100) - 1], 4) if ordered else None
            for p in (50, 95)}


def summarize(rows):
    errors = [row["error"] for row in rows if "error" in row]
    ok = [row for row in rows if "error" not in row]

    def stats(key):
        return distribution([row[key] for row in ok])

    return {"request_count": len(rows), "successful": len(ok), "error_rate": len(errors) / len(rows),
            "timeouts": errors.count("timeout"), "errors": {e: errors.count(e) for e in sorted(set(errors))},
            "tokens_per_second": stats("tokens_per_second"), "response_characters": stats("chars"),
            "token_counts": {k: stats(k) for k in ("prompt", "completion")}}


def run(name, prompts):
    key = secrets.token_urlsafe(32)
    model = FakeModel("primary")
    workers = 4 if name == "concurrent" else 1

    def generate(prompt, maximum):
        return model.generate(prompt, maximum)["text"]

    with serving(make_server(runtime=build_runtime(backend="fake"))) as stream, \
            serving(LocalServer(("127.0.0.1", 0), key, generate)) as chat, \
            ThreadPoolExecutor(max_workers=workers) as pool:
        sse = list(pool.map(lambda prompt: measure(prompt, stream, None), prompts))
        json_rows = list(pool.map(lambda prompt: measure(prompt, chat, key), prompts))
    endpoints = {"stream": summarize(sse), "completions": summarize(json_rows)}
    count = len(sse) + len(json_rows)
    return {"workload": name, "workers": workers, "request_count": count,
            "ttft_ms": distribution([r["ttft_ms"] for r in sse if "ttft_ms" in r]),
            "total_ms": distribution([r["total_ms"] for r in json_rows if "total_ms" in r]),
            "error_rate": sum("error" in r for r in sse + json_rows) / count,
            "timeouts": sum(r["timeouts"] for r in endpoints.values()),
            **{field: {k: v.pop(field) for k, v in endpoints.items()}
               for field in ("tokens_per_second", "token_counts", "response_characters")},
            "endpoints": endpoints}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fake"], default="fake")
    args = parser.parse_args()
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = {"commit_sha": sha, "mode": args.mode, "command": "python3 scripts/benchmark_latency.py --mode fake",
              "environment": [platform.system(), platform.machine(), platform.python_version()],
              "live_metrics": "Blocked. This harness runs offline fixtures only.",
              "interpretation": "I measured loopback overhead. Millisecond timings for real inference are plausible for cached fast paths and warm TTFT, not full generated answers.",
              "thresholds": {"source": "docs/PRODUCTION_READINESS.md#production-readiness-gates",
                             "general_min_requests": 100, "general_cpu_tokens": 64, "general_cpu_p95_ms": 5000,
                             "ttft_target_ms": None, "gate_assessed": False},
              "workloads": [run(name, prompts) for name, prompts in workloads().items()]}
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(REPORT.relative_to(ROOT))
    return int(any(not ep["successful"] for w in report["workloads"] for ep in w["endpoints"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
