import argparse
import csv
import json
import random
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

from .adapters import BusyError, fixture_adapter, live_adapter, native_hardware, unavailable_memory
from .metrics import compare_reports, sha256, summarize

ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("full-q4", "full-q5")
PROMPTS = (
    ("engineering", "Describe three concrete techniques to keep a local software project reproducible. Use three short paragraphs."),
    ("python", "Explain the difference between a list and a dictionary in Python, with two simple examples."),
    ("catalog", "Describe how a library catalog helps a reader find a book, in six short sentences."),
)
MAX_WALL_SECONDS = 900
MAX_REQUEST_SECONDS = 100


def workload(seed, repeats, warmups, max_tokens, concurrency):
    rng = random.Random(seed)
    rows = []
    for repeat in range(repeats):
        batch = list(PROMPTS)
        rng.shuffle(batch)
        rows.extend((name, text, seed + repeat, repeat) for name, text in batch)
    warm = list(PROMPTS)
    rng.shuffle(warm)
    warmup_rows = [(name, text, seed, index) for index, (name, text) in enumerate(warm[:warmups])]
    data = {"seed": seed, "repeats": repeats, "warmups": warmups,
            "max_tokens": max_tokens, "concurrency": list(concurrency),
            "prompts": [{"name": name, "sha256": sha256(text)} for name, text in PROMPTS],
            "schedule_sha256": sha256(json.dumps([(name, sha256(text), model_seed, repeat)
                                                    for name, text, model_seed, repeat in rows])),
            "prompt_cache": False, "temperature": 0, "percentile_method": "nearest_rank"}
    return data, warmup_rows, rows


def point(adapter, row, tokens, deadline, *, phase):
    name, prompt, seed, repeat = row
    base = {"phase": phase, "prompt_id": name, "prompt_sha256": sha256(prompt),
            "seed": seed, "repeat": repeat}
    try:
        metrics = adapter.request(prompt, seed=seed, max_tokens=tokens,
                                  deadline=min(deadline, time.monotonic() + MAX_REQUEST_SECONDS))
        return {**base, **metrics, "status": "ok"}
    except BusyError:
        return {**base, "status": "busy"}
    except Exception as exc:
        return {**base, "status": "error", "error": type(exc).__name__}


def concurrent_wave(adapter, level, rows, tokens, deadline, wave_index):
    barrier = threading.Barrier(level)
    def worker(row):
        try:
            barrier.wait(timeout=3)
        except threading.BrokenBarrierError:
            return {"phase": "concurrent", "prompt_id": row[0], "prompt_sha256": sha256(row[1]),
                    "seed": row[2], "repeat": row[3], "status": "error", "error": "BarrierTimeout"}
        return point(adapter, row, tokens, deadline, phase="concurrent")
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=level) as pool:
        samples = list(pool.map(worker, rows))
    seconds = time.monotonic() - started
    for row in samples:
        row.update(concurrency=level, wave=wave_index)
    return samples, seconds


def run_profile(adapter, args, warmups, sequential, report, deadline):
    report.update(model_sha256=adapter.model_sha256, context=adapter.context, threads=adapter.threads,
                  warmups=[], samples=[], concurrent_samples=[], concurrency={})
    try:
        for row in warmups:
            result = point(adapter, row, args.tokens, deadline, phase="warmup")
            report["warmups"].append(result)
            if result["status"] != "ok":
                raise ValueError("Warmup failed")
        for row in sequential:
            if time.monotonic() >= deadline:
                raise TimeoutError("Benchmark wall deadline exhausted")
            result = point(adapter, row, args.tokens, deadline, phase="sequential")
            report["samples"].append(result)
            if result["status"] != "ok":
                raise ValueError("Sequential workload failed")
        report["summary"] = summarize(report["samples"])
        for level in args.concurrency:
            duration = 0.0
            rows = []
            for repeat in range(args.repeats):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Benchmark wall deadline exhausted")
                selected = [sequential[(repeat * level + index) % len(sequential)] for index in range(level)]
                wave, elapsed = concurrent_wave(adapter, level, selected, args.tokens, deadline, repeat)
                rows.extend(wave)
                report["concurrent_samples"].extend(wave)
                duration += elapsed
                if not any(row["status"] == "ok" for row in wave) or any(row["status"] == "error" for row in wave):
                    raise ValueError("Concurrent workload failed")
            successful = [row for row in rows if row["status"] == "ok"]
            total_tokens = sum(row["decode_tokens"] for row in successful)
            report["concurrency"][str(level)] = {"attempted": len(rows), "completed": len(successful),
                "busy": sum(row["status"] == "busy" for row in rows), "errors": sum(row["status"] == "error" for row in rows),
                "wall_seconds": duration, "completed_requests_per_second": len(successful) / duration,
                "decode_tokens_per_second": total_tokens / duration,
                "measurement": "fixture_harness_only" if args.mode == "fixture" else "native_one_slot_admission"}
        report["status"] = "complete"
    finally:
        report["memory"] = adapter.memory()


def checkout_revision():
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, timeout=3).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, timeout=3).strip())
        return revision, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


def run(args):
    data, warmups, sequential = workload(args.seed, args.repeats, args.warmups, args.tokens, args.concurrency)
    revision, dirty = checkout_revision()
    report = {"schema_version": 1, "mode": args.mode, "status": "blocked", "promotion": False,
              "repo_revision": revision, "repo_dirty": dirty, "tuning": args.tuning, "workload": data,
              "hardware": None, "native_revision": None, "native_binary_sha256": None, "ple_sha256": None,
              "profiles": {}, "evidence": "fixture_only_no_inference" if args.mode == "fixture" else "native_runtime_diagnostic_not_release_qualification"}
    deadline = time.monotonic() + MAX_WALL_SECONDS
    try:
        if args.mode == "live":
            if not args.execute or not args.confirm_idle:
                raise ValueError("Live benchmarking requires --execute and --confirm-idle")
            report["hardware"] = native_hardware()
        else:
            report["hardware"] = {"kind": "deterministic_offline_fixture"}
            report["native_revision"] = "fixture"
        for profile in args.profiles:
            row = {"status": "blocked", "memory": unavailable_memory("Model did not start")}
            report["profiles"][profile] = row
            with (nullcontext(fixture_adapter(profile)) if args.mode == "fixture" else live_adapter(profile, args.config, args.tuning)) as adapter:
                if args.mode == "live":
                    pins = {key: getattr(adapter, key) for key in ("native_revision", "native_binary_sha256", "ple_sha256")}
                    for key, value in pins.items():
                        if report[key] is not None and report[key] != value:
                            raise ValueError("Native binary/model lineage changed between profiles")
                        report[key] = value
                run_profile(adapter, args, warmups, sequential, row, deadline)
        report["status"] = "complete"
    except Exception as exc:
        report["reason"] = f"{type(exc).__name__}: {exc}"
    return report


def markdown(report):
    output = ["# KeyE benchmark report", "", f"Evidence: **{report['evidence']}**", f"Status: **{report['status']}**", "",
              "The fixture mode contains simulated token/latency values and measures fixture harness activity only. It is never an inference-speed result.",
              "Native measurements cover the owned loopback inference path, not UI rendering or retrieval tools.", ""]
    if report.get("reason"):
        output += [f"Blocked: {report['reason']}", ""]
    output += ["| Profile | Samples | Prefill TPS p50 | Decode TPS p50 | TTFT p50 / p95 / p99 ms | E2E p50 / p95 / p99 ms | Peak RSS bytes | Peak VRAM bytes |",
               "|---|---:|---:|---:|---|---|---:|---:|"]
    for name, result in report["profiles"].items():
        summary = result.get("summary")
        memory = result["memory"]
        def p(values):
            return " / ".join(f"{values[key]:.3f}" for key in ("p50", "p95", "p99"))
        def mem(key):
            return str(memory[key]) if memory[key] is not None else "unavailable"
        if summary is None:
            output.append(f"| {name} | incomplete | unavailable | unavailable | unavailable | unavailable | {mem('peak_rss_bytes')} | {mem('peak_vram_bytes')} |")
        else:
            output.append(f"| {name} | {summary['samples']} | {summary['prefill_tps']['p50']:.3f} | {summary['decode_tps']['p50']:.3f} | {p(summary['ttft_ms'])} | {p(summary['e2e_ms'])} | {mem('peak_rss_bytes')} | {mem('peak_vram_bytes')} |")
    output += ["", "## Bounded throughput (one native slot; busy is reported, not retried)", "",
               "| Profile | Concurrent requests | Attempted | Completed | Busy | Errors | Requests/s | Decode TPS (aggregate) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, result in report["profiles"].items():
        for level, row in result.get("concurrency", {}).items():
            output.append(f"| {name} | {level} | {row['attempted']} | {row['completed']} | {row['busy']} | {row['errors']} | {row['completed_requests_per_second']:.3f} | {row['decode_tokens_per_second']:.3f} |")
    for name, result in report["profiles"].items():
        memory = result["memory"]
        output += ["", f"{name} RSS: {memory['rss_reason']}. VRAM: {memory['vram_reason']}.", ""]
    return "\n".join(output) + "\n"


def output_paths(directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    destinations = [directory / name for name in ("report.json", "samples.csv", "report.md")]
    if any(path.exists() or path.is_symlink() for path in destinations):
        raise ValueError("Benchmark output files already exist; choose a fresh directory")
    return destinations


def write_reports(directory, report):
    destinations = output_paths(directory)
    with destinations[0].open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    fields = ("profile", "phase", "prompt_id", "prompt_sha256", "seed", "repeat", "concurrency", "wave", "status", "error",
              "prefill_tokens", "decode_tokens", "prefill_tps", "decode_tps", "ttft_ms", "e2e_ms", "reply_sha256")
    with destinations[1].open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, result in report["profiles"].items():
            for key in ("warmups", "samples", "concurrent_samples"):
                for row in result.get(key, []):
                    writer.writerow({"profile": name, **row})
    with destinations[2].open("x", encoding="utf-8") as stream:
        stream.write(markdown(report))


def read_report(path):
    with path.open("rb") as stream:
        data = stream.read(8 * 1024 * 1024 + 1)
    if len(data) > 8 * 1024 * 1024:
        raise ValueError("Benchmark report exceeds read budget")
    result = json.loads(data)
    if not isinstance(result, dict):
        raise ValueError("Invalid benchmark report")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Reproducible KeyE benchmark suite with explicit evidence modes")
    sub = parser.add_subparsers(dest="command", required=True)
    bench = sub.add_parser("run")
    bench.add_argument("--mode", choices=("fixture", "live"), required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--profiles", nargs="+", choices=PROFILES, default=PROFILES)
    bench.add_argument("--repeats", type=int, choices=range(5, 11), default=5)
    bench.add_argument("--warmups", type=int, choices=(1, 2, 3), default=2)
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--tokens", type=int, choices=(32, 64, 96, 128), default=64)
    bench.add_argument("--concurrency", nargs="+", type=int, choices=(1, 2, 3, 4), default=(2, 4))
    bench.add_argument("--tuning", choices=("baseline", "compact", "chat", "agent"), default="baseline")
    bench.add_argument("--config", type=Path)
    bench.add_argument("--execute", action="store_true")
    bench.add_argument("--confirm-idle", action="store_true")
    comp = sub.add_parser("compare")
    comp.add_argument("baseline", type=Path)
    comp.add_argument("candidate", type=Path)
    comp.add_argument("--max-regression-percent", type=float, default=10.0)
    args = parser.parse_args(argv)
    previous = {}
    try:
        if args.command == "compare":
            result = compare_reports(read_report(args.baseline), read_report(args.candidate),
                                     max_regression=args.max_regression_percent)
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0 if result["pass"] else 1
        if (len(set(args.profiles)) != len(args.profiles) or len(set(args.concurrency)) != len(args.concurrency)
                or not 0 <= args.seed <= 2**31 - 11):
            raise ValueError("Profiles/concurrency must be unique and seed must be within budget")
        output_paths(args.output)
        if args.mode == "live" and sys.platform == "darwin":
            def expired(*_):
                raise TimeoutError("Benchmark wall-clock deadline exhausted or interrupted")
            previous = {sig: signal.signal(sig, expired) for sig in (signal.SIGALRM, signal.SIGTERM)}
            signal.setitimer(signal.ITIMER_REAL, MAX_WALL_SECONDS)
        report = run(args)
        write_reports(args.output, report)
        print(json.dumps({"status": report["status"], "mode": report["mode"], "output": str(args.output),
                          "reason": report.get("reason"), "promotion": False}))
        return 0 if report["status"] == "complete" else 2
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc), "promotion": False}), file=sys.stderr)
        return 2
    finally:
        if previous:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
