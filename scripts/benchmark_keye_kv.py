"""Opt-in isolated Intel Mac KV-cache diagnostic, not release evidence."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import statistics
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request

if __package__:
    from . import benchmark_keye_cpu as cpu
else:
    import benchmark_keye_cpu as cpu

PIN = "c8bde83fc841d77fb08ee4a6f51fb184e1bb61bd08287359a370fa4ca2111d9d"
MANIFEST = Path("manifests/registry.ollama.ai/library/keye-v1-tuned/latest")
MANIFEST_V2 = Path("manifests-v2/ollama.com/library/keye-v1-tuned/latest")
OPTIONS = {**cpu.OPTIONS, "num_ctx": 4096}
CACHE_TYPES = ("f16", "q8_0")
MAX_SECONDS = 900
MAX_LOG_BYTES = 2 * 1024**2
PRODUCTION_PORT = 11434
CLASSIFICATION = "LOCAL_KV_CACHE_DIAGNOSTIC_NOT_RELEASE_EVIDENCE"
CACHE_LINE = re.compile(
    r"llama_kv_cache:\s+size =\s*(\d+\.\d+) MiB \(\s*(\d+) cells,\s*(\d+) layers,"
    r"\s*(\d+)/(\d+) seqs\), K \((\w+)\):\s*(\d+\.\d+) MiB, V \((\w+)\):\s*(\d+\.\d+) MiB"
)
LEGACY_LINE = re.compile(
    r"llama_(?:new_context_with_model|context):\s+KV self size\s*=\s*(\d+\.\d+) MiB,"
    r" K \((\w+)\):\s*(\d+\.\d+) MiB, V \((\w+)\):\s*(\d+\.\d+) MiB"
)


def workload():
    records = "\n".join(f"ITEM-{i:03d} | synthetic shelf {i % 7} | TAG-{1000 + i * 17}"
                        for i in range(1, 49))
    short = "For a synthetic test, reply with exactly BLUE-731 and nothing else."
    medium = f"Synthetic inventory records:\n{records}\nReturn only the TAG for ITEM-037."
    return [("cold_short", short, "BLUE-731"),
            ("resident_inventory", medium, "TAG-1629"),
            ("resident_repeat", medium, "TAG-1629")]


@contextmanager
def time_limit(deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("diagnostic time budget exhausted")
    def expired(*_):
        raise TimeoutError("diagnostic time budget exhausted")
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def call(port, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/api/{path}", data,
                                     {"Content-Type": "application/json"})
    return cpu.local_opener().open(request, timeout=100 if path == "chat" else 5)


def get(port, path, payload=None):
    with call(port, path, payload) as response:
        raw = response.read(1024 * 1024 + 1)
    if len(raw) > 1024 * 1024:
        raise ValueError("oversized metadata")
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("invalid metadata")
    return result


def verify_tag(port):
    models = get(port, "tags").get("models")
    if not isinstance(models, list):
        raise ValueError("invalid inventory")
    matches = [m for m in models if isinstance(m, dict) and m.get("name") == cpu.TAG]
    if (len(matches) != 1 or matches[0].get("digest") != cpu.DIGEST
            or matches[0].get("remote_model") or matches[0].get("remote_host")):
        raise ValueError("pinned local tag unavailable or changed")
    info = get(port, "show", {"model": cpu.TAG})
    if info.get("remote_model") or info.get("remote_host"):
        raise ValueError("remote model rejected")


def models(port):
    rows = get(port, "ps").get("models")
    if not isinstance(rows, list) or not all(isinstance(m, dict) for m in rows):
        raise ValueError("invalid resident inventory")
    return rows


def verify_idle():
    if models(PRODUCTION_PORT):
        raise ValueError("existing daemon has resident model(s); wait for idle, do not unload")


def verify_resident(port, expected):
    rows = models(port)
    if not expected and not rows:
        return None
    if not expected or len(rows) != 1:
        raise ValueError("unexpected cold/resident state")
    row = rows[0]
    if (row.get("name") != cpu.TAG or row.get("digest") != cpu.DIGEST
            or type(row.get("size_vram")) is not int or row["size_vram"] != 0
            or row.get("context_length") != OPTIONS["num_ctx"]
            or row.get("remote_model") or row.get("remote_host")):
        raise ValueError("actual CPU-only 4K residency not established")
    return row


def stage_models(source, target):
    layouts = [layout for layout in (MANIFEST, MANIFEST_V2) if (source / layout).is_file()]
    if not layouts:
        raise ValueError("installed pinned manifest missing in supported layouts")
    for layout in layouts:
        manifest = (source / layout).resolve(strict=True)
        if not manifest.is_relative_to(source.resolve()):
            raise ValueError("invalid local manifest path")
        with manifest.open("rb") as f:
            raw = f.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024 or hashlib.sha256(raw).hexdigest() != cpu.DIGEST:
            raise ValueError("installed manifest digest mismatch")
    data = json.loads(raw)
    descriptors = [data["config"], *data["layers"]]
    digests = {row["digest"] for row in descriptors}
    if ("sha256:" + PIN not in digests or not 1 <= len(digests) <= 32
            or any(not re.fullmatch(r"sha256:[0-9a-f]{64}", value) for value in digests)):
        raise ValueError("pinned GGUF or referenced blobs invalid")
    blobs = {}
    total = 0
    for digest in sorted(digests):
        name = digest.replace(":", "-")
        blob = (source / "blobs" / name).resolve(strict=True)
        if not blob.is_file() or not blob.is_relative_to((source / "blobs").resolve()):
            raise ValueError("invalid local blob path")
        size = blob.stat().st_size
        total += size
        if total > 4 * 1024**3:
            raise ValueError("artifact verification exceeds byte budget")
        blobs[digest] = (blob, size)
    if shutil.disk_usage(target).free < total + 1024**3:
        raise ValueError("insufficient disk for isolated artifact copies plus 1 GiB reserve")
    (target / "blobs").mkdir()
    for digest, (blob, size) in blobs.items():
        copied = target / "blobs" / digest.replace(":", "-")
        written = 0
        with blob.open("rb") as source_file, copied.open("xb") as destination:
            while part := source_file.read(1024 * 1024):
                written += len(part)
                if written > size:
                    raise ValueError("source blob grew during copy")
                destination.write(part)
        if written != size:
            raise ValueError("source blob shrank during copy")
        with copied.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest[7:]:
                raise ValueError("copied blob digest mismatch")
        copied.chmod(0o400)
    for layout in layouts:
        (target / layout).parent.mkdir(parents=True)
        (target / layout).write_bytes(raw)


def observed_cache(log, requested):
    observations = []
    for match in CACHE_LINE.finditer(log):
        total, cells, layers, slots, streams, kt, ks, vt, vs = match.groups()
        if (cells, layers, slots, streams) != ("4096", "36", "1", "1"):
            raise ValueError("unexpected KV geometry")
        observations.append((float(total), kt, float(ks), vt, float(vs), match.group(0)))
    for match in LEGACY_LINE.finditer(log):
        total, kt, ks, vt, vs = match.groups()
        observations.append((float(total), kt, float(ks), vt, float(vs), match.group(0)))
    if not observations:
        raise ValueError("actual cache allocation log unavailable")
    first = observations[0][:5]
    if any(x[:5] != first for x in observations):
        raise ValueError("inconsistent cache allocations")
    total, kt, ks, vt, vs = first
    if kt != requested or vt != requested or ks <= 0 or vs <= 0 or abs(total - ks - vs) > .02:
        raise ValueError("actual cache type or memory inconsistent with request")
    return {"observed_type_k": kt, "observed_type_v": vt, "kv_mib": total,
            "key_mib": ks, "value_mib": vs, "allocation_log": observations[0][5]}


def environment(port, store, cache):
    env = {k: os.environ[k] for k in ("PATH", "TMPDIR", "LANG", "LC_ALL") if k in os.environ}
    return {**env, "HOME": str(store), "OLLAMA_HOST": f"127.0.0.1:{port}", "OLLAMA_MODELS": str(store),
            "OLLAMA_CONTEXT_LENGTH": "4096", "OLLAMA_NUM_PARALLEL": "1",
            "OLLAMA_MAX_LOADED_MODELS": "1", "OLLAMA_MAX_QUEUE": "1",
            "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": cache,
            "OLLAMA_NO_CLOUD": "1", "OLLAMA_NOPRUNE": "1"}


def memory_snapshot():
    def output(*args):
        return subprocess.check_output(args, text=True, timeout=3)
    free = re.search(r"System-wide memory free percentage:\s*(\d+)%", output("/usr/bin/memory_pressure", "-Q"))
    swap = re.search(r"used\s*=\s*([\d.]+)M", output("/usr/sbin/sysctl", "-n", "vm.swapusage"))
    if not free or not swap:
        raise ValueError("host pressure or swap evidence unavailable")
    result = {"host_free_percent": int(free[1]), "host_swap_used_mib": float(swap[1])}
    if result["host_free_percent"] < 30:
        raise ValueError("host pressure below diagnostic free-memory floor")
    return result


def assert_memory(before, after):
    if after["host_swap_used_mib"] - before["host_swap_used_mib"] > 128:
        raise ValueError("host swap growth exceeds diagnostic safety limit")


def port_for_trial():
    for _ in range(5):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            if port != PRODUCTION_PORT:
                return port
    raise ValueError("could not reserve non-production diagnostic port")

def owned_listener(process, port):
    probe = subprocess.run(["/usr/sbin/lsof", "-nP", "-a", "-p", str(process.pid),
                            f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpn"],
                           capture_output=True, text=True, timeout=3)
    lines = probe.stdout.splitlines()
    return (probe.returncode == 0 and [line for line in lines if line.startswith("p")] == [f"p{process.pid}"]
            and {line for line in lines if line.startswith("n")} == {f"n127.0.0.1:{port}"})


def stop_process_group(process):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            break
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            continue
        if sig == signal.SIGTERM:
            continue
    process.wait(timeout=3)
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            os.killpg(process.pid, 0)
        except ProcessLookupError:
            return
        time.sleep(.1)
    raise ValueError("trial process group did not exit; stop diagnostics")


@contextmanager
def owned_trial(binary, store, cache, port, log):
    cancelled = False
    process = None

    def defer(*_):
        nonlocal cancelled
        cancelled = True

    def checkpoint():
        if cancelled:
            raise KeyboardInterrupt("diagnostic cancelled")

    previous = {sig: signal.signal(sig, defer) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        checkpoint()
        wrapper = ("import os,resource,sys;"
                   f"resource.setrlimit(resource.RLIMIT_FSIZE,({MAX_LOG_BYTES},{MAX_LOG_BYTES}));"
                   "os.execve(sys.argv[1],sys.argv[1:],os.environ)")
        process = subprocess.Popen([sys.executable, "-B", "-c", wrapper, binary, "serve"],
                                   env=environment(port, store, cache), stdout=log, stderr=log,
                                   start_new_session=True)
        checkpoint()
        yield process, checkpoint
    finally:
        try:
            if process is not None:
                stop_process_group(process)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    checkpoint()


class CapturedReply:
    def __init__(self, response, checkpoint):
        self.response = response
        self.checkpoint = checkpoint
        self.text = []
        self.chars = 0

    def readline(self, limit):
        self.checkpoint()
        raw = self.response.readline(limit)
        if raw and len(raw) < limit:
            frame = json.loads(raw)
            message = frame.get("message", {}) if isinstance(frame, dict) else {}
            content = message.get("content", "") if isinstance(message, dict) else ""
            if isinstance(content, str):
                self.chars += len(content)
                if self.chars > 8192:
                    raise ValueError("answer exceeds diagnostic capture limit")
                self.text.append(content)
        return raw


def sample(port, case, system, deadline, resident, baseline, checkpoint, verify_listener):
    name, prompt, expected = case
    verify_idle()
    verify_tag(port)
    verify_resident(port, resident)
    before = memory_snapshot()
    assert_memory(baseline, before)
    checkpoint()
    started = time.monotonic()
    with call(port, "chat", {"model": cpu.TAG, "messages": [{"role": "system", "content": system},
             {"role": "user", "content": prompt}], "stream": True, "think": False,
             "keep_alive": "120s", "options": OPTIONS}) as reply:
        captured = CapturedReply(reply, checkpoint)
        row = cpu.read_stream(captured, started, deadline)
    elapsed = (time.monotonic() - started) * 1000
    checkpoint()
    verify_listener()
    verify_resident(port, True)
    verify_tag(port)
    verify_idle()
    after = memory_snapshot()
    assert_memory(before, after)
    assert_memory(baseline, after)
    return {**row, "case_id": name, "prompt_sha256": cpu.sha(prompt), "resident_at_start": resident,
            "total_ms": elapsed, "memory_before": before, "memory_after": after,
            "quality_pass": row["finish"] == "stop" and "".join(captured.text).strip() == expected}


def trial(binary, store, cache, system, deadline, point, baseline):
    port = port_for_trial()
    with tempfile.TemporaryFile() as log, owned_trial(binary, store, cache, port, log) as (process, checkpoint):
        def verify_listener():
            if not owned_listener(process, port):
                raise ValueError("isolated listener ownership lost")

        with time_limit(min(deadline, time.monotonic() + 20)):
            while not owned_listener(process, port):
                checkpoint()
                if process.poll() is not None:
                    raise ValueError("isolated daemon exited")
                time.sleep(.2)
            point["version"] = get(port, "version").get("version")
            if not point["version"]:
                raise ValueError("isolated server version unavailable")
            verify_tag(port)
            verify_resident(port, False)
        for index, case in enumerate(workload()):
            with time_limit(min(deadline, time.monotonic() + 120)):
                checkpoint()
                verify_listener()
                row = sample(port, case, system, deadline, bool(index), baseline, checkpoint, verify_listener)
                point["rows"].append(row)
                offset = log.tell()
                if offset >= MAX_LOG_BYTES:
                    raise ValueError("diagnostic log reached file-size limit")
                cache_log = os.pread(log.fileno(), offset, 0).decode("utf-8", "replace")
                point["cache"] = observed_cache(cache_log, cache)


def summarize(points):
    if any(len(point["rows"]) != len(workload()) or "cache" not in point for point in points):
        return None
    baseline, candidate = points
    if baseline["version"] != candidate["version"]:
        raise ValueError("server versions differ")
    for a, b in zip(baseline["rows"], candidate["rows"]):
        if any(a[k] != b[k] for k in ("case_id", "prompt_sha256", "resident_at_start")):
            raise ValueError("paired workloads differ")
    mem0, mem1 = baseline["cache"]["kv_mib"], candidate["cache"]["kv_mib"]
    pairs = [{"case_id": a["case_id"], "total_ms_delta_q8_minus_f16": b["total_ms"] - a["total_ms"],
              "ttft_ms_delta_q8_minus_f16": b["ttft_ms"] - a["ttft_ms"],
              "answer_hash_matches": a["answer_sha256"] == b["answer_sha256"],
              "both_quality_pass": a["quality_pass"] and b["quality_pass"]}
             for a, b in zip(baseline["rows"], candidate["rows"])]
    return {"kv_reduction_percent": 100 * (mem0 - mem1) / mem0, "pairs": pairs,
            "median_total_ms_delta": statistics.median(p["total_ms_delta_q8_minus_f16"] for p in pairs),
            "all_quality_pass": all(p["both_quality_pass"] for p in pairs),
            "decision": "diagnostic only; no deployment or quality gate recommendation"}


def run(source, budget):
    start = time.monotonic()
    deadline = start + budget
    points = [{"requested_cache": t, "rows": []} for t in CACHE_TYPES]
    result = {"classification": CLASSIFICATION, "status": "blocked", "model": cpu.TAG,
              "flash_attention": "requested; effective flag not independently exposed",
              "model_digest": cpu.DIGEST, "artifact_sha256": PIN, "options": OPTIONS,
              "points": points, "budget_seconds": budget}
    try:
        with time_limit(deadline):
            if (platform.system(), platform.machine()) != ("Darwin", "x86_64"):
                raise ValueError("requires the target Intel macOS host")
            if int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=3)) < 16 * 1024**3:
                raise ValueError("requires at least 16 GiB RAM")
            binary = shutil.which("ollama")
            if not binary:
                raise ValueError("Ollama unavailable")
            binary = str(Path(binary).resolve(strict=True))
            verify_idle()
            verify_tag(PRODUCTION_PORT)
            baseline = memory_snapshot()
            result["host_baseline"] = baseline
            system = cpu.SYSTEM.read_text().strip()
            result["system_sha256"] = cpu.sha(system)
        with tempfile.TemporaryDirectory(prefix="keye-kv-") as directory:
            store = Path(directory)
            with time_limit(deadline):
                stage_models(source, store)
            for point in points:
                with time_limit(deadline):
                    verify_idle()
                    assert_memory(baseline, memory_snapshot())
                trial(binary, store, point["requested_cache"], system, deadline, point, baseline)
                with time_limit(deadline):
                    point["post_teardown_memory"] = memory_snapshot()
                    assert_memory(baseline, point["post_teardown_memory"])
        result["comparison"] = summarize(points)
        result["status"] = "complete" if result["comparison"] else "blocked"
    except (OSError, ValueError, TypeError, KeyError, AttributeError, http.client.HTTPException, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        result["blocker"] = f"{type(exc).__name__}: {exc}" if type(exc) in (ValueError, TimeoutError) else type(exc).__name__
    result["elapsed_seconds"] = time.monotonic() - start
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--confirm-idle", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--models-dir", type=Path, default=Path.home() / ".ollama/models")
    parser.add_argument("--budget-seconds", type=int, default=MAX_SECONDS)
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"status": "NOT_EXECUTED", "options": OPTIONS, "cache_types": CACHE_TYPES,
                          "samples_per_type": len(workload()), "model_digest": cpu.DIGEST}))
        return 0
    if not args.confirm_idle or not args.output or not 1 <= args.budget_seconds <= MAX_SECONDS:
        parser.error("--confirm-idle, --output and a 1–900 second budget are required")
    path = args.output.resolve()
    if path.is_relative_to(cpu.ROOT):
        parser.error("output must be outside the repository")
    lock_path = Path(tempfile.gettempdir()) / f"keye-kv-cache-{os.getuid()}.lock"
    with os.fdopen(os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600), "w") as lock:
        if not stat.S_ISREG(os.fstat(lock.fileno()).st_mode) or os.fstat(lock.fileno()).st_uid != os.getuid():
            parser.error("diagnostic lock must be an owned regular file")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as sink:
            def interrupted(*_):
                raise KeyboardInterrupt
            previous = signal.signal(signal.SIGTERM, interrupted)
            try:
                result = run(args.models_dir.resolve(), args.budget_seconds)
                json.dump(result, sink, indent=2)
                sink.write("\n")
            finally:
                signal.signal(signal.SIGTERM, previous)
    print(result["status"], result.get("blocker", "diagnostic recorded"))
    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
