import hashlib
import io
import json
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

from .metrics import parse_timed_stream, sha256

ROOT = Path(__file__).resolve().parents[1]


class BusyError(Exception):
    pass


def fixture_adapter(profile):
    return FixtureAdapter(profile)


class FixtureAdapter:
    def __init__(self, profile):
        self.profile = profile
        self.lock = threading.Lock()
        self.model_sha256 = sha256("fixture-only:" + profile)
        self.context = 2048
        self.threads = None

    def request(self, prompt, *, seed, max_tokens, deadline):
        if not self.lock.acquire(blocking=False):
            raise BusyError("Fixture one-slot admission busy")
        try:
            if time.monotonic() >= deadline:
                raise TimeoutError("Fixture deadline exhausted")
            time.sleep(.005)
            raw = b'data: {"content":"fixture reply","stop":false}\n\n'
            row = {"stop": True, "timings": {"prompt_n": 12, "predicted_n": min(16, max_tokens),
                   "prompt_per_second": 100.0, "predicted_per_second": 20.0}}
            raw += b"data: " + json.dumps(row).encode() + b"\n\n"
            ticks = iter((0.010, 0.025, 0.028, 0.05, 0.055, 0.06, 0.075))
            metrics = parse_timed_stream(io.BytesIO(raw), 0.0, 10.0, max_tokens=max_tokens, clock=lambda: next(ticks))
            return metrics
        finally:
            self.lock.release()

    def memory(self):
        return unavailable_memory("Offline fixture: no native process or GPU")


def unavailable_memory(reason):
    return {"peak_rss_bytes": None, "rss_available": False, "rss_samples": 0, "rss_reason": reason,
            "peak_vram_bytes": None, "vram_available": False, "vram_reason": reason}


class RssSampler:
    def __init__(self, process):
        self.process = process
        self.stop_event = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(3)
        if self.thread.is_alive():
            raise RuntimeError("RSS sampler did not stop")

    def _sample(self):
        while not self.stop_event.is_set():
            if self.process.poll() is not None:
                return
            try:
                data = subprocess.check_output(["/bin/ps", "-o", "rss=", "-p", str(self.process.pid)], text=True, timeout=2).strip()
                if data.isdigit():
                    self.samples.append(int(data) * 1024)
            except (OSError, subprocess.SubprocessError):
                pass
            self.stop_event.wait(.1)

    def memory(self):
        report = unavailable_memory("No attributable GPU VRAM accounting on this qualified macOS runtime")
        if self.samples:
            report.update(peak_rss_bytes=max(self.samples), rss_available=True, rss_samples=len(self.samples),
                          rss_reason="Sampled native server process resident bytes after readiness; not OS high-water mark")
        else:
            report["rss_reason"] = "Native RSS sample unavailable"
        return report


def load_native_modules():
    for item in (ROOT / "src", ROOT / "packages", ROOT / "services", ROOT):
        sys.path.insert(0, str(item))
    from api.start_keye import launch_environment, local_path, read_config
    from orchestrator import gemma_backend
    from scripts.benchmark_native_tuning import idle, physical_cores
    return launch_environment, local_path, read_config, gemma_backend, idle, physical_cores


def native_hardware():
    if sys.platform != "darwin":
        raise ValueError("Actual benchmark blocked: only macOS has the qualified native memory guard")
    _, _, _, _, _, cores = load_native_modules()
    def sysctl(name):
        return subprocess.check_output(["/usr/sbin/sysctl", "-n", name], text=True, timeout=3).strip()
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "cpu": sysctl("machdep.cpu.brand_string"), "physical_cores": cores(), "ram_bytes": int(sysctl("hw.memsize"))}


class NativeAdapter:
    def __init__(self, provider, backend):
        self.provider = provider
        self.backend = backend
        self.model_sha256 = provider.expected_digest
        self.context = provider.context_window
        self.threads = provider.tuning.threads
        self.sampler = RssSampler(provider.process)
        self.sampler.start()

    def request(self, prompt, *, seed, max_tokens, deadline):
        if not self.provider.admission.acquire(blocking=False):
            raise BusyError("Native one-slot admission busy")
        conn = timer = None
        started = time.monotonic()
        try:
            self.backend.check_memory(self.backend.memory_snapshot())
            formatted = self.provider._json("POST", "/apply-template", {
                "messages": [{"role": "system", "content": self.backend.pinned_prompt()},
                             {"role": "user", "content": prompt}],
                "chat_template_kwargs": {"enable_thinking": False},
            }, deadline).get("prompt")
            if not isinstance(formatted, str) or not formatted:
                raise ValueError("Native benchmark prompt template unavailable")
            ids = self.provider._json("POST", "/tokenize", {
                "content": formatted, "add_special": True, "parse_special": True}, deadline).get("tokens")
            if (not isinstance(ids, list) or not ids or any(type(x) is not int or x < 0 for x in ids)
                    or len(ids) + max_tokens + 16 > min(self.context, 2048)):
                raise ValueError("Native benchmark prompt outside common context budget")
            conn = self.provider._connection(deadline)
            timer = threading.Timer(max(0, deadline - time.monotonic()), self.provider._abort, args=(conn.sock,))
            timer.daemon = True
            timer.start()
            body = json.dumps({"prompt": ids, "n_predict": max_tokens, "temperature": 0, "seed": seed,
                               "id_slot": 0, "cache_prompt": False, "stream": True}).encode()
            conn.request("POST", "/completion", body, self.provider._headers())
            response = conn.getresponse()
            if response.status != 200:
                raise ValueError("Native completion rejected")
            metrics = parse_timed_stream(response, started, deadline, max_tokens=max_tokens)
            self.backend.check_memory(self.backend.memory_snapshot())
            return metrics
        finally:
            if timer is not None:
                timer.cancel()
            if conn is not None:
                conn.close()
            self.provider.admission.release()

    def memory(self):
        return self.sampler.memory()


@contextmanager
def live_adapter(profile, config, tuning):
    launch_environment, local_path, read_config, backend, idle, _ = load_native_modules()
    idle()
    home = Path.home()
    config_path = local_path(str(config or home / ".config/keye/launcher.json"), "Launcher configuration")
    if config_path.resolve().is_relative_to(ROOT):
        raise ValueError("Launcher configuration must stay outside the repository")
    base = dict(os.environ)
    if base.get("KEYE_GEMMA_BACKBONE"):
        explicit = base.get("KEYE_GEMMA_FULL_Q4" if profile == "full-q4" else "KEYE_GEMMA_FULL_Q5")
        if explicit is None:
            raise ValueError("Set per-profile KEYE_GEMMA_FULL_Q4/Q5 paths for the paired suite; omit generic backbone override")
        base.pop("KEYE_GEMMA_BACKBONE", None)
    env = launch_environment(profile, base, home, read_config(config_path, optional=config is None))
    server = Path(env["KEYE_GEMMA_SERVER"])
    ple = Path(env["KEYE_GEMMA_PLE"])
    state = Path(tempfile.mkdtemp(prefix="benchmark-suite-", dir=env["KEYE_GEMMA_STATE_DIR"]))
    provider = adapter = None
    try:
        provider = backend.NativeGemmaBackend.start(state=state, server=server,
            backbone=Path(env["KEYE_GEMMA_BACKBONE"]), ple=ple, profile=profile, tuning_mode=tuning)
        adapter = NativeAdapter(provider, backend)
        with server.open("rb") as stream:
            adapter.native_binary_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        adapter.ple_sha256 = backend.PLE_SHA
        adapter.native_revision = backend.NATIVE_COMMIT
        yield adapter
    finally:
        try:
            if adapter is not None:
                adapter.sampler.stop()
        finally:
            if provider is not None:
                provider.close()
                if provider.process.poll() is None:
                    raise RuntimeError("Native benchmark cleanup unconfirmed")
            state.rmdir()
