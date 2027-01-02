from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import secrets
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from types import MappingProxyType
from pathlib import Path

from context.builder import ContextBudgetExceeded
from context.history import history_pair_to_drop

from .ollama_backend import ModelUnavailableError
from .candidate_constraints import generation_fields
from .native_tuning import DRAFT_SHA256, DRAFT_SIZE, GIB, NativeTuning, selected_mode, verify_context

ROOT = Path(__file__).resolve().parents[2]
BACKEND = "gemma-native"
MODEL = "keye-gemma-e2b-candidate"
NATIVE_COMMIT = "9bee005"
BACKBONE_SIZE = 1499917184
BACKBONE_SHA = "bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a"
PLE_SIZE = 4697622144
PLE_SHA = "bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9"
PROMPT_SHA = "623a59cf887e6e8f8a3b71f58f2ab3034e75c27412cdac4bdad2beda0db4a51d"
CONTEXT = 2048
OUTPUT = 512
MAX_WIRE = 1048576
MAX_LINE = 65536
MAX_BODY = 32768


def native_body_limit(context_window):
    return context_window * 4 if context_window in {32768, 65536} else MAX_BODY


@dataclass(frozen=True)
class CandidateProfile:
    adapter_id: str
    size: int
    digest: str


PROFILES = MappingProxyType({
    "pilot-q4": CandidateProfile("reviewed-2070-candidate", BACKBONE_SIZE, BACKBONE_SHA),
    "full-q4": CandidateProfile("reviewed-25000-candidate-q4", 1499911200,
                                "1a5ebdb1acced20c49717fe9111462562b95363ac9855029e94a24aea5a6d4f6"),
    "full-q5": CandidateProfile("reviewed-25000-candidate-q5", 1700549664,
                                "6c3b7c99c838dbc0549faa591719f6e0f8a3fd5b55bf90d0891e9eeab2a7b8bc"),
})


def candidate_profile(name):
    if not isinstance(name, str) or name not in PROFILES:
        raise fail("Unknown native Gemma candidate profile")
    return PROFILES[name]


def verify_artifacts(backbone, ple, profile="pilot-q4"):
    selected = candidate_profile(profile)
    validate_file(backbone, selected.size, selected.digest)
    validate_file(ple, PLE_SIZE, PLE_SHA)
    return selected


def fail(message):
    return ModelUnavailableError(message, retryable=False)


def required_path(name):
    value = os.environ.get(name, "")
    path = Path(value).expanduser()
    if not value or not path.is_absolute() or path.is_symlink():
        raise fail(f"{name} must identify an absolute, non-symlink local path")
    return path.resolve(strict=True)


def validate_file(path, expected_size=None, expected_hash=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.getuid()
                or before.st_mode & 0o022):
            raise fail("Native artifact must be a regular, owner-controlled file")
        if expected_size is not None and before.st_size != expected_size:
            raise fail("Native artifact size mismatch")
        if expected_hash is not None and hashlib.file_digest(stream, "sha256").hexdigest() != expected_hash:
            raise fail("Native artifact digest mismatch")
        after = path.stat()
        if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns):
            raise fail("Native artifact changed while it was verified")


def pinned_prompt():
    value = (ROOT / "src/prompts/keye_system_v1.md").read_bytes()
    if hashlib.sha256(value).hexdigest() != PROMPT_SHA:
        raise fail("Candidate prompt digest mismatch")
    return value.decode("utf-8").strip()


def private_state():
    path = required_path("KEYE_GEMMA_STATE_DIR")
    info = path.stat()
    if (path.is_relative_to(ROOT) or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise fail("Native state directory must be outside the repository and owner-only")
    return Path(tempfile.mkdtemp(prefix="gemma-session-", dir=path))


def memory_snapshot():
    if sys.platform != "darwin":
        raise fail("This candidate has a verified memory guard only on macOS")
    free = subprocess.check_output(["/usr/bin/memory_pressure", "-Q"], text=True, timeout=3)
    swap = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True, timeout=3)
    free_match = re.search(r"System-wide memory free percentage:\s*(\d+)%", free)
    swap_match = re.search(r"used\s*=\s*([\d.]+)M", swap)
    if not free_match or not swap_match:
        raise fail("Native memory evidence unavailable")
    return int(free_match[1]), float(swap_match[1])


def check_memory(snapshot, startup=False):
    free, swap = snapshot
    if free < (55 if startup else 30) or swap > 128:
        raise fail("Candidate paused to protect host memory; no model fallback")


def owned_listener(process, port):
    if process.poll() is not None:
        return False
    probe = subprocess.run(
        ["/usr/sbin/lsof", "-nP", "-a", "-p", str(process.pid),
         f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpn"],
        capture_output=True, text=True, timeout=3,
    )
    lines = probe.stdout.splitlines()
    return (probe.returncode == 0
            and [line for line in lines if line.startswith("p")] == [f"p{process.pid}"]
            and {line for line in lines if line.startswith("n")} == {f"n127.0.0.1:{port}"})


def native_env():
    return {key: os.environ[key] for key in ("PATH", "TMPDIR", "LANG", "LC_ALL") if key in os.environ}


def normalize_messages(messages):
    if not isinstance(messages, list) or not 2 <= len(messages) <= 65:
        raise fail("Invalid candidate messages")
    for index, row in enumerate(messages):
        if (not isinstance(row, dict) or set(row) != {"role", "content"}
                or row["role"] not in ({"system"} if index == 0 else {"user", "assistant"})
                or not isinstance(row["content"], str) or not row["content"].strip()):
            raise fail("Invalid candidate messages")
    result = [dict(messages[0])]
    for row in messages[1:]:
        if len(result) == 1 and row["role"] == "assistant":
            continue
        if row["role"] == result[-1]["role"]:
            result[-1]["content"] += "\n\n" + row["content"]
        else:
            result.append(dict(row))
    if len(result) < 2 or result[-1]["role"] != "user":
        raise fail("Candidate requires a final user turn")
    return result


def parse_stream(response, budget, deadline, *, context_window=CONTEXT):
    total = 0
    parts = []
    finish = usage = None
    terminated = False
    while time.monotonic() < deadline:
        line = response.readline(MAX_LINE + 1)
        total += len(line)
        if len(line) > MAX_LINE or total > MAX_WIRE:
            raise fail("Candidate stream exceeds wire budget")
        if not line:
            break
        if not line.startswith(b"data:"):
            if line.strip():
                raise fail("Unexpected candidate stream frame")
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            terminated = True
            break
        event = json.loads(data)
        if (not isinstance(event, dict) or event.get("model") != MODEL
                or not isinstance(event.get("choices"), list) or len(event["choices"]) > 1):
            raise fail("Unexpected candidate response identity or shape")
        if event.get("usage") is not None:
            if usage is not None or finish is None or event["choices"]:
                raise fail("Invalid candidate usage frame")
            usage = event["usage"]
        for choice in event["choices"]:
            if not isinstance(choice, dict) or choice.get("index") != 0 or finish is not None:
                raise fail("Unexpected candidate choice")
            delta = choice.get("delta")
            if (not isinstance(delta, dict) or set(delta) - {"role", "content"}
                    or delta.get("role", "assistant") != "assistant"):
                raise fail("Unexpected candidate output channel")
            value = delta.get("content")
            if value is not None and not isinstance(value, str):
                raise fail("Invalid candidate text")
            if value:
                parts.append(value)
                yield {"kind": "delta", "text": value}
            if choice.get("finish_reason") is not None:
                finish = choice["finish_reason"]
    if (not terminated or finish not in {"stop", "length"} or not isinstance(usage, dict)
            or any(type(usage.get(k)) is not int or usage[k] < 1
                   for k in ("prompt_tokens", "completion_tokens"))
            or usage["completion_tokens"] > budget or
            usage["prompt_tokens"] + usage["completion_tokens"] > context_window or not parts):
        raise fail("Incomplete candidate response")
    yield {"kind": "done", "text": "".join(parts), "finish_reason": finish,
           "prompt_tokens": usage["prompt_tokens"], "completion_tokens": usage["completion_tokens"]}


class NativeGemmaBackend:
    model = MODEL
    model_id = "model-one"
    timeout_seconds = 100.0
    context_window = CONTEXT
    max_output_tokens = OUTPUT
    cpu_profile = None
    long_code_enabled = False

    def __init__(self, process, port, key, profile="pilot-q4", *, tuning=None):
        self._candidate = candidate_profile(profile)
        self.tuning = tuning
        self.context_window = tuning.context if tuning is not None else CONTEXT
        self.process = process
        self.port = port
        self.host = f"http://127.0.0.1:{port}"
        self.key = key
        self.closed = threading.Event()
        self.shutdown_lock = threading.Lock()
        self.admission = threading.Lock()
        self.watcher = None
        self.call_count = self.network_calls = 0

    @property
    def expected_digest(self):
        return self._candidate.digest

    @property
    def adapter_id(self):
        return self._candidate.adapter_id

    @classmethod
    def start(cls, *, state, server, backbone, ple, profile="pilot-q4", tuning_mode=None, draft_path=None):
        pinned_prompt()
        check_memory(memory_snapshot(), startup=True)
        verify_artifacts(backbone, ple, profile)
        validate_file(server)
        version = subprocess.run([str(server), "--version"], capture_output=True, text=True,
                                 timeout=5, env=native_env(), check=True)
        if not re.search(rf"\bcommit {NATIVE_COMMIT}\b", version.stdout + version.stderr):
            raise fail("Native server revision is not the verified candidate revision")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        key = secrets.token_urlsafe(32)
        key_path = state / "native.key"
        fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "w") as stream:
            stream.write(key + "\n")
        process = None
        instance = None
        try:
            cores = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.physicalcpu"],
                                                text=True, timeout=3))
            try:
                mode = selected_mode() if tuning_mode is None else tuning_mode
                if tuning_mode is None and os.environ.get("KEYE_GEMMA_MTP_DRAFT"):
                    draft_path = required_path("KEYE_GEMMA_MTP_DRAFT")
                if draft_path is not None:
                    draft_path = Path(draft_path)
                    if (profile not in {"full-q4", "full-q5"} or mode in {"baseline", "local-long"}
                            or not draft_path.is_absolute() or draft_path.is_symlink()
                            or draft_path.resolve().is_relative_to(ROOT)):
                        raise ValueError("Draft requires an explicit tuned full-candidate profile and private local path")
                    validate_file(draft_path, DRAFT_SIZE, DRAFT_SHA256)
                ram = None
                snapshot = memory_snapshot()
                if mode in {"local-long", "chat", "agent"} or draft_path is not None:
                    ram = int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"],
                                                      text=True, timeout=3))
                def select_with_headroom(free_percent):
                    selected = NativeTuning.select(mode, cores, ram_bytes=ram, free_percent=free_percent)
                    if draft_path is not None:
                        minimum = (18 if mode == "agent" else 14) * GIB
                        if ram < 24 * GIB or ram * free_percent < minimum * 100:
                            raise ValueError("Insufficient conservative headroom for the optional MTP drafter")
                    return selected

                tuning = select_with_headroom(snapshot[0])
                help_text = "" if mode in {"baseline", "local-long"} else subprocess.check_output(
                    [str(server), "--help"], text=True, stderr=subprocess.STDOUT, timeout=10, env=native_env())
                tuning_args = tuning.native_args(help_text, draft=draft_path)
            except (ValueError, OSError, subprocess.SubprocessError) as exc:
                raise fail("Native tuning preflight failed: " + str(exc)) from exc
            args = [str(server), "--model", str(backbone), "--shard", str(ple),
                    "--lazy-mode", "on", "--load-mode", "auto", "--host", "127.0.0.1",
                    "--port", str(port), *tuning_args,
                    "--parallel", "1", "--alias", MODEL,
                    "--reasoning", "off", "--reasoning-budget", "0", "--jinja",
                    "--no-webui", "--no-context-shift", "--log-disable", "--api-key-file", str(key_path)]
            final_snapshot = memory_snapshot()
            check_memory(final_snapshot, startup=True)
            try:
                select_with_headroom(final_snapshot[0])
            except ValueError as exc:
                raise fail("Native tuning preflight failed: " + str(exc)) from exc
            process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL, env=native_env())
            instance = cls(process, port, key, profile, tuning=tuning)
            end = time.monotonic() + 120
            while time.monotonic() < end:
                check_memory(memory_snapshot())
                if process.poll() is not None:
                    raise fail("Candidate server exited before readiness")
                try:
                    instance.probe()
                    break
                except (ModelUnavailableError, OSError):
                    time.sleep(.5)
            else:
                raise fail("Candidate readiness timed out")
            models = instance._json("GET", "/v1/models", None, time.monotonic() + 3)
            rows = models.get("data")
            if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict) or rows[0].get("id") != MODEL:
                raise fail("Unexpected native model inventory")
            if tuning.mode != "baseline":
                try:
                    verify_context(instance._json("GET", "/props", None, time.monotonic() + 3),
                                   tuning.context, draft=draft_path is not None)
                except ValueError as exc:
                    raise fail(str(exc)) from exc
            instance.watcher = threading.Thread(target=instance._watch_memory, daemon=True)
            instance.watcher.start()
            return instance
        except BaseException:
            if instance is not None:
                instance.close()
            elif process is not None:
                process.terminate()
                process.wait(timeout=3)
            raise
        finally:
            key_path.unlink(missing_ok=True)

    def _watch_memory(self):
        while not self.closed.wait(3):
            try:
                check_memory(memory_snapshot())
                if self.process.poll() is not None:
                    raise fail("Candidate server exited")
            except Exception:
                self.close()
                return

    def close(self):
        with self.shutdown_lock:
            if self.closed.is_set():
                return
            self.closed.set()
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=3)

    def _connection(self, deadline):
        if self.closed.is_set() or not owned_listener(self.process, self.port):
            raise fail("Candidate listener unavailable")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise fail("Candidate deadline exhausted")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=min(20., remaining))
        conn.connect()
        return conn

    def _json(self, method, path, payload, deadline):
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if body is not None and len(body) > native_body_limit(self.context_window) * 4:
            raise fail("Candidate request exceeds wire budget")
        conn = self._connection(deadline)
        sock = conn.sock
        timer = threading.Timer(max(0, deadline - time.monotonic()), self._abort, args=(sock,))
        timer.daemon = True
        timer.start()
        try:
            conn.request(method, path, body, self._headers())
            response = conn.getresponse()
            data = response.read(MAX_WIRE + 1)
            if response.status != 200 or len(data) > MAX_WIRE:
                raise fail("Candidate endpoint rejected request")
            result = json.loads(data)
            if not isinstance(result, dict):
                raise fail("Invalid candidate endpoint response")
            return result
        except (OSError, http.client.HTTPException, ValueError, UnicodeError) as exc:
            raise fail("Candidate local endpoint unavailable") from exc
        finally:
            timer.cancel()
            conn.close()

    @staticmethod
    def _abort(sock):
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def _headers(self):
        return {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}

    def probe(self, **_):
        result = self._json("GET", "/health", None, time.monotonic() + 3)
        if result.get("status") != "ok":
            raise fail("Candidate is not ready")
        return {"models": [{"name": MODEL}]}

    def _fit_native_context(self, rows, max_output_tokens, deadline):
        dropped_pairs = 0
        while True:
            formatted = self._json("POST", "/apply-template", {
                "messages": rows, "chat_template_kwargs": {"enable_thinking": False}}, deadline).get("prompt")
            if not isinstance(formatted, str) or not formatted:
                raise fail("Candidate template preflight failed")
            tokens = self._json("POST", "/tokenize", {
                "content": formatted, "add_special": True, "parse_special": True}, deadline).get("tokens")
            if not isinstance(tokens, list) or not tokens or any(type(t) is not int for t in tokens):
                raise fail("Candidate tokenizer preflight failed")
            if len(tokens) + max_output_tokens + 16 <= self.context_window:
                return rows, dropped_pairs
            index = history_pair_to_drop(rows[1:-1], rows[-1]["content"])
            if index is None or dropped_pairs >= 8:
                raise ContextBudgetExceeded("request exceeds candidate native token window")
            rows = rows[:index + 1] + rows[index + 3:]
            dropped_pairs += 1

    def stream(self, prompt, max_output_tokens, task="answer", messages=None, *, long_code=False, output_constraint=None):
        del prompt
        if (long_code or task != "answer" or type(max_output_tokens) is not int
                or not 1 <= max_output_tokens <= OUTPUT):
            raise fail("Unsupported candidate generation budget or task")
        rows = normalize_messages(messages)
        if rows[0]["content"] != pinned_prompt():
            raise fail("Unexpected candidate system prompt")
        try:
            fields = generation_fields(output_constraint)
        except ValueError as exc:
            raise fail("Unsupported candidate output constraint") from exc
        body = json.dumps({"model": MODEL, "messages": rows, "stream": True,
                           "stream_options": {"include_usage": True}, "temperature": 0,
                           "seed": 42, "max_tokens": max_output_tokens,
                           "chat_template_kwargs": {"enable_thinking": False}, **fields},
                          ensure_ascii=False).encode("utf-8")
        if len(body) > native_body_limit(self.context_window):
            raise fail("Candidate request exceeds wire budget")
        if not self.admission.acquire(blocking=False):
            raise fail("Candidate is busy")
        conn = timer = None
        try:
            check_memory(memory_snapshot())
            deadline = time.monotonic() + self.timeout_seconds
            rows, dropped_pairs = self._fit_native_context(rows, max_output_tokens, deadline)
            if dropped_pairs:
                body = json.dumps({**json.loads(body), "messages": rows}, ensure_ascii=False).encode("utf-8")
            conn = self._connection(deadline)
            timer = threading.Timer(max(0, deadline - time.monotonic()), self._abort, args=(conn.sock,))
            timer.daemon = True
            timer.start()
            self.call_count += 1
            self.network_calls += 1
            conn.request("POST", "/v1/chat/completions", body, self._headers())
            response = conn.getresponse()
            if response.status != 200:
                raise fail("Candidate generation rejected")
            for event in parse_stream(response, max_output_tokens, deadline, context_window=self.context_window):
                if self.closed.is_set():
                    raise fail("Candidate stopped")
                if event["kind"] == "done":
                    if dropped_pairs:
                        event["context_trimmed_pairs"] = dropped_pairs
                    check_memory(memory_snapshot())
                    if output_constraint == "roman" and not re.fullmatch(r"[A-Za-z][ -~\n\t]*", event["text"]):
                        raise fail("Candidate output violated Latin-script constraint")
                yield event
        except ContextBudgetExceeded:
            raise
        except (OSError, http.client.HTTPException, ValueError, UnicodeError) as exc:
            raise fail("Candidate stream failed") from exc
        finally:
            if timer is not None:
                timer.cancel()
            if conn is not None:
                conn.close()
            self.admission.release()

    def generate(self, prompt, max_output_tokens, task="answer", messages=None, *, long_code=False, output_constraint=None):
        terminal = None
        for event in self.stream(prompt, max_output_tokens, task, messages, long_code=long_code, output_constraint=output_constraint):
            if event["kind"] == "done":
                terminal = event
        if terminal is None:
            raise fail("Candidate generation incomplete")
        return {**terminal, "model_id": self.model_id, "task": task}
