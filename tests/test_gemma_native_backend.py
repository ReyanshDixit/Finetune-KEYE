import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages", ROOT / "services"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

_SPEC = importlib.util.spec_from_file_location("runtime_api_server_gemma", ROOT / "api/server.py")
_SERVER = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_SERVER)
build_runtime = _SERVER.build_runtime
make_server = _SERVER.make_server
from orchestrator.backend import resolve_backend
from orchestrator.gemma_backend import (
    BACKEND, BACKBONE_SHA, CONTEXT, MODEL, OUTPUT, NativeGemmaBackend, check_memory,
    normalize_messages, parse_stream, pinned_prompt, validate_file,
    candidate_profile, verify_artifacts, PLE_SIZE, PLE_SHA,
)
from orchestrator.models import load_catalog
from orchestrator.ollama_backend import ModelUnavailableError
from optimize_security import SecurityAudit


def frame(*, choice=None, usage=None, model=MODEL):
    result = {"model": model, "choices": [] if choice is None else [choice]}
    if usage is not None:
        result["usage"] = usage
    return b"data: " + json.dumps(result).encode() + b"\n\n"


def delta(text="hello", **extra):
    return {"index": 0, "delta": {"content": text, **extra}, "finish_reason": None}


def terminal(reason="stop"):
    return {"index": 0, "delta": {}, "finish_reason": reason}


def stream_bytes(*frames):
    return io.BytesIO(b"".join(frames))


def run_wire(data, cap=32):
    return list(parse_stream(data, cap, time.monotonic() + 10))


class GemmaNativeTests(unittest.TestCase):
    def test_explicit_backend_and_verified_model_prompt(self):
        with patch.dict(os.environ, {"MODEL_ONE_BACKEND": BACKEND}):
            self.assertEqual(resolve_backend(cli=True), BACKEND)
        self.assertTrue(pinned_prompt())
        self.assertEqual(CONTEXT, 2048)
        self.assertEqual(OUTPUT, 512)

    def test_full_profile_pins_distinct_exact_artifacts(self):
        expected = {
            "full-q4": (1499911200, "1a5ebdb1acced20c49717fe9111462562b95363ac9855029e94a24aea5a6d4f6"),
            "full-q5": (1700549664, "6c3b7c99c838dbc0549faa591719f6e0f8a3fd5b55bf90d0891e9eeab2a7b8bc"),
        }
        for name, (size, digest) in expected.items():
            with self.subTest(name=name):
                selected = candidate_profile(name)
                self.assertEqual((selected.size, selected.digest), (size, digest))
                with patch("orchestrator.gemma_backend.validate_file") as validate:
                    self.assertEqual(verify_artifacts("backbone", "ple", name), selected)
                    self.assertEqual(validate.call_args_list[0].args, ("backbone", size, digest))
                    self.assertEqual(validate.call_args_list[1].args, ("ple", PLE_SIZE, PLE_SHA))
                provider = NativeGemmaBackend(Mock(), 60000, "test-key", name)
                self.assertEqual(provider.expected_digest, digest)
                self.assertEqual(provider.adapter_id, selected.adapter_id)
        with patch("orchestrator.gemma_backend.validate_file") as validate:
            with self.assertRaises(ModelUnavailableError):
                verify_artifacts("backbone", "ple", "unknown")
            validate.assert_not_called()

    def test_verify_only_entry_point_rejects_wrong_full_backbone(self):
        with tempfile.TemporaryDirectory() as folder:
            artifact = Path(folder) / "wrong.gguf"
            artifact.write_bytes(b"not a model")
            env = {**os.environ, "KEYE_GEMMA_BACKBONE": str(artifact),
                   "KEYE_GEMMA_PLE": str(artifact), "PYTHONDONTWRITEBYTECODE": "1"}
            env.pop("KEYE_GEMMA_SERVER", None)
            env.pop("KEYE_GEMMA_STATE_DIR", None)
            result = subprocess.run([sys.executable, "-m", "api.keye_chat", "--profile", "full-q5",
                                     "--verify-only"], cwd=ROOT, env=env, capture_output=True,
                                    text=True, timeout=15)
            self.assertEqual(result.returncode, 2)
            self.assertIn("Native artifact size mismatch", result.stderr)
            self.assertNotIn("KEYE_GEMMA_SERVER", result.stderr)

    def test_wrong_profile_stops_before_native_process(self):
        with tempfile.TemporaryDirectory() as folder:
            artifact = Path(folder) / "wrong.gguf"
            artifact.write_bytes(b"wrong")
            with patch("orchestrator.gemma_backend.memory_snapshot", return_value=(75, 0)), \
                 patch("orchestrator.gemma_backend.subprocess.Popen") as process:
                with self.assertRaises(ModelUnavailableError):
                    NativeGemmaBackend.start(state=Path(folder), server=artifact,
                                             backbone=artifact, ple=artifact, profile="full-q4")
                process.assert_not_called()

    def test_full_runtime_reports_selected_digest_without_fallback(self):
        for name in ("full-q4", "full-q5"):
            provider = NativeGemmaBackend(Mock(), 60000, "test-key", name)
            with tempfile.TemporaryDirectory() as folder:
                audit = SecurityAudit(Path(folder) / "security_audit.jsonl", b"x" * 32)
                runtime = build_runtime(backend=BACKEND, fake_mode=False, primary_model=provider,
                                        model_context_window=CONTEXT, max_output_tokens=OUTPUT,
                                        candidate_security_audit=audit, system_prompt=pinned_prompt())
                self.assertEqual(runtime.default_adapter_id, provider.adapter_id)
                self.assertEqual(runtime.catalog["by_id"]["model-one"]["adapter"], provider.adapter_id)
                self.assertIsNone(runtime.fallback_model)
                with patch.object(provider, "probe", return_value={"models": [{"name": MODEL}]}):
                    with make_server(runtime=runtime) as server:
                        self.assertEqual(server.api.health()["model_digest"], provider.expected_digest)
                        self.assertFalse(server.api.health()["release_ready"])
                        self.assertEqual(server.api.adapters()["adapter_id"], provider.adapter_id)

    def test_memory_fail_closed(self):
        check_memory((70, 0), startup=True)
        check_memory((35, 128))
        for row, startup in (((54, 0), True), ((29, 0), False), ((90, 129), True)):
            with self.assertRaises(ModelUnavailableError):
                check_memory(row, startup=startup)

    def test_exact_digest_and_permission(self):
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "artifact"
            path.write_bytes(b"candidate")
            validate_file(path, 9, hashlib.sha256(b"candidate").hexdigest())
            with self.assertRaises(ModelUnavailableError):
                validate_file(path, 9, "0" * 64)
            with self.assertRaises(ModelUnavailableError):
                validate_file(path, 8)
            path.chmod(0o666)
            with self.assertRaises(ModelUnavailableError):
                validate_file(path)

    def test_alternating_template_after_old_turn_drop(self):
        rows = [
            {"role": "system", "content": "policy"},
            {"role": "assistant", "content": "orphan"},
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "three"},
        ]
        self.assertEqual(normalize_messages(rows), [
            rows[0], {"role": "user", "content": "one\n\ntwo"}, rows[4], rows[5],
        ])
        with self.assertRaises(ModelUnavailableError):
            normalize_messages(rows[:-1])

    def test_stream_terminal_usage_and_identity(self):
        result = run_wire(stream_bytes(frame(choice=delta()), frame(choice=terminal()),
                                      frame(usage={"prompt_tokens": 20, "completion_tokens": 2}),
                                      b"data: [DONE]\n\n"))
        self.assertEqual(result[0], {"kind": "delta", "text": "hello"})
        self.assertEqual(result[-1]["finish_reason"], "stop")
        self.assertEqual(result[-1]["completion_tokens"], 2)

    def test_stream_rejects_wrong_model_tool_missing_terminal_and_overbudget(self):
        good_delta, finish = frame(choice=delta()), frame(choice=terminal())
        usage = frame(usage={"prompt_tokens": 20, "completion_tokens": 2})
        done = b"data: [DONE]\n\n"
        cases = [
            (frame(choice=delta(), model="foreign"), finish, usage, done),
            (frame(choice=delta(tool_calls=[{}])), finish, usage, done),
            (good_delta, finish, usage),
            (good_delta, finish, frame(usage={"prompt_tokens": 20, "completion_tokens": 33}), done),
            (good_delta, finish, frame(usage={"prompt_tokens": CONTEXT, "completion_tokens": 1}), done),
            (good_delta, finish, frame(choice=delta()), usage, done),
            (b"x" * 65537, done),
        ]
        for case in cases:
            with self.subTest(case=case[0][:100]), self.assertRaises(ModelUnavailableError):
                run_wire(stream_bytes(*case))

    def test_runtime_rejects_fake_or_unaudited_native_or_fallback(self):
        provider = NativeGemmaBackend(Mock(), 60000, "test-key")
        for kwargs in ({"fake_mode": True},
                       {"fake_mode": False, "fallback_model": Mock()},
                       {"fake_mode": False}):
            with self.assertRaises(ValueError):
                build_runtime(backend=BACKEND, primary_model=provider,
                              model_context_window=CONTEXT, max_output_tokens=OUTPUT, **kwargs)

    def test_actual_native_runtime_uses_only_provider_and_health_truth(self):
        provider = NativeGemmaBackend(Mock(), 60000, "test-key")
        with tempfile.TemporaryDirectory() as folder:
            audit = SecurityAudit(Path(folder) / "security_audit.jsonl", b"x" * 32)
            catalog = load_catalog()
            catalog["by_id"]["model-one"].update(base_model="Gemma 4 E2B", backend=BACKEND)
            runtime = build_runtime(backend=BACKEND, fake_mode=False, primary_model=provider,
                                    model_context_window=CONTEXT, max_output_tokens=OUTPUT,
                                    candidate_security_audit=audit, catalog=catalog, system_prompt=pinned_prompt())
            self.assertIs(runtime.primary_model, provider)
            self.assertIs(runtime.small_model, provider)
            self.assertIsNone(runtime.fallback_model)
            self.assertIsNone(runtime.adapters)
            self.assertEqual(runtime.default_adapter_id, "reviewed-2070-candidate")
            self.assertFalse(runtime.fake_mode)
            self.assertFalse(runtime.tuned)
            with self.assertRaises(ValueError):
                make_server(host="0.0.0.0", runtime=runtime)
            with patch.object(provider, "probe", return_value={"models": [{"name": MODEL}]}):
                with make_server(runtime=runtime) as server:
                    health = server.api.health()
                    self.assertEqual(health["mode"], BACKEND)
                    self.assertEqual(health["model_digest"], BACKBONE_SHA)
                    self.assertFalse(health["release_ready"])
                    self.assertNotIn("vision_enabled", health)
                    self.assertFalse(health["visual_chat_enabled"])
                    self.assertEqual(server.api.adapters()["approval_status"], "unloaded")
            with patch.object(provider, "probe", side_effect=ModelUnavailableError("stopped")):
                with make_server(runtime=runtime) as server:
                    self.assertEqual(server.api.health()["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
