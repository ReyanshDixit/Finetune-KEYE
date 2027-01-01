import http.client
import importlib
import importlib.util
import json
import sys
import threading
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
_PACKAGE_NAME = "keye_profiles_test_api"
_SPEC = importlib.util.spec_from_file_location(
    _PACKAGE_NAME, ROOT / "api/__init__.py", submodule_search_locations=[str(ROOT / "api")],
)
_PACKAGE = importlib.util.module_from_spec(_SPEC)
sys.modules[_PACKAGE_NAME] = _PACKAGE
_SPEC.loader.exec_module(_PACKAGE)
_SERVER = importlib.import_module(_PACKAGE_NAME + ".server")
_PROFILES = importlib.import_module(_PACKAGE_NAME + ".model_profiles")
_CHAT = importlib.import_module(_PACKAGE_NAME + ".keye_chat")
make_server = _SERVER.make_server
NativeProfileController = _PROFILES.NativeProfileController
managed_runtime = _CHAT.managed_runtime
from orchestrator.gemma_backend import PROFILES
from orchestrator.ollama_backend import ModelUnavailableError


class NativeHistoryBudgetTests(unittest.TestCase):
    def test_native_builder_preserves_more_history_within_existing_budget(self):
        with patch.object(_SERVER, "Runtime") as runtime:
            _SERVER.build_runtime(backend="gemma-native", fake_mode=False)
        builder = runtime.call_args.kwargs["builder"]
        self.assertEqual(builder.last_n_turns, 24)
        history = [{"role": "user", "content": "The project is Atlas."},
                   {"role": "assistant", "content": "Understood."}]
        for i in range(7):
            history.extend([{"role": "user", "content": f"Question {i}?"},
                            {"role": "assistant", "content": f"Answer {i}."}])
        context = builder.build(system_prompt="You are an assistant.", current_user="What was the project?",
                                history=history, model_context_window=2048, max_output_tokens=512, safety_margin=16)
        self.assertIn("Atlas", context.prompt)
        self.assertLessEqual(context.prompt_tokens, context.hard_budget)


class FixtureRuntime:
    backend = "gemma-native"
    fake_mode = False
    adapters = None

    def __init__(self, profile, live):
        self.profile = profile
        self.default_adapter_id = PROFILES[profile].adapter_id
        self.primary_model = SimpleNamespace(expected_digest=PROFILES[profile].digest,
                                             adapter_id=self.default_adapter_id,
                                             process=SimpleNamespace(poll=lambda: None if profile in live else 0),
                                             probe=Mock(return_value={"status": "ok"}))
        self.calls = 0
        self.entered = threading.Event()
        self.release = threading.Event()
        self.release.set()

    def stream_sse(self, *_args):
        self.calls += 1
        self.entered.set()
        yield "event: message.delta\ndata: {}\n\n"
        if not self.release.wait(3):
            raise RuntimeError("fixture did not release")
        yield "event: done\ndata: {}\n\n"

    def note_request(self, **_):
        pass


class Factory:
    def __init__(self):
        self.live = set()
        self.history = []
        self.fail = False
        self.cleanup_failed = False
        self.block = threading.Event()
        self.block.set()
        self.starting = threading.Event()

    @contextmanager
    def __call__(self, profile, path):
        if self.live:
            raise AssertionError("A previous model is still live")
        self.history.append(("start", profile, path))
        self.starting.set()
        if not self.block.wait(3):
            raise RuntimeError("fixture did not release")
        if self.fail:
            raise ModelUnavailableError("fixture memory guard", retryable=False)
        self.live.add(profile)
        try:
            yield FixtureRuntime(profile, self.live)
        finally:
            self.history.append(("stop", profile))
            if not self.cleanup_failed:
                self.live.remove(profile)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.factory = Factory()
        self.manager = NativeProfileController({"full-q4": "q4.gguf", "full-q5": "q5.gguf"}, self.factory)
        self.runtime = self.manager.switch("full-q4")
        self.server = make_server(runtime=self.runtime, profiles=self.manager)
        self.worker = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.worker.start()

    def tearDown(self):
        self.runtime.release.set()
        self.factory.block.set()
        self.server.shutdown()
        self.server.server_close()
        self.worker.join(2)
        self.factory.cleanup_failed = False
        if self.manager.snapshot()["switch_state"] == "blocked":
            self.factory.live.clear()
        self.manager.close()

    def request(self, path, payload=None, *, origin=True, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=4)
        host = f"127.0.0.1:{self.server.server_port}"
        try:
            request_headers = {"Content-Type": "application/json", "Connection": "close"}
            if origin:
                request_headers["Origin"] = "http://" + host
            request_headers.update(headers or {})
            conn.request("GET" if payload is None else "POST", path,
                         None if payload is None else json.dumps(payload), request_headers)
            response = conn.getresponse()
            body = response.read()
            return response.status, json.loads(body) if response.getheader("Content-Type", "").startswith("application/json") else body
        finally:
            conn.close()

    def switch(self, name="full-q5", **kwargs):
        return self.request("/v1/model-profile", {"profile": name}, **kwargs)

    def test_verified_profile_health_switch_and_stale_chat_binding(self):
        _, health = self.request("/healthz")
        self.assertEqual(health["model_profile"], "full-q4")
        self.assertEqual(health["model_digest"], PROFILES["full-q4"].digest)
        self.assertEqual(health["switch_state"], "ready")
        self.assertFalse(health["release_ready"])
        code, status = self.switch()
        self.assertEqual(code, 200)
        self.assertEqual(status["model_profile"], "full-q5")
        self.assertEqual(status["model_digest"], PROFILES["full-q5"].digest)
        self.assertEqual(self.factory.history, [("start", "full-q4", "q4.gguf"), ("stop", "full-q4"), ("start", "full-q5", "q5.gguf")])
        self.assertEqual(self.factory.live, {"full-q5"})
        self.assertEqual(self.request("/v1/adapters")[1]["adapter_id"], PROFILES["full-q5"].adapter_id)
        target = self.server.api.runtime
        _, body = self.request("/v1/chat/stream", {"messages": [{"role": "user", "content": "hello"}], "adapter": PROFILES["full-q4"].adapter_id})
        self.assertIn(b"model_changed", body)
        self.assertEqual(target.calls, 0)
        _, body = self.request("/v1/chat/stream", {"messages": [{"role": "user", "content": "hello"}], "adapter": PROFILES["full-q5"].adapter_id})
        self.assertIn(b"event: done", body)
        self.assertEqual(target.calls, 1)
        self.assertEqual(self.switch("full-q4")[0], 200)
        self.assertEqual(self.factory.live, {"full-q4"})

    def test_busy_chat_rejects_switch_and_preserves_model(self):
        self.runtime.release.clear()
        worker = threading.Thread(target=lambda: self.request("/v1/chat/stream", {"messages": [{"role": "user", "content": "hi"}]}), daemon=True)
        worker.start()
        self.assertTrue(self.runtime.entered.wait(2))
        self.assertEqual(self.switch(), (429, {"error": "model_busy"}))
        self.assertEqual(self.factory.live, {"full-q4"})
        self.runtime.release.set()
        worker.join(3)
        self.assertFalse(worker.is_alive())

    def test_switching_does_not_advertise_old_digest_or_admit_requests(self):
        self.factory.block.clear()
        self.factory.starting.clear()
        result = []
        worker = threading.Thread(target=lambda: result.append(self.switch()), daemon=True)
        worker.start()
        self.assertTrue(self.factory.starting.wait(2))
        _, health = self.request("/healthz")
        self.assertEqual(health["status"], "unavailable")
        self.assertEqual(health["switch_state"], "switching")
        self.assertNotIn("model_digest", health)
        self.assertIsNone(health["model_profile"])
        for route in ("/v1/models", "/v1/adapters"):
            self.assertEqual(self.request(route), (503, {"error": "model_busy"}))
        self.assertEqual(self.switch("full-q4"), (429, {"error": "model_busy"}))
        self.assertFalse(self.factory.live)
        _, body = self.request("/v1/chat/stream", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertIn(b"model_busy", body)
        self.factory.block.set()
        worker.join(3)
        self.assertEqual(result[0][0], 200)

    def test_failure_stops_previous_without_fallback_and_retry_works(self):
        self.factory.fail = True
        code, status = self.switch()
        self.assertEqual(code, 503)
        self.assertEqual(status["switch_state"], "unavailable")
        self.assertIsNone(status["model_profile"])
        self.assertNotIn("model_digest", status)
        self.assertFalse(self.factory.live)
        for route in ("/v1/models", "/v1/adapters"):
            self.assertEqual(self.request(route), (503, {"error": "model_unavailable"}))
        _, body = self.request("/v1/chat/stream", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertIn(b"model_unavailable", body)
        self.assertEqual(self.runtime.calls, 0)
        self.factory.fail = False
        self.assertEqual(self.switch()[0], 200)
        self.assertEqual(self.factory.live, {"full-q5"})

    def test_unconfirmed_cleanup_blocks_new_process_even_on_retry(self):
        self.factory.cleanup_failed = True
        code, status = self.switch()
        self.assertEqual(code, 503)
        self.assertEqual(status["switch_state"], "blocked")
        self.assertEqual(self.switch()[1]["switch_state"], "blocked")
        self.assertNotIn(("start", "full-q5", "q5.gguf"), self.factory.history)

    def test_local_same_origin_bounded_schema(self):
        self.assertEqual(self.switch(origin=False)[0], 403)
        self.assertEqual(self.switch(headers={"Origin": "https://other.invalid"})[0], 403)
        self.assertEqual(self.switch(headers={"X-Forwarded-For": "127.0.0.1"})[0], 403)
        self.assertEqual(self.switch("pilot-q4")[0], 400)
        self.assertEqual(self.switch("x" * 200)[0], 400)
        self.assertEqual(self.request("/v1/model-profile", {"profile": "full-q5", "path": "/private"})[0], 400)
        self.assertEqual(self.factory.live, {"full-q4"})

    def test_single_profile_does_not_enable_switching(self):
        with make_server(runtime=self.runtime) as native:
            self.assertNotIn("model_profiles", native.api.health())
            self.assertEqual(native.api.switch_profile("full-q5")[0], 404)

    def test_selected_only_config_preserves_legacy_single_profile(self):
        env = {"KEYE_GEMMA_FULL_Q4": "q4.gguf", "KEYE_GEMMA_BACKBONE": "q4.gguf"}
        factory = Factory()
        def legacy(profile):
            return factory(profile, env["KEYE_GEMMA_BACKBONE"])
        with patch.dict("os.environ", env, clear=True), patch.object(_CHAT, "required_path", side_effect=env.__getitem__), \
                patch.object(_CHAT, "verify_artifacts") as verify, patch.object(_CHAT, "verified_runtime", legacy):
            with managed_runtime("full-q4") as (runtime, manager):
                self.assertEqual(runtime.profile, "full-q4")
                self.assertIsNone(manager)
            verify.assert_not_called()
            env["KEYE_GEMMA_BACKBONE"] = "different.gguf"
            with self.assertRaises(ModelUnavailableError):
                with managed_runtime("full-q4"):
                    pass

    def test_dual_profile_config_verifies_other_and_rejects_mismatch(self):
        env = {"KEYE_GEMMA_FULL_Q4": "q4.gguf", "KEYE_GEMMA_FULL_Q5": "q5.gguf",
               "KEYE_GEMMA_BACKBONE": "q4.gguf", "KEYE_GEMMA_PLE": "ple.gguf"}
        with patch.dict("os.environ", env), patch.object(_CHAT, "required_path", side_effect=env.__getitem__), \
                patch.object(_CHAT, "verify_artifacts") as verify, patch.object(_CHAT, "verified_runtime", self.factory):
            with self.assertRaises(ModelUnavailableError):
                with managed_runtime("full-q5"):
                    pass
            verify.assert_not_called()
        factory = Factory()
        with patch.dict("os.environ", env), patch.object(_CHAT, "required_path", side_effect=env.__getitem__), \
                patch.object(_CHAT, "verify_artifacts") as verify, patch.object(_CHAT, "verified_runtime", factory):
            with managed_runtime("full-q4") as (runtime, manager):
                self.assertEqual(runtime.profile, "full-q4")
                verify.assert_called_once_with("q5.gguf", "ple.gguf", "full-q5")
                self.assertEqual(manager.snapshot()["model_profile"], "full-q4")
            self.assertFalse(factory.live)


if __name__ == "__main__":
    unittest.main()
