from pathlib import Path
import os
import sys
import unittest
from unittest.mock import patch
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages", ROOT / "services"):
    sys.path.insert(0, str(path))

from orchestrator.ollama_backend import (
    ModelUnavailableError, OllamaBackend, _NoRedirect, _VISUAL_DIGEST, _VISUAL_TAG,
    _opener, probe_ollama, visual_local_transport,
)


TAG = {"models": [{"name": _VISUAL_TAG, "digest": _VISUAL_DIGEST}]}
MESSAGES = [{"role": "user", "content": "Synthetic CPU fixture"}]


def make_backend(env=None, **overrides):
    params = {"host": "http://127.0.0.1:11434", "model": _VISUAL_TAG,
              "expected_digest": _VISUAL_DIGEST, "timeout_seconds": 4}
    params.update(overrides)
    with patch.dict(os.environ, env or {}, clear=True), patch("os.cpu_count", return_value=12):
        return OllamaBackend(**params)


def collect_payload(backend, *, protected=False):
    frame = {"model": backend.model, "done": True, "done_reason": "stop",
             "message": {"role": "assistant", "content": "Fixture answer"},
             "prompt_eval_count": 6, "eval_count": 2}
    if backend.model == _VISUAL_TAG:
        inventory = TAG
    else:
        inventory = {"models": [{"name": backend.model}]}
    responses = [inventory, {}] if protected else [inventory]
    with patch.object(backend, "_request_json", side_effect=responses) as requests, \
            patch.object(backend, "_stream_chat", return_value=iter([frame])) as stream:
        events = list(backend.stream("Discarded fallback", 37, messages=MESSAGES))
    assert events[-1]["kind"] == "done"
    assert requests.call_count == len(responses)
    return stream.call_args.args[0]


class OllamaCpuProfileTests(unittest.TestCase):
    def test_default_off_wire_contract_unchanged(self):
        expected = {
            "model": _VISUAL_TAG, "messages": MESSAGES,
            "stream": True, "think": False,
            "options": {"num_predict": 37, "num_ctx": 2048, "temperature": 0, "seed": 42},
        }
        for env in ({}, {"KEYE_CPU_PROFILE": "0", "KEYE_CPU_NUM_THREAD": "999",
                         "KEYE_CPU_NUM_CTX": "4096"}):
            with self.subTest(env=env):
                backend = make_backend(env)
                self.assertIsNone(backend.cpu_profile)
                self.assertEqual(collect_payload(backend), expected)

        ordinary = make_backend({"KEYE_CPU_PROFILE": "0"}, model="synthetic", expected_digest=None)
        self.assertEqual(collect_payload(ordinary)["options"], {"num_predict": 37})

    def test_opt_in_emits_only_bounded_options_and_keeps_pinned_defaults(self):
        backend = make_backend({"KEYE_CPU_PROFILE": "1", "KEYE_CPU_NUM_THREAD": "6",
                                "KEYE_CPU_NUM_BATCH": "256", "KEYE_CPU_KEEP_ALIVE_SECONDS": "120"})
        payload = collect_payload(backend, protected=True)
        self.assertEqual(payload, {
            "model": _VISUAL_TAG, "messages": MESSAGES, "stream": True, "think": False,
            "options": {"num_predict": 37, "num_ctx": 2048, "temperature": 0, "seed": 42,
                        "num_gpu": 0, "num_thread": 6, "num_batch": 256},
            "keep_alive": 120,
        })
        with patch.dict(os.environ, {"KEYE_CPU_PROFILE": "0", "KEYE_CPU_NUM_THREAD": "2"}, clear=True):
            self.assertEqual(collect_payload(backend, protected=True), payload)

    def test_opt_in_without_optional_settings_leaves_them_unset(self):
        backend = make_backend({"KEYE_CPU_PROFILE": "1"})
        payload = collect_payload(backend, protected=True)
        self.assertEqual(payload["options"]["num_gpu"], 0)
        self.assertNotIn("num_thread", payload["options"])
        self.assertNotIn("num_batch", payload["options"])
        self.assertNotIn("keep_alive", payload)

    def test_explicit_zero_keep_alive_unloads_without_altering_context(self):
        backend = make_backend({"KEYE_CPU_PROFILE": "1", "KEYE_CPU_KEEP_ALIVE_SECONDS": "0",
                                "KEYE_CPU_NUM_BATCH": "512", "KEYE_CPU_NUM_THREAD": "12"})
        payload = collect_payload(backend, protected=True)
        self.assertEqual(payload["keep_alive"], 0)
        self.assertEqual(payload["options"]["num_ctx"], 2048)
        self.assertEqual(payload["options"]["num_thread"], 12)

    def test_invalid_or_unsupported_configuration_fails_closed(self):
        invalid = [
            {"KEYE_CPU_PROFILE": "yes"}, {"KEYE_CPU_NUM_THREAD": "0"},
            {"KEYE_CPU_NUM_THREAD": "13"}, {"KEYE_CPU_NUM_THREAD": "1.5"},
            {"KEYE_CPU_NUM_THREAD": " 4"}, {"KEYE_CPU_NUM_THREAD": "１２"},
            {"KEYE_CPU_NUM_BATCH": "0"}, {"KEYE_CPU_NUM_BATCH": "192"},
            {"KEYE_CPU_NUM_BATCH": "1024"}, {"KEYE_CPU_KEEP_ALIVE_SECONDS": "-1"},
            {"KEYE_CPU_KEEP_ALIVE_SECONDS": "301"}, {"KEYE_CPU_KEEP_ALIVE_SECONDS": "5m"},
            {"KEYE_CPU_NUM_CTX": "4096"}, {"KEYE_CPU_USE_MMAP": "1"},
            {"KEYE_CPU_KV_CACHE_TYPE": "q4_0"},
        ]
        for settings in invalid:
            with self.subTest(settings=settings), self.assertRaises(ModelUnavailableError) as raised:
                make_backend({"KEYE_CPU_PROFILE": "1", **settings})
            self.assertFalse(raised.exception.retryable)

    def test_cpu_profile_requires_exact_local_model_and_digest(self):
        for overrides in (
            {"host": "http://localhost:11434"}, {"host": "https://outside.example"},
            {"model": "other:latest"}, {"model": "keye-v1-tuned"},
            {"expected_digest": None}, {"expected_digest": "0" * 64},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ModelUnavailableError):
                make_backend({"KEYE_CPU_PROFILE": "1"}, **overrides)
        with patch.dict(os.environ, {"KEYE_CPU_PROFILE": "1"}, clear=True):
            ok, reason = probe_ollama(host="http://127.0.0.1:11434", model=_VISUAL_TAG)
        self.assertFalse(ok)
        self.assertIn("pinned local", reason)

    def test_missing_duplicate_remote_or_drifted_inventory_refuses_chat(self):
        backend = make_backend({"KEYE_CPU_PROFILE": "1"})
        for inventory in (
            {"models": []},
            {"models": TAG["models"] * 2},
            {"models": [{"name": _VISUAL_TAG, "digest": "0" * 64}]},
            {"models": [{"name": _VISUAL_TAG, "digest": _VISUAL_DIGEST, "remote_model": "cloud"}]},
        ):
            with self.subTest(inventory=inventory), \
                    patch.object(backend, "_request_json", return_value=inventory), \
                    patch.object(backend, "_stream_chat") as send, self.assertRaises(ModelUnavailableError):
                list(backend.stream("Synthetic", 8))
                send.assert_not_called()
            send.assert_not_called()
        with patch.object(backend, "_request_json", side_effect=[TAG, {"remote_host": "outside.example"}]), \
                patch.object(backend, "_stream_chat") as send, self.assertRaises(ModelUnavailableError):
            list(backend.stream("Synthetic", 8))
        send.assert_not_called()

    def test_cpu_and_existing_visual_transport_block_redirects_without_proxy(self):
        for enabled, visual, expect_no_redirect in ((False, False, False), (True, False, True), (False, True, True)):
            with self.subTest(enabled=enabled, visual=visual), visual_local_transport(visual), \
                    patch("orchestrator.ollama_backend.urllib.request.build_opener") as builder:
                _opener(local_only=enabled)
                handlers = builder.call_args.args
            self.assertEqual(isinstance(handlers[0], urllib.request.ProxyHandler), True)
            self.assertEqual(handlers[0].proxies, {})
            self.assertEqual(any(isinstance(handler, _NoRedirect) for handler in handlers), expect_no_redirect)

    def test_all_enabled_backend_requests_use_local_only_opener(self):
        backend = make_backend({"KEYE_CPU_PROFILE": "1"})
        with patch("orchestrator.ollama_backend._opener") as opener:
            response = opener.return_value.open.return_value
            response.__enter__.return_value = response
            response.read.return_value = b'{}'
            response.readline.return_value = b''
            self.assertEqual(backend._request_json("GET", "/api/tags"), {})
            self.assertEqual(list(backend._stream_chat({"synthetic": True})), [])
        self.assertEqual([call.kwargs for call in opener.call_args_list], [{"local_only": True}, {"local_only": True}])


if __name__ == "__main__":
    unittest.main()
