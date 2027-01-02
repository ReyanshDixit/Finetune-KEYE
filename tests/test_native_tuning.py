import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT / "src", ROOT / "packages", ROOT / "services", ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from orchestrator.gemma_backend import MODEL, NativeGemmaBackend, parse_stream
from orchestrator.native_tuning import GIB, NativeTuning, selected_mode, verify_context
from orchestrator.ollama_backend import ModelUnavailableError
from scripts.benchmark_native_tuning import measure, parse_native_completion, summarize

HELP = ("--flash-attn --cache-type-k --cache-type-v --fit --fit-target --fit-ctx --n-gpu-layers "
        "--model-draft --spec-type --spec-draft-n-max --n-gpu-layers-draft")


class NativeTuningTests(unittest.TestCase):
    def test_baseline_unchanged(self):
        profile = NativeTuning.select("baseline", 6)
        self.assertEqual(profile.native_args(), ["--ctx-size", "2048", "--threads", "6", "--n-gpu-layers", "0"])
        self.assertEqual(selected_mode({}), "baseline")

    def test_profiles_and_native_flags(self):
        for mode, context in (("compact", 2048), ("chat", 32768), ("agent", 65536)):
            tuning = NativeTuning.select(mode, 7, ram_bytes=64 * GIB, free_percent=70)
            args = tuning.native_args(HELP)
            self.assertEqual(tuning.threads, 3)
            self.assertEqual(args[args.index("--ctx-size") + 1], str(context))
            self.assertEqual(args[args.index("--flash-attn") + 1], "on")
            self.assertEqual(args[args.index("--cache-type-k") + 1], "q8_0")
            self.assertEqual(args[args.index("--cache-type-v") + 1], "q8_0")
            self.assertEqual(args[args.index("--n-gpu-layers") + 1], "0" if mode == "compact" else "auto")
            if mode != "compact":
                self.assertEqual(args[args.index("--fit-ctx") + 1], str(context))
        self.assertEqual(NativeTuning.select("compact", 1).threads, 1)

    def test_preflight_refuses_unsafe_mode_or_unsupported_build(self):
        for ram, free in ((16 * GIB, 100), (64 * GIB, 15), (None, 100), (32 * GIB, 101)):
            with self.subTest(ram=ram, free=free), self.assertRaises(ValueError):
                NativeTuning.select("chat", 6, ram_bytes=ram, free_percent=free)
        with self.assertRaises(ValueError):
            NativeTuning.select("agent", 12, ram_bytes=24 * GIB, free_percent=100)
        with self.assertRaises(ValueError):
            NativeTuning.select("compact", 6).native_args("--flash-attn --cache-type-k --cache-type-value")
        with self.assertRaises(ValueError):
            selected_mode({"KEYE_NATIVE_TUNING": "arbitrary"})

    def test_local_long_context_is_opt_in_cpu_only_and_requires_headroom(self):
        mode = NativeTuning.select("local-long", 6, ram_bytes=16 * GIB, free_percent=70)
        self.assertEqual(mode.context, 4096)
        self.assertEqual(mode.native_args(), ["--ctx-size", "4096", "--threads", "6", "--n-gpu-layers", "0"])
        self.assertEqual(selected_mode({"KEYE_NATIVE_TUNING": "local-long"}), "local-long")
        verify_context({"default_generation_settings": {"n_ctx": 4096}}, mode.context)
        with self.assertRaises(ValueError):
            verify_context({"default_generation_settings": {"n_ctx": 2048}}, mode.context)
        for ram, free in ((8 * GIB, 100), (16 * GIB, 62), (16 * GIB, None), (None, 100)):
            with self.assertRaises(ValueError):
                NativeTuning.select("local-long", 6, ram_bytes=ram, free_percent=free)
        with self.assertRaises(ValueError):
            mode.native_args(draft=Path("/private/mtp.gguf"))

    def test_mtp_path_is_explicit_and_tuned_only(self):
        profile = NativeTuning.select("compact", 6)
        args = profile.native_args(HELP, draft=Path("/private/mtp.gguf"))
        self.assertEqual(args[args.index("--model-draft") + 1], "/private/mtp.gguf")
        self.assertEqual(args[args.index("--spec-type") + 1], "draft-mtp")
        self.assertEqual(args[args.index("--n-gpu-layers-draft") + 1], "0")
        with self.assertRaises(ValueError):
            NativeTuning.select("baseline", 6).native_args(HELP, draft=Path("/private/mtp.gguf"))
        with self.assertRaises(ValueError):
            verify_context({"default_generation_settings": {"n_ctx": 2048, "speculative": False}}, 2048, draft=True)
        verify_context({"default_generation_settings": {"n_ctx": 2048, "speculative": True}}, 2048, draft=True)

    def test_context_verification_and_stream_budget(self):
        verify_context({"default_generation_settings": {"n_ctx": 32768}}, 32768)
        for props in ({}, {"default_generation_settings": {"n_ctx": 2048}},
                      {"default_generation_settings": {"n_ctx": "32768"}}):
            with self.assertRaises(ValueError):
                verify_context(props, 32768)
        rows = [{"model": MODEL, "choices": [{"index": 0, "delta": {"content": "hello"}, "finish_reason": "stop"}]},
                {"model": MODEL, "choices": [], "usage": {"prompt_tokens": 3000, "completion_tokens": 1}}]
        wire = b"".join(b"data: " + json.dumps(row).encode() + b"\n" for row in rows) + b"data: [DONE]\n"
        self.assertEqual(list(parse_stream(io.BytesIO(wire), 20, time.monotonic()+1, context_window=32768))[-1]["prompt_tokens"], 3000)
        with self.assertRaises(ModelUnavailableError):
            list(parse_stream(io.BytesIO(wire), 20, time.monotonic()+1))

    def test_modelfile_and_daemon_env(self):
        tuning = NativeTuning.select("chat", 8, ram_bytes=48 * GIB, free_percent=60)
        self.assertEqual(tuning.ollama_modelfile("local-model", 20),
                         "FROM local-model\nPARAMETER num_gpu 20\nPARAMETER num_thread 4\nPARAMETER num_ctx 32768\n")
        self.assertEqual(tuning.ollama_environment, {"OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"})
        for invalid in ("x\nPARAMETER num_ctx 1", "-model", ""):
            with self.assertRaises(ValueError):
                tuning.ollama_modelfile(invalid, 20)
        with self.assertRaises(ValueError):
            tuning.ollama_modelfile("local-model", -1)

    def test_native_launch_propagates_profile_and_verifies_context(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            process = Mock()
            process.poll.return_value = None
            backend = NativeGemmaBackend
            responses = [{"status": "ok"}, {"data": [{"id": MODEL}]},
                         {"default_generation_settings": {"n_ctx": 32768}}]
            with patch("orchestrator.gemma_backend.memory_snapshot", return_value=(75, 0)), \
                 patch("orchestrator.gemma_backend.verify_artifacts"), \
                 patch("orchestrator.gemma_backend.validate_file"), \
                 patch("orchestrator.gemma_backend.subprocess.run", return_value=Mock(stdout="commit 9bee005", stderr="")), \
                 patch("orchestrator.gemma_backend.subprocess.check_output", side_effect=["6", str(64*GIB), HELP]), \
                 patch("orchestrator.gemma_backend.subprocess.Popen", return_value=process) as start, \
                 patch.object(backend, "_json", side_effect=responses), \
                 patch("orchestrator.gemma_backend.threading.Thread"):
                model = backend.start(state=path, server=Path("server"), backbone=Path("backbone"), ple=Path("ple"),
                                      profile="full-q4", tuning_mode="chat")
                args = start.call_args.args[0]
                self.assertEqual(model.context_window, 32768)
                self.assertEqual(args[args.index("--ctx-size") + 1], "32768")
                self.assertEqual(args[args.index("--threads") + 1], "3")
                self.assertEqual(args[args.index("--parallel") + 1], "1")
                self.assertIn("--shard", args)
                self.assertFalse((path / "native.key").exists())
                model.close()

    def test_local_long_launch_preflights_exact_context_and_rejects_low_headroom(self):
        for free, advertised, should_launch in ((75, 4096, True), (75, 2048, False), (60, 4096, False)):
            with self.subTest(free=free, advertised=advertised), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                process = Mock()
                process.poll.return_value = None
                backend = NativeGemmaBackend
                responses = [{"status": "ok"}, {"data": [{"id": MODEL}]},
                             {"default_generation_settings": {"n_ctx": advertised}}]
                with patch("orchestrator.gemma_backend.memory_snapshot", return_value=(free, 0)), \
                     patch("orchestrator.gemma_backend.verify_artifacts"), \
                     patch("orchestrator.gemma_backend.validate_file"), \
                     patch("orchestrator.gemma_backend.subprocess.run", return_value=Mock(stdout="commit 9bee005", stderr="")), \
                     patch("orchestrator.gemma_backend.subprocess.check_output", side_effect=["6", str(16*GIB)]), \
                     patch("orchestrator.gemma_backend.subprocess.Popen", return_value=process) as start, \
                     patch.object(backend, "_json", side_effect=responses), \
                     patch("orchestrator.gemma_backend.threading.Thread"):
                    if should_launch:
                        model = backend.start(state=path, server=Path("server"), backbone=Path("backbone"), ple=Path("ple"),
                                              profile="full-q4", tuning_mode="local-long")
                        args = start.call_args.args[0]
                        self.assertEqual(model.context_window, 4096)
                        self.assertEqual(args[args.index("--ctx-size") + 1], "4096")
                        self.assertEqual(args[args.index("--n-gpu-layers") + 1], "0")
                        model.close()
                    else:
                        with self.assertRaises(ModelUnavailableError):
                            backend.start(state=path, server=Path("server"), backbone=Path("backbone"), ple=Path("ple"),
                                          profile="full-q4", tuning_mode="local-long")
                        if free < 63:
                            start.assert_not_called()
                        else:
                            process.terminate.assert_called_once()
                    self.assertFalse((path / "native.key").exists())

    def test_final_prelaunch_headroom_recheck_catches_fluctuation(self):
        for mode, ram, final_free, draft in (("local-long", 16*GIB, 60, False),
                                             ("compact", 24*GIB, 55, True)):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                path = Path(directory)
                with patch("orchestrator.gemma_backend.memory_snapshot", side_effect=[(75, 0), (75, 0), (final_free, 0)]), \
                     patch("orchestrator.gemma_backend.verify_artifacts"), \
                     patch("orchestrator.gemma_backend.validate_file"), \
                     patch("orchestrator.gemma_backend.subprocess.run", return_value=Mock(stdout="commit 9bee005", stderr="")), \
                     patch("orchestrator.gemma_backend.subprocess.check_output", side_effect=["6", str(ram), HELP]), \
                     patch("orchestrator.gemma_backend.subprocess.Popen") as start:
                    with self.assertRaisesRegex(ModelUnavailableError, "headroom"):
                        NativeGemmaBackend.start(state=path, server=Path("server"), backbone=Path("backbone"),
                                                 ple=Path("ple"), profile="full-q4", tuning_mode=mode,
                                                 draft_path=path / "draft.gguf" if draft else None)
                    start.assert_not_called()
                self.assertFalse((path / "native.key").exists())

    def test_unverified_draft_is_rejected_before_launch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            draft = path / "unverified.gguf"
            draft.write_bytes(b"wrong")
            with patch("orchestrator.gemma_backend.memory_snapshot", return_value=(75, 0)), \
                 patch("orchestrator.gemma_backend.verify_artifacts"), \
                 patch("orchestrator.gemma_backend.validate_file", side_effect=[None, ModelUnavailableError("wrong draft", retryable=False)]) as validate, \
                 patch("orchestrator.gemma_backend.subprocess.run", return_value=Mock(stdout="commit 9bee005", stderr="")), \
                 patch("orchestrator.gemma_backend.subprocess.check_output", return_value="6"), \
                 patch("orchestrator.gemma_backend.subprocess.Popen") as start:
                with self.assertRaises(ModelUnavailableError):
                    NativeGemmaBackend.start(state=path, server=Path("server"), backbone=Path("backbone"),
                                             ple=Path("ple"), profile="full-q4", tuning_mode="compact", draft_path=draft)
                self.assertEqual(validate.call_args.args[0], draft)
                start.assert_not_called()
                self.assertFalse((path / "native.key").exists())

    def test_benchmark_uses_native_timing_and_matched_prompts(self):
        provider = Mock()
        provider._json.side_effect = [{"prompt": "rendered"}, {"tokens": [1, 2, 3]}]
        completion = {"stop": True, "content": "response", "timings": {"predicted_n": 64, "predicted_per_second": 10}}
        with patch("scripts.benchmark_native_tuning.memory_snapshot", return_value=(75, 0)), \
             patch("scripts.benchmark_native_tuning.read_completion", return_value=completion):
            row = measure(provider, "test", time.monotonic()+1, 64)
        self.assertEqual(row["decode_tokens_per_second"], 10)
        tuned = {**row, "decode_tokens_per_second": 12}
        report = summarize([row], [tuned])
        self.assertAlmostEqual(report["median_decode_change_percent"], 20)
        self.assertFalse(report["promotion"])
        with self.assertRaises(ValueError):
            summarize([row], [{**tuned, "prompt_sha256": "other"}])

    def test_native_streaming_benchmark_terminal(self):
        payload = b'data: {"content":"a","stop":false}\n\ndata: {"content":"b","stop":false}\n\ndata: {"stop":true,"timings":{"predicted_n":16,"predicted_per_second":3.0}}\n\n'
        result = parse_native_completion(io.BytesIO(payload), time.monotonic()+1)
        self.assertEqual(result["content"], "ab")
        self.assertEqual(result["timings"]["predicted_n"], 16)
        with self.assertRaises(ValueError):
            parse_native_completion(io.BytesIO(b'data: {"content":"a","stop":false}\n'), time.monotonic()+1)

    def test_modelfile_cli(self):
        result = subprocess.run([sys.executable, "scripts/render_tuned_modelfile.py", "--base", "local-model",
                                 "--physical-cores", "6", "--gpu-layers", "0", "--mode", "agent",
                                 "--ram-gib", "64", "--free-percent", "80"], cwd=ROOT,
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("PARAMETER num_ctx 65536", result.stdout)
        self.assertIn("PARAMETER num_thread 3", result.stdout)
        self.assertIn("OLLAMA_KV_CACHE_TYPE=q8_0", result.stderr)


if __name__ == "__main__":
    unittest.main()
