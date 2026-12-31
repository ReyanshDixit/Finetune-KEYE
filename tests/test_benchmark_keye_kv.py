import hashlib
import io
import json
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from scripts import benchmark_keye_kv as kv


def cache_log(kind, total, part):
    return f"llama_kv_cache: size = {total:.2f} MiB ( 4096 cells, 36 layers, 1/1 seqs), K ({kind}): {part:.2f} MiB, V ({kind}): {part:.2f} MiB"


class CacheDiagnosticTests(unittest.TestCase):
    def test_requested_is_not_observed(self):
        good = cache_log("f16", 576, 288)
        self.assertEqual(kv.observed_cache(good, "f16")["kv_mib"], 576)
        self.assertEqual(kv.observed_cache(cache_log("q8_0", 306, 153), "q8_0")["observed_type_v"], "q8_0")
        for text in ("OLLAMA_KV_CACHE_TYPE:q8_0", good, cache_log("q8_0", 307, 153),
                     cache_log("q8_0", 306, 153).replace("4096 cells", "8192 cells"),
                     cache_log("q8_0", 306, 153) + "\n" + good):
            with self.subTest(text=text), self.assertRaises(ValueError):
                kv.observed_cache(text, "q8_0")

    def test_legacy_cache_log_distinguishes_precision(self):
        log = "llama_new_context_with_model: KV self size = 576.00 MiB, K (f16): 288.00 MiB, V (f16): 288.00 MiB"
        self.assertEqual(kv.observed_cache(log, "f16")["value_mib"], 288)
        with self.assertRaises(ValueError):
            kv.observed_cache(log, "q8_0")

    def test_trial_environment_is_local_and_independent(self):
        with patch.dict(os.environ, {"OLLAMA_HOST": "0.0.0.0:11434", "OLLAMA_KV_CACHE_TYPE": "q4_0",
                                     "SECRET_TOKEN": "fixture", "HTTP_PROXY": "https://example.invalid"}):
            environment = kv.environment(43210, Path("/tmp/fixture"), "q8_0")
        self.assertEqual(environment["OLLAMA_HOST"], "127.0.0.1:43210")
        self.assertEqual(environment["HOME"], "/tmp/fixture")
        self.assertEqual(environment["OLLAMA_KV_CACHE_TYPE"], "q8_0")
        self.assertEqual(environment["OLLAMA_NUM_PARALLEL"], "1")
        self.assertEqual(environment["OLLAMA_NO_CLOUD"], "1")
        self.assertNotIn("SECRET_TOKEN", environment)
        self.assertNotIn("HTTP_PROXY", environment)

    def test_cold_and_resident_state_fail_closed(self):
        valid = {"name": kv.cpu.TAG, "digest": kv.cpu.DIGEST, "size_vram": 0, "context_length": 4096}
        with patch.object(kv, "models", return_value=[]):
            self.assertIsNone(kv.verify_resident(12345, False))
            with self.assertRaises(ValueError):
                kv.verify_resident(12345, True)
        with patch.object(kv,"models",return_value=[valid]):
            self.assertEqual(kv.verify_resident(12345, True), valid)
            with self.assertRaises(ValueError):
                kv.verify_idle()
        for change in ({"context_length": 8192}, {"size_vram": 1}, {"digest": "wrong"}, {"remote_model": "foreign"}):
            with patch.object(kv, "models", return_value=[{**valid, **change}]), self.assertRaises(ValueError):
                kv.verify_resident(12345, True)

    def test_partial_comparison_never_reports_improvement(self):
        self.assertIsNone(kv.summarize([{"rows": [], "cache": {}}, {"rows": []}]))

    def test_stage_rejects_unverified_manifest(self):
        with tempfile.TemporaryDirectory() as root:
            store = Path(root)
            (store / kv.MANIFEST).parent.mkdir(parents=True)
            (store / kv.MANIFEST).write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
                kv.stage_models(store, store / "uncreated")

    def test_stage_verified_fixture_without_mutating_source(self):
        for layouts in ((kv.MANIFEST,), (kv.MANIFEST_V2,), (kv.MANIFEST, kv.MANIFEST_V2)):
            with self.subTest(layouts=layouts), tempfile.TemporaryDirectory() as root:
                source, target = Path(root) / "source", Path(root) / "target"
                (source / "blobs").mkdir(parents=True)
                target.mkdir()
                artifact = b"synthetic artifact"
                pin = hashlib.sha256(artifact).hexdigest()
                blob = source / "blobs" / ("sha256-" + pin)
                blob.write_bytes(artifact)
                descriptor = {"digest": "sha256:" + pin}
                raw = json.dumps({"config": descriptor, "layers": [descriptor]}).encode()
                for layout in layouts:
                    (source / layout).parent.mkdir(parents=True)
                    (source / layout).write_bytes(raw)
                with patch.object(kv, "PIN", pin), patch.object(kv.cpu, "DIGEST", hashlib.sha256(raw).hexdigest()):
                    kv.stage_models(source, target)
                self.assertFalse((target / "blobs" / blob.name).is_symlink())
                self.assertNotEqual((target / "blobs" / blob.name).stat().st_ino, blob.stat().st_ino)
                for layout in layouts:
                    self.assertEqual((target / layout).read_bytes(), raw)
                (target / "blobs" / blob.name).unlink()
                self.assertEqual(blob.read_bytes(), artifact)

    def test_stage_rejects_conflicting_manifest_layouts(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root)
            raw = b"{}"
            for layout, content in ((kv.MANIFEST, raw), (kv.MANIFEST_V2, b"bad")):
                (source / layout).parent.mkdir(parents=True)
                (source / layout).write_bytes(content)
            with patch.object(kv.cpu, "DIGEST", hashlib.sha256(raw).hexdigest()), self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
                kv.stage_models(source, source / "target")

    def test_stage_rejects_manifest_resolving_outside_store(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "source"
            external = Path(root) / "external"
            external.write_bytes(b"{}")
            manifest = source / kv.MANIFEST_V2
            manifest.parent.mkdir(parents=True)
            manifest.symlink_to(external)
            with self.assertRaisesRegex(ValueError, "invalid local manifest path"):
                kv.stage_models(source, source / "target")

    def test_stage_missing_manifest_reports_exact_blocker(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "manifest missing"):
                kv.stage_models(Path(root), Path(root) / "target")

    def test_stream_quality_and_metrics_use_actual_fixture_answer(self):
        for answer, expected in (("BLUE-731", True), ("No", False)):
            frames = [{"model": kv.cpu.TAG, "message": {"content": answer}, "done": False},
                      {"model": kv.cpu.TAG, "done": True, "done_reason": "stop", "eval_count": 2,
                       "prompt_eval_count": 10, "prompt_eval_duration": 1000000000, "eval_duration": 1000000000}]
            raw = io.BytesIO(b"".join(json.dumps(frame).encode() + b"\n" for frame in frames))
            snapshot = {"host_swap_used_mib": 10, "host_free_percent": 55}
            with patch.object(kv, "verify_idle"), patch.object(kv, "verify_tag"), patch.object(kv, "verify_resident"), \
                    patch.object(kv, "memory_snapshot", return_value=snapshot), patch.object(kv, "call", return_value=raw):
                row = kv.sample(12345, kv.workload()[0], "fixture", time.monotonic() + 1, False, snapshot, Mock(), Mock())
            self.assertEqual(row["quality_pass"], expected)
            self.assertEqual(row["prefill_tokens_per_second"], 10)
            self.assertEqual(row["decode_tokens_per_second"], 2)
            self.assertEqual(row["answer_sha256"], kv.cpu.sha(answer))

    def test_teardown_targets_only_owned_group(self):
        process = Mock(pid=4242)
        with patch.object(kv.os, "killpg", side_effect=[None, None, ProcessLookupError()]) as kill:
            kv.stop_process_group(process)
        self.assertEqual([call.args[0] for call in kill.call_args_list], [4242, 4242, 4242])
        self.assertEqual([call.args[1] for call in kill.call_args_list], [kv.signal.SIGTERM, kv.signal.SIGKILL, 0])

    def test_cancel_during_spawn_and_cleanup_defers_until_group_stopped(self):
        process = Mock(pid=12345)
        for at_spawn in (True, False):
            def spawn(*args, **kwargs):
                if at_spawn:
                    kv.signal.getsignal(kv.signal.SIGTERM)(kv.signal.SIGTERM, None)
                return process

            def stop(*args):
                kv.signal.getsignal(kv.signal.SIGINT)(kv.signal.SIGINT, None)

            with patch.object(kv.subprocess, "Popen", side_effect=spawn), patch.object(kv, "stop_process_group", side_effect=stop) as cleanup:
                with self.assertRaises(KeyboardInterrupt):
                    with kv.owned_trial("fixture", Path("/unused"), "f16", 54321, None):
                        self.assertFalse(at_spawn)
                cleanup.assert_called_once_with(process)

    def test_cumulative_swap_from_original_baseline_blocks_small_increments(self):
        snapshot = {"host_swap_used_mib": 10}
        for used in (110, 210):
            adjacent = {"host_swap_used_mib": used - 100}
            current = {"host_swap_used_mib": used}
            kv.assert_memory(adjacent, current)
        with self.assertRaises(ValueError):
            kv.assert_memory(snapshot, current)

    def test_pair_matching_and_quality(self):
        def point(kind, size, latency, quality):
            return {"version": "fixture", "cache": {"kv_mib": size}, "rows": [
                {"case_id": case[0], "prompt_sha256": kv.cpu.sha(case[1]), "resident_at_start": bool(i),
                 "total_ms": latency, "ttft_ms": latency / 2, "answer_sha256": "a", "quality_pass": quality}
                for i, case in enumerate(kv.workload())]}
        f16, q8 = point("f16",576,100,True), point("q8_0",306,110,False)
        comparison = kv.summarize([f16,q8])
        self.assertEqual(comparison["median_total_ms_delta"], 10)
        self.assertFalse(comparison["all_quality_pass"])
        q8["rows"][0]["case_id"] = "other"
        with self.assertRaises(ValueError):
            kv.summarize([f16,q8])

    def test_deadline_and_swap_budget(self):
        with self.assertRaises(TimeoutError), kv.time_limit(time.monotonic() - 1):
            self.fail("expired diagnostic ran")
        with self.assertRaises(ValueError):
            kv.assert_memory({"host_swap_used_mib": 0}, {"host_swap_used_mib": 129})

    def test_cli_default_never_executes(self):
        run = subprocess.run([sys.executable, str(kv.cpu.ROOT / "scripts/benchmark_keye_kv.py")],
                             capture_output=True, text=True, check=True)
        result = json.loads(run.stdout)
        self.assertEqual(result["status"], "NOT_EXECUTED")
        self.assertEqual(result["options"]["num_ctx"], 4096)
        self.assertEqual(result["options"]["num_gpu"], 0)

    def test_unsupported_host_blocked_not_estimated(self):
        with patch.object(kv.platform, "system", return_value="Linux"), patch.object(kv, "trial") as trial:
            result = kv.run(Path("/unused"), 1)
        self.assertEqual(result["status"], "blocked")
        self.assertNotIn("comparison", result)
        trial.assert_not_called()


if __name__ == "__main__":
    unittest.main()
