import contextlib
import hashlib
import importlib.util
import io
import json
import sys
import tempfile
import urllib.error
import urllib.request
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("gpu_preflight", ROOT / "scripts/gpu_preflight.py")
preflight = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(preflight)


class GpuPreflightTests(unittest.TestCase):
    def setUp(self):
        self.location = tempfile.TemporaryDirectory()
        self.addCleanup(self.location.cleanup)
        self.root = Path(self.location.name)
        self.config = self.root / preflight.DEFAULT_CONFIG
        self.config.parent.mkdir(parents=True)
        self.config.write_text(json.dumps({"base_model": preflight.BASE_MODEL, "base_revision": preflight.BASE_REVISION,
                                           "min_vram_gb": 16.0, "dataset_path": "private/train-candidates.jsonl",
                                           "output_dir": "checkpoints/candidate"}), encoding="utf-8")
        self.digest = hashlib.sha256(self.config.read_bytes()).hexdigest()
        self.status = self.config.with_name(preflight.STATUS_NAME)
        self.status.write_text(json.dumps({"config_sha256": self.digest}), encoding="utf-8")
        (self.config.parent / "private").mkdir()
        self.private_data = self.config.parent / "private/train-candidates.jsonl"
        self.private_data.write_bytes(b"synthetic test fixture only; never parse")
        self.weights = self.root / "pinned-snapshot"
        self.weights.mkdir()
        self.metadata = {}
        for name, content in {"model-00001-of-00001.safetensors": b"weights", "model.safetensors.index.json": b"index",
                              "config.json": b"config", "tokenizer.json": b"tokenizer"}.items():
            (self.weights / name).write_bytes(content)
            self.metadata[name] = (len(content), hashlib.sha256(content).hexdigest())
        self.tokenizer = ("config.json", "tokenizer.json")
        self.cuda = Mock()
        self.cuda.is_available.return_value = True
        self.cuda.device_count.return_value = 1
        self.cuda.get_device_name.return_value = "NVIDIA L4"
        self.cuda.get_device_capability.return_value = (8, 9)
        self.cuda.is_bf16_supported.return_value = True
        self.cuda.get_device_properties.return_value = SimpleNamespace(total_memory=24 * preflight.GIB)
        self.torch = SimpleNamespace(cuda=self.cuda, version=SimpleNamespace(cuda="fixture", hip=None))
        self.modules = {"torch": self.torch, "bitsandbytes": object(), "transformers": object(), "peft": object(), "numpy": object()}
        self.lock = {"torch": "2.13.0", "transformers": "5.27.1", "peft": "0.22.0", "accelerate": "1.16.0", "bitsandbytes": "0.51.0", "huggingface-hub": "2.8.0", "safetensors": "0.8.0", "setuptools": "84.1.0"}
        self.patches = [patch.dict(preflight.os.environ, {}), patch.object(preflight, "ROOT", self.root), patch.object(preflight, "REVIEWED_CONFIG_SHA256", self.digest),
                        patch.object(preflight, "locked_versions", return_value=self.lock),
                        patch.object(preflight.importlib, "import_module", side_effect=self.load_module),
                        patch.object(preflight.importlib.metadata, "version", side_effect=lambda name: self.lock[name]),
                        patch.object(preflight, "declared_snapshot_files", return_value=(self.metadata, self.tokenizer)),
                        patch.object(preflight.shutil, "disk_usage", return_value=SimpleNamespace(free=100 * preflight.GIB)),
                        patch.object(preflight.shutil, "which", return_value=None),
                        patch.object(preflight, "probe_network", side_effect=AssertionError("network disabled"))]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def load_module(self, name):
        if name not in self.modules:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return self.modules[name]

    def evaluate(self, *args):
        parsed = preflight.parser().parse_args(["--weights-dir", str(self.weights), *args])
        result = preflight.evaluate(parsed, root=self.root)
        self.assertEqual(list(result), ["overall", "exit_code", "checks", "config_path", "config_sha256", "generated_at"])
        self.assertEqual([c["id"] for c in result["checks"]], [f"C{i}" for i in range(1, 18)])
        return result, {c["id"]: c for c in result["checks"]}

    def test_mock_24gib_single_native_bf16_host_all_checks_pass(self):
        result, checks = self.evaluate()
        self.assertEqual(result["overall"], "PASS")
        self.assertEqual(result["exit_code"], 0)
        self.assertTrue(all(c["status"] == "PASS" for c in checks.values()))
        self.assertIn("24.00 GiB", checks["C6"]["detail"])
        self.assertIn("skipped", checks["C17"]["detail"])
        self.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        preflight.probe_network.assert_not_called()

    def test_intel_mac_missing_torch_cuda_is_blocked(self):
        self.modules.pop("torch")
        result, checks = self.evaluate()
        self.assertEqual(result["overall"], "BLOCKED")
        self.assertEqual(result["exit_code"], 1)
        self.assertEqual(checks["C2"]["status"], "BLOCKED")
        self.assertEqual(checks["C3"]["status"], "BLOCKED")
        self.assertIn("No module named 'torch'", checks["C2"]["detail"])
        self.assertIn("No module named 'torch'", checks["C3"]["detail"])

    def test_t4_native_bf16_rejected_even_when_emulation_api_returns_true(self):
        self.cuda.get_device_name.return_value = "Tesla T4"
        self.cuda.get_device_capability.return_value = (7, 5)
        result, checks = self.evaluate()
        self.assertEqual(checks["C5"]["status"], "FAIL")
        self.assertEqual(result["exit_code"], 1)
        self.assertIn("Tesla T4", checks["C5"]["detail"])
        self.cuda.is_bf16_supported.assert_not_called()

    def test_emulation_flag_never_accepted(self):
        self.cuda.is_bf16_supported.return_value = False
        result, checks = self.evaluate()
        self.assertEqual(checks["C5"]["status"], "FAIL")
        self.cuda.is_bf16_supported.assert_called_once_with(including_emulation=False)
        self.assertEqual(result["exit_code"], 1)

    def test_two_gpus_cannot_satisfy_single_device_vram(self):
        self.cuda.device_count.return_value = 2
        result, checks = self.evaluate()
        self.assertEqual(checks["C4"]["status"], "FAIL")
        self.assertEqual(checks["C6"]["status"], "BLOCKED")
        self.cuda.get_device_properties.assert_not_called()
        self.assertEqual(result["exit_code"], 1)

    def test_under_vram_threshold_uses_config_not_summed_capacity(self):
        self.cuda.get_device_properties.return_value = SimpleNamespace(total_memory=15 * preflight.GIB)
        result, checks = self.evaluate()
        self.assertEqual(checks["C6"]["status"], "FAIL")
        self.assertEqual(result["exit_code"], 1)

    def test_missing_config_never_falls_back_to_generic(self):
        self.config.unlink()
        result, checks = self.evaluate()
        self.assertEqual(checks["C10"]["status"], "FAIL")
        self.assertEqual(checks["C11"]["status"], "BLOCKED")
        self.assertEqual(checks["C6"]["status"], "BLOCKED")
        self.assertIsNone(result["config_sha256"])
        self.assertTrue(all(checks[f"C{i}"]["status"] == "BLOCKED" for i in range(12, 18)))

    def test_config_hash_mismatch_stops_further_checks(self):
        self.config.write_text("{}", encoding="utf-8")
        result, checks = self.evaluate("--check-network")
        self.assertEqual(result["overall"], "FAIL")
        self.assertEqual(checks["C11"]["status"], "FAIL")
        self.assertTrue(all(checks[f"C{i}"]["status"] == "BLOCKED" for i in range(12, 18)))
        preflight.probe_network.assert_not_called()
        preflight.declared_snapshot_files.assert_not_called()

    def test_missing_status_blocks_without_further_checks(self):
        self.status.unlink()
        result, checks = self.evaluate("--check-network")
        self.assertEqual(checks["C11"]["status"], "BLOCKED")
        self.assertTrue(all(checks[f"C{i}"]["status"] == "BLOCKED" for i in range(12, 18)))
        preflight.probe_network.assert_not_called()

    def test_status_digest_mismatch_even_if_config_pin_matches(self):
        self.status.write_text(json.dumps({"config_sha256": "0" * 64}), encoding="utf-8")
        result, checks = self.evaluate()
        self.assertEqual(result["overall"], "FAIL")
        self.assertEqual(checks["C11"]["status"], "FAIL")
        self.assertEqual(checks["C13"]["status"], "BLOCKED")

    def test_optional_network_status_200_and_404_mocked(self):
        preflight.probe_network.side_effect = None
        preflight.probe_network.return_value = 200
        result, checks = self.evaluate("--check-network")
        self.assertEqual(result["exit_code"], 0)
        self.assertIn("HTTP 200", checks["C13"]["detail"])
        preflight.probe_network.return_value = 404
        result, checks = self.evaluate("--check-network")
        self.assertEqual(checks["C13"]["status"], "FAIL")
        self.assertEqual(result["exit_code"], 1)

    def test_http_probe_uses_only_pinned_public_metadata_and_mocks_200_404(self):
        helper = self.patches[-1]
        helper.stop()
        try:
            reply = Mock()
            reply.__enter__ = Mock(return_value=SimpleNamespace(status=200))
            reply.__exit__ = Mock(return_value=False)
            opener = Mock()
            opener.open.return_value = reply
            with patch.object(urllib.request, "build_opener", return_value=opener) as build:
                self.assertEqual(preflight.probe_network(), 200)
                request = opener.open.call_args.args[0]
                self.assertEqual(request.full_url, preflight.MODEL_METADATA_URL)
                self.assertIsNone(request.get_header("Authorization"))
                self.assertEqual(request.get_method(), "GET")
                self.assertEqual(build.call_args.args[0].proxies, {})
                opener.open.side_effect = urllib.error.HTTPError(preflight.MODEL_METADATA_URL, 404, "fixture", None, None)
                self.assertEqual(preflight.probe_network(), 404)
        finally:
            helper.start()

    def test_network_200_does_not_replace_local_snapshot(self):
        (self.weights / "model-00001-of-00001.safetensors").unlink()
        preflight.probe_network.side_effect = None
        preflight.probe_network.return_value = 200
        result, checks = self.evaluate("--check-network")
        self.assertEqual(checks["C13"]["status"], "BLOCKED")
        self.assertEqual(result["exit_code"], 1)

    def test_tokenizer_hash_mismatch_and_private_contents_never_opened(self):
        (self.weights / "tokenizer.json").write_bytes(b"corrupted")
        original_open = Path.open
        def refuse_private_read(path, *args, **kwargs):
            if path == self.private_data:
                raise AssertionError("private data must not be opened")
            return original_open(path, *args, **kwargs)
        with patch.object(Path, "open", refuse_private_read):
            result, checks = self.evaluate()
        self.assertEqual(checks["C14"]["status"], "FAIL")
        self.assertEqual(checks["C15"]["status"], "PASS")
        self.assertEqual(result["exit_code"], 1)

    def test_dataset_parent_without_declared_file_is_not_ready(self):
        self.private_data.unlink()
        result, checks = self.evaluate()
        self.assertEqual(checks["C15"]["status"], "BLOCKED")
        self.assertEqual(result["exit_code"], 1)

    def test_known_non_nvidia_device_name_is_rejected(self):
        self.cuda.get_device_name.return_value = "AMD Radeon"
        result, checks = self.evaluate()
        self.assertEqual(checks["C4"]["status"], "FAIL")
        self.assertEqual(result["exit_code"], 1)

    def test_unavailable_native_bf16_api_fails_closed(self):
        self.cuda.is_bf16_supported.side_effect = TypeError("keyword unsupported")
        result, checks = self.evaluate()
        self.assertEqual(checks["C5"]["status"], "BLOCKED")
        self.assertEqual(result["exit_code"], 1)

    def test_gpu_process_query_is_read_only_and_blocks_competing_processes(self):
        preflight.shutil.which.return_value = "/mock/nvidia-smi"
        with patch.object(preflight.subprocess, "run", return_value=SimpleNamespace(returncode=0, stdout="123456789\n")) as query:
            result, checks = self.evaluate()
            self.assertEqual(checks["C17"]["status"], "BLOCKED")
            self.assertNotIn("123456789", checks["C17"]["detail"])
            self.assertEqual(query.call_args.args[0], ["/mock/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"])
            self.assertEqual(result["exit_code"], 1)

    def test_default_run_no_writes_or_network_and_json_only(self):
        def snapshot():
            return {str(path.relative_to(self.root)): (path.stat().st_mtime_ns, hashlib.sha256(path.read_bytes()).hexdigest()) if path.is_file() else (path.stat().st_mtime_ns, None) for path in self.root.rglob("*")}
        before = snapshot()
        original_evaluate = preflight.evaluate
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.object(preflight, "evaluate", side_effect=lambda parsed: original_evaluate(parsed, root=self.root)):
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                self.assertEqual(preflight.main(["--weights-dir", str(self.weights), "--json-only"]), 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["overall"], "PASS")
        self.assertEqual(len(result["checks"]), 17)
        self.assertEqual(stderr.getvalue(), "")
        self.assertEqual(before, snapshot())
        preflight.probe_network.assert_not_called()


if __name__ == "__main__":
    unittest.main()
