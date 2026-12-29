import hashlib
import importlib.metadata
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from scripts import t4_fp16_preflight as p


class T4PreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.weights = self.root / "snapshot"
        self.weights.mkdir()
        self.files = {}
        for name, data in {"model.safetensors": b"weights", "tokenizer.json": b"tokenizer"}.items():
            (self.weights / name).write_bytes(data)
            self.files[name] = (len(data), hashlib.sha256(data).hexdigest())
        self.lock = p.common.locked_versions(p.ROOT)
        self.cuda = Mock()
        self.cuda.is_available.return_value = True
        self.cuda.device_count.return_value = 1
        self.cuda.get_device_name.return_value = "Tesla T4"
        self.cuda.get_device_capability.return_value = (7, 5)
        self.cuda.get_arch_list.return_value = ["sm_75"]
        self.uuid = "GPU-11111111-1111-1111-1111-111111111111"
        self.other_uuid = "GPU-22222222-2222-2222-2222-222222222222"
        self.cuda.get_device_properties.return_value = SimpleNamespace(total_memory=15 * p.GIB, uuid=self.uuid)
        self.cuda.mem_get_info.return_value = (14 * p.GIB, 15 * p.GIB)
        self.torch = SimpleNamespace(cuda=self.cuda, version=SimpleNamespace(cuda="12.8", hip=None))
        self.modules = {"torch": self.torch, "numpy": SimpleNamespace(__version__="fixture")}
        self.rows = [[self.uuid, "Tesla T4", "15360", "14336", "575.1"]]
        self.tasks = []
        self.output = self.root / "not-created" / "checkpoint"
        self.real_checked_pins = p.checked_pins
        self.patches = [patch.dict(os.environ, {}),
                        patch.object(p, "checked_pins", return_value=(self.lock, self.files)),
                        patch.object(p.importlib.metadata, "version", side_effect=lambda name: self.lock[name] + "+fixture"),
                        patch.object(p.importlib, "import_module", side_effect=lambda name: self.modules.get(name, object())),
                        patch.object(p.shutil, "which", return_value="/bin/nvidia-smi"),
                        patch.object(p, "smi", side_effect=lambda command, options: self.tasks if any("--query-compute-apps" in opt for opt in options) else self.rows),
                        patch.object(p.shutil, "disk_usage", return_value=SimpleNamespace(free=50 * p.GIB))]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)

    def run_check(self):
        args = p.parser().parse_args(["--weights-dir", str(self.weights), "--checkpoint-dir", str(self.output)])
        result = p.evaluate(args, self.root)
        self.assertIs(result["execution_authorized"], False)
        self.assertIs(result["private_data_required"], False)
        self.assertEqual(result["live_probe_status"], "UNVERIFIED")
        self.assertEqual(result["promotion"], "NON_PROMOTABLE")
        self.assertFalse(self.output.exists())
        self.assertNotIn(self.uuid, json.dumps(result))
        self.cuda.is_bf16_supported.assert_not_called()
        self.cuda.empty_cache.assert_not_called()
        self.cuda.reset_peak_memory_stats.assert_not_called()
        return result, {c["id"]: c["status"] for c in result["checks"]}

    def test_single_t4_under_bf16_vram_threshold_passes_preflight_only(self):
        result, checks = self.run_check()
        self.assertEqual(result["overall"], "PASS")
        self.assertEqual(result["hardware"]["device_total_bytes"], 15 * p.GIB)
        self.assertEqual(result["hardware"]["cuda_free_bytes"], 14 * p.GIB)
        self.assertTrue(all(s == "PASS" for s in checks.values()))
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")

    def test_two_visible_devices_fail_before_memory_query(self):
        self.cuda.device_count.return_value = 2
        result, checks = self.run_check()
        self.assertEqual(checks["hardware"], "FAIL")
        self.assertEqual(result["exit_code"], 1)
        self.cuda.mem_get_info.assert_not_called()

    def test_wrong_name_capability_or_missing_arch_fails(self):
        for name, capability, arch in [("NVIDIA L4", (7, 5), ["sm_75"]),
                                       ("Tesla T4", (8, 0), ["sm_75"]),
                                       ("Tesla T4", (7, 5), ["sm_80"])]:
            self.cuda.get_device_name.return_value = name
            self.cuda.get_device_capability.return_value = capability
            self.cuda.get_arch_list.return_value = arch
            with self.subTest(name=name, capability=capability, arch=arch):
                self.assertEqual(self.run_check()[1]["hardware"], "FAIL")
        self.cuda.mem_get_info.assert_not_called()

    def test_two_physical_devices_one_visible_requires_exact_uuid(self):
        self.rows.append([self.other_uuid, "Tesla T4", "15360", "14336", "575.1"])
        self.assertEqual(self.run_check()[0]["overall"], "PASS")
        self.assertIn(f"--id={self.uuid}", p.smi.call_args.args[1])
        self.cuda.get_device_properties.return_value.uuid = None
        self.assertEqual(self.run_check()[1]["smi"], "BLOCKED")

    def test_early_headroom_failure_and_invalid_memory(self):
        self.cuda.mem_get_info.return_value = (p.GIB, 15 * p.GIB)
        self.assertEqual(self.run_check()[1]["hardware"], "FAIL")
        self.cuda.mem_get_info.return_value = (16 * p.GIB, 15 * p.GIB)
        self.assertEqual(self.run_check()[1]["hardware"], "FAIL")
        self.cuda.mem_get_info.return_value = (14 * p.GIB, 15 * p.GIB)
        self.rows[0][3] = "1024"
        self.assertEqual(self.run_check()[1]["smi"], "FAIL")

    def test_missing_cuda_process_query_or_busy_gpu_blocks(self):
        p.shutil.which.return_value = None
        self.assertEqual(self.run_check()[1]["smi"], "BLOCKED")
        p.shutil.which.return_value = "/bin/nvidia-smi"
        self.tasks = [[str(os.getpid() + 1)]]
        self.assertEqual(self.run_check()[1]["smi"], "BLOCKED")
        self.tasks = [["unknown"]]
        self.assertEqual(self.run_check()[1]["smi"], "BLOCKED")

    def test_missing_or_wrong_version_dependency_cannot_pass(self):
        for version_side_effect, expected in [(importlib.metadata.PackageNotFoundError("torch"), "BLOCKED"),
                                              (lambda name: "0.0.0", "FAIL")]:
            with patch.object(p.importlib.metadata, "version", side_effect=version_side_effect):
                result, checks = self.run_check()
                self.assertEqual(checks["torch"], expected)
                self.assertNotEqual(result["overall"], "PASS")

    def test_full_digest_detects_same_length_weights_tamper_and_unexpected_files(self):
        (self.weights / "model.safetensors").write_bytes(b"WEIGHTS")
        self.assertEqual(self.run_check()[1]["snapshot"], "FAIL")
        (self.weights / "model.safetensors").write_bytes(b"weights")
        (self.weights / "chat_template.jinja").write_text("untrusted")
        self.assertEqual(self.run_check()[1]["snapshot"], "FAIL")
        (self.weights / "tokenizer.json").unlink()
        self.assertEqual(self.run_check()[1]["snapshot"], "BLOCKED")

    def test_pin_failure_stops_before_hardware_or_snapshot_access(self):
        p.checked_pins.side_effect = ValueError("private path")
        result, checks = self.run_check()
        self.assertEqual(checks["pins"], "FAIL")
        self.assertNotIn("private path", json.dumps(result))
        self.cuda.is_available.assert_not_called()

    def test_insufficient_disk_is_failure(self):
        p.shutil.disk_usage.return_value = SimpleNamespace(free=p.GIB)
        self.assertEqual(self.run_check()[1]["disk"], "FAIL")

    def test_original_and_experimental_config_hash_tamper_rejected(self):
        for entry in (p.common.DEFAULT_CONFIG, p.EXPERIMENT_CONFIG,
                      "scripts/qwen3-4b-cuda-requirements.txt", "src/train_qwen3_4b.py"):
            path = self.root / entry
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(p.ROOT / entry, path)
        self.real_checked_pins(self.root)
        for entry in (p.common.DEFAULT_CONFIG, p.EXPERIMENT_CONFIG, "scripts/qwen3-4b-cuda-requirements.txt"):
            path = self.root / entry
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                self.real_checked_pins(self.root)
            path.write_bytes(original)
        path = self.root / "src/train_qwen3_4b.py"
        path.write_text(path.read_text().replace("3957900840", "3957900841"))
        with self.assertRaisesRegex(ValueError, "snapshot metadata mismatch"):
            self.real_checked_pins(self.root)

    def test_actual_public_pins_declarations_match(self):
        lock, files = self.real_checked_pins(p.ROOT)
        self.assertIn("torch", lock)
        self.assertEqual(len(files), 11)


if __name__ == "__main__":
    unittest.main()
