"""Offline unit tests for the Qwen3-4B QLoRA path. No live GPU metrics."""
import json, os, random, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import train_qwen3_4b_qlora as qlora
CONFIG = ROOT / "qwen3_4b_qlora.json"

class QwenQLoRATests(unittest.TestCase):
    def test_load_valid_config(self):
        cfg = qlora.load_config(CONFIG)
        self.assertEqual((cfg["base_model"], cfg["seed"], cfg["promotion_mode"]),
                         ("Qwen/Qwen3-4B-Instruct-2507", 42, "manual"))
        self.assertTrue(cfg["assistant_only_loss"] and cfg["include_closing_tokens"])
        self.assertEqual(cfg["quantization"]["quant_type"], "nf4")

    def test_rejects_invalid_config(self):
        base = json.loads(CONFIG.read_text(encoding="utf-8"))
        for key, value, drop in (("min_vram_gb", None, True), ("promotion_mode", "auto", False),
                                 ("assistant_only_loss", False, False)):
            broken = dict(base); broken.pop(key) if drop else broken.__setitem__(key, value)
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "bad.json"; path.write_text(json.dumps(broken), encoding="utf-8")
                with self.assertRaises(ValueError):
                    qlora.load_config(path)

    def test_deterministic_seed(self):
        qlora.set_deterministic_seed(42); first = [random.random() for _ in range(4)]
        qlora.set_deterministic_seed(42)
        self.assertEqual(first, [random.random() for _ in range(4)])
        self.assertEqual(os.environ["PYTHONHASHSEED"], "42")
        try:
            import numpy as np
            qlora.set_deterministic_seed(42); numpy_first = np.random.rand(3).tolist()
            qlora.set_deterministic_seed(42)
            self.assertEqual(numpy_first, np.random.rand(3).tolist())
        except ImportError:
            pass

    def test_resume_checkpoint_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(qlora.resolve_resume_checkpoint(root))
            (root / "checkpoint-10").mkdir(); (root / "checkpoint-20").mkdir(); (root / "notes").mkdir()
            self.assertEqual(Path(qlora.resolve_resume_checkpoint(root)).name, "checkpoint-20")
            self.assertEqual(qlora.resolve_resume_checkpoint(root, root / "checkpoint-10"), str(root / "checkpoint-10"))
            with self.assertRaises(FileNotFoundError):
                qlora.resolve_resume_checkpoint(root, root / "missing")

    def test_assistant_only_labels_include_closing_tokens(self):
        tokens = [1, 2, 3, 4, 5, 6, 7]
        self.assertEqual(qlora.build_assistant_only_labels(tokens, [(3, 5)]), [-100, -100, -100, 4, 5, 6, -100])
        with self.assertRaises(ValueError):
            qlora.build_assistant_only_labels(tokens, [(3, 9)])
        with self.assertRaises(ValueError):
            qlora.build_assistant_only_labels(tokens, [(4, 2)])

    def test_vram_guard_fail_closed_without_mutating_config(self):
        before, cfg = CONFIG.read_text(encoding="utf-8"), qlora.load_config(CONFIG)
        self.assertEqual(qlora.check_vram_or_fail(cfg["min_vram_gb"], 16.0), 16.0)
        self.assertEqual(qlora.check_vram_or_fail(cfg["min_vram_gb"], 24.0), 24.0)
        with self.assertRaises(RuntimeError):
            qlora.check_vram_or_fail(cfg["min_vram_gb"], 8.0)
        with patch.object(qlora, "detect_vram_gb", return_value=None):
            with self.assertRaises(RuntimeError):
                qlora.check_vram_or_fail(cfg["min_vram_gb"])
        after = qlora.load_config(CONFIG)
        self.assertEqual(CONFIG.read_text(encoding="utf-8"), before)
        self.assertEqual((after["base_model"], after["quantization"]), (cfg["base_model"], cfg["quantization"]))
        qlora.assert_no_silent_fallback(cfg)
        with self.assertRaises(RuntimeError):
            qlora.assert_no_silent_fallback(cfg, requested_model="Qwen/Qwen3-1.7B")
        with self.assertRaises(RuntimeError):
            qlora.assert_no_silent_fallback(cfg, requested_precision="fp16")
        broken = dict(cfg); broken["quantization"] = dict(cfg["quantization"]); broken["quantization"]["compute_dtype"] = "fp16"
        with self.assertRaises(RuntimeError):
            qlora.assert_no_silent_fallback(broken)
        self.assertEqual(qlora.load_config(CONFIG)["base_model"], "Qwen/Qwen3-4B-Instruct-2507")
        self.assertEqual(qlora.load_config(CONFIG)["quantization"]["compute_dtype"], "bf16")

    def test_adapter_manifest_and_report_detect_tamper(self):
        cfg = qlora.load_config(CONFIG)
        with tempfile.TemporaryDirectory() as tmp:
            adapter = Path(tmp) / "adapter"; adapter.mkdir()
            (adapter / "adapter_config.json").write_text("{}", encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            manifest_path = adapter / "adapter_manifest.json"
            qlora.write_adapter_manifest(adapter, manifest_path, "d" * 64, qlora.sha256_file(CONFIG),
                                         cfg["base_model"], cfg["base_revision"], cfg["seed"], None)
            self.assertEqual(qlora.verify_adapter_manifest(manifest_path)["promotion_mode"], "manual")
            report = qlora.write_training_report(Path(tmp) / "report.json", Path(tmp) / "report.md", {
                "status": "not_run", "base_model": cfg["base_model"], "base_revision": cfg["base_revision"],
                "seed": cfg["seed"], "resumed_from": None, "summary": "Live GPU training was not executed."})
            self.assertFalse(report["runtime_defaults_modified"])
            self.assertEqual(report["train_loss_curve"], [])
            self.assertEqual(report["eval_loss_curve"], [])
            self.assertIsNone(report["tokens_per_second"])
            self.assertIsNone(report["peak_vram_gb"])
            self.assertIsNone(report["wall_clock_seconds"])
            qlora.validate_training_report(report)
            with self.assertRaises(ValueError):
                qlora.validate_training_report({"status": "not_run"})
            self.assertIn("manual", Path(tmp, "report.md").read_text(encoding="utf-8"))
            (adapter / "adapter_model.safetensors").write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                qlora.verify_adapter_manifest(manifest_path)

    def test_rejects_unpinned_model_or_precision(self):
        base = json.loads(CONFIG.read_text(encoding="utf-8"))
        for key, value in (("base_model", "Qwen/Qwen2.5-3B-Instruct"), ("base_revision", "main")):
            broken = dict(base); broken[key] = value
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "bad.json"; path.write_text(json.dumps(broken), encoding="utf-8")
                with self.assertRaises(ValueError):
                    qlora.load_config(path)
        broken = dict(base); broken["quantization"] = dict(base["quantization"]); broken["quantization"]["compute_dtype"] = "fp16"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.json"; path.write_text(json.dumps(broken), encoding="utf-8")
            with self.assertRaises(ValueError):
                qlora.load_config(path)

if __name__ == "__main__":
    unittest.main()
