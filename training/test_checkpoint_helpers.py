"""Offline unit tests for the shared checkpoint and training-manifest path. No live GPU metrics."""
import json, os, random, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import checkpoint_integrity as qlora
CONFIG = ROOT / "experiments/gemma4_e4b_candidate.json"

class CheckpointHelperTests(unittest.TestCase):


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


    def test_adapter_manifest_and_report_detect_tamper(self):
        cfg = json.loads(CONFIG.read_text())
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


if __name__ == "__main__":
    unittest.main()
