"""End-to-end check that a training adapter manifest is accepted only when intact."""
import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "training")]
import release_gate
import train_qwen3_4b_qlora as qlora

HOLDOUT_BYTES = b'{"id":"manifest-gate-holdout","prompt":"holdout fixture"}\n'
SHA = hashlib.sha256(HOLDOUT_BYTES).hexdigest()
CI = {"lower": 0.91, "upper": 0.99, "confidence_level": 0.95}
METRIC = {"score": 0.95, "sample_count": 10, "confidence_interval": CI}
CONFIG = ROOT / "training" / "qwen3_4b_qlora.json"


def passing_report(**overrides):
    report = {
        "model_revision": "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554",
        "adapter_revision": None,
        "dataset_hash": SHA,
        "judge_model_revision": "offline-rubric-v1@2026-12-24",
        "per_language": {"en": dict(METRIC)},
        "per_category": {"safety": dict(METRIC)},
        "confidence_intervals": dict(CI),
        "failure_list": [],
        "token_budget_metrics": {
            "transcript_event": "message.usage",
            "usage": {
                "prompt_tokens": 8, "completion_tokens": 4, "cached_tokens": 0,
                "retrieval_tokens": 0, "compression_ratio": 1.0,
            },
        },
    }
    report.update(overrides)
    return report


class AdapterManifestGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.report_path = self.root / "report.json"
        self.out_json = self.root / "gate.json"
        self.out_md = self.root / "gate.md"
        self.holdout_path = self.root / "holdout.jsonl"
        self.holdout_path.write_bytes(HOLDOUT_BYTES)
        self.dataset_manifest = self.root / "dataset-manifest.json"
        self.dataset_manifest.write_text(
            json.dumps({"holdout": {"sha256": SHA}, "holdout_file": "holdout.jsonl"}),
            encoding="utf-8")
        self.promotion_manifest = self.root / "promotion-manifest.json"
        self.adapter = self.root / "adapter"
        self.adapter.mkdir()
        self.weights = self.adapter / "adapter_model.safetensors"
        self.config = self.adapter / "adapter_config.json"
        self.weights.write_bytes(b"qlora-adapter-weights")
        self.config.write_text('{"peft_type":"LORA","r":16}\n', encoding="utf-8")
        self.manifest = self.adapter / "adapter_manifest.json"
        cfg = qlora.load_config(CONFIG)
        qlora.write_adapter_manifest(
            self.adapter, self.manifest, "d" * 64, qlora.sha256_file(CONFIG),
            cfg["base_model"], cfg["base_revision"], cfg["seed"], None)
        self.digest = qlora.sha256_file(self.weights)

    def tearDown(self):
        self.tmp.cleanup()

    def write_report(self, report):
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

    def run_cli(self):
        argv = [
            "--report", str(self.report_path),
            "--out-json", str(self.out_json),
            "--out-md", str(self.out_md),
            "--dataset-manifest", str(self.dataset_manifest),
            "--adapter-manifest", str(self.manifest),
            "--adapter-id", "qlora-candidate",
            "--adapter-path", "adapters/qlora-candidate",
            "--promotion-manifest", str(self.promotion_manifest),
        ]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return release_gate.main(argv)

    def test_training_manifest_fields_and_preflight_guards(self):
        cfg = qlora.load_config(CONFIG)
        qlora.set_deterministic_seed(cfg["seed"])
        qlora.assert_no_silent_fallback(cfg)
        self.assertEqual(qlora.check_vram_or_fail(cfg["min_vram_gb"], 16.0), 16.0)
        with self.assertRaises(RuntimeError):
            qlora.check_vram_or_fail(cfg["min_vram_gb"], 8.0)
        with self.assertRaises(RuntimeError):
            qlora.assert_no_silent_fallback(cfg, requested_precision="fp16")
        payload = qlora.verify_adapter_manifest(self.manifest)
        self.assertEqual(payload["promotion_mode"], "manual")
        self.assertIn("adapter_model.safetensors", payload["files"])
        self.assertIn("adapter_config.json", payload["files"])
        self.assertFalse((self.adapter / "adapter_manifest.json.tmp").exists())
        report = qlora.write_training_report(self.root / "train.json", self.root / "train.md", {
            "status": "not_run", "base_model": cfg["base_model"], "base_revision": cfg["base_revision"],
            "seed": cfg["seed"], "resumed_from": None, "summary": "Live GPU training was not executed.",
        })
        for key in qlora.REPORT_FIELDS:
            self.assertIn(key, report)

    def test_intact_training_manifest_writes_promotion_manifest_atomically(self):
        self.write_report(passing_report(adapter_revision={"revision": "qlora-candidate", "sha256": self.digest}))
        self.assertEqual(self.run_cli(), 0)
        self.assertTrue(self.promotion_manifest.is_file())
        self.assertFalse(self.promotion_manifest.with_name(self.promotion_manifest.name + ".tmp").exists())
        payload = json.loads(self.promotion_manifest.read_text(encoding="utf-8"))
        self.assertEqual(payload["adapter_id"], "qlora-candidate")
        self.assertEqual(payload["path"], "adapters/qlora-candidate")
        self.assertEqual(payload["checksums"]["adapter_model.safetensors"], self.digest)
        self.assertEqual(payload["checksums"]["adapter_config.json"], qlora.sha256_file(self.config))
        self.assertEqual(payload["decision"], "pass")
        self.assertEqual(payload["promotion_mode"], "manual")
        self.assertFalse(payload["runtime_defaults_modified"])
        self.assertEqual(
            release_gate.PROMOTION_MANIFEST_PATH,
            ROOT / "reports" / "eval" / "promotion-manifest.json")

    def test_tampered_weight_byte_fails_closed_and_keeps_prior_manifest(self):
        previous = {
            "adapter_id": "runtime-default",
            "path": "adapters/runtime-default",
            "checksums": {"adapter_model.safetensors": "c" * 64},
            "approval_status": "verified",
        }
        self.promotion_manifest.write_text(json.dumps(previous), encoding="utf-8")
        before = self.promotion_manifest.read_bytes()
        blob = bytearray(self.weights.read_bytes())
        blob[0] = blob[0] ^ 0x01
        self.weights.write_bytes(bytes(blob))
        self.write_report(passing_report(adapter_revision={"revision": "qlora-candidate", "sha256": self.digest}))
        self.assertEqual(self.run_cli(), 1)
        errors = json.loads(self.out_json.read_text(encoding="utf-8"))["errors"]
        self.assertTrue(any("checksum mismatch" in item for item in errors))
        self.assertEqual(self.promotion_manifest.read_bytes(), before)

    def test_tampered_config_byte_fails_closed_and_keeps_prior_manifest(self):
        previous = {"adapter_id": "runtime-default", "path": "adapters/runtime-default",
                    "checksums": {"adapter_config.json": "c" * 64}, "approval_status": "verified"}
        self.promotion_manifest.write_text(json.dumps(previous), encoding="utf-8")
        before = self.promotion_manifest.read_bytes()
        text = self.config.read_text(encoding="utf-8")
        self.config.write_text(text.replace("16", "32"), encoding="utf-8")
        self.write_report(passing_report(adapter_revision="qlora-candidate"))
        self.assertEqual(self.run_cli(), 1)
        errors = json.loads(self.out_json.read_text(encoding="utf-8"))["errors"]
        self.assertTrue(any("checksum mismatch" in item for item in errors))
        self.assertEqual(self.promotion_manifest.read_bytes(), before)

    def test_missing_weight_or_config_fails_closed_and_keeps_prior_manifest(self):
        previous = {"adapter_id": "runtime-default", "path": "adapters/runtime-default",
                    "checksums": {"adapter_model.safetensors": "c" * 64}, "approval_status": "verified"}
        self.promotion_manifest.write_text(json.dumps(previous), encoding="utf-8")
        before = self.promotion_manifest.read_bytes()
        self.write_report(passing_report(adapter_revision="qlora-candidate"))
        self.weights.unlink()
        self.assertEqual(self.run_cli(), 1)
        errors = json.loads(self.out_json.read_text(encoding="utf-8"))["errors"]
        self.assertTrue(any("adapter file missing" in item for item in errors))
        self.assertEqual(self.promotion_manifest.read_bytes(), before)
        self.weights.write_bytes(b"qlora-adapter-weights")
        self.config.unlink()
        self.assertEqual(self.run_cli(), 1)
        errors = json.loads(self.out_json.read_text(encoding="utf-8"))["errors"]
        self.assertTrue(any("adapter file missing" in item for item in errors))
        self.assertEqual(self.promotion_manifest.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
