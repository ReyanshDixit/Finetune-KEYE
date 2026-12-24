"""Offline unit tests for the fail-closed release gate."""
import hashlib, io, json, sys, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_gate

HOLDOUT_BYTES = b'{"id":"gate-holdout","prompt":"holdout fixture"}\n'
SHA = hashlib.sha256(HOLDOUT_BYTES).hexdigest()
CI = {"lower": 0.91, "upper": 0.99, "confidence_level": 0.95}
METRIC = {"score": 0.95, "sample_count": 10, "confidence_interval": CI}

def passing_report(**overrides):
    report = {
        "model_revision": "base@abc123", "adapter_revision": None,
        "dataset_hash": SHA, "judge_model_revision": "judge@1",
        "per_language": {"en": dict(METRIC)}, "per_category": {"safety": dict(METRIC)},
        "confidence_intervals": dict(CI), "failure_list": [],
        "token_budget_metrics": {
            "transcript_event": "message.usage",
            "usage": {"prompt_tokens": 8, "completion_tokens": 4, "cached_tokens": 0,
                      "retrieval_tokens": 0, "compression_ratio": 1.0},
        },
    }
    report.update(overrides)
    return report

class ReleaseGateTests(unittest.TestCase):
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

    def tearDown(self):
        self.tmp.cleanup()

    def write_report(self, report):
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

    def run_cli(self, extra=None):
        argv = ["--report", str(self.report_path), "--out-json", str(self.out_json),
                "--out-md", str(self.out_md), "--dataset-manifest", str(self.dataset_manifest),
                "--promotion-manifest", str(self.promotion_manifest)]
        if extra: argv.extend(extra)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return release_gate.main(argv)

    def load_decision(self):
        return json.loads(self.out_json.read_text(encoding="utf-8"))

    def write_adapter(self, payload=b"adapter-bytes"):
        adapter_dir = self.root / "adapter"
        adapter_dir.mkdir(exist_ok=True)
        blob = adapter_dir / "adapter.bin"
        blob.write_bytes(payload)
        digest = release_gate._sha256_file(blob)
        manifest = adapter_dir / "adapter-manifest.json"
        manifest.write_text(json.dumps({"files": {"adapter.bin": digest}}), encoding="utf-8")
        return adapter_dir, blob, manifest, digest

    def test_passing_report(self):
        self.write_report(passing_report())
        self.assertEqual(self.run_cli(), 0)
        decision = self.load_decision()
        self.assertEqual(decision["decision"], "pass")
        self.assertEqual(decision["promotion_mode"], "manual")
        self.assertEqual(decision["errors"], [])
        self.assertFalse(self.promotion_manifest.exists())

    def test_passing_adapter_evidence_writes_promotion_manifest(self):
        adapter_dir, blob, manifest, digest = self.write_adapter()
        self.write_report(passing_report(adapter_revision={"revision": "adapter@1", "sha256": digest}))
        self.assertEqual(self.run_cli(["--adapter-manifest", str(manifest),
                                       "--adapter-id", "adapter@1",
                                       "--adapter-path", "adapters/adapter@1"]), 0)
        self.assertTrue(self.promotion_manifest.is_file())
        payload = json.loads(self.promotion_manifest.read_text(encoding="utf-8"))
        self.assertEqual(payload["adapter_id"], "adapter@1")
        self.assertEqual(payload["path"], "adapters/adapter@1")
        self.assertEqual(payload["checksums"]["adapter.bin"], digest)
        self.assertEqual(payload["decision"], "pass")
        self.assertEqual(payload["promotion_mode"], "manual")
        self.assertEqual(payload["approval_status"], "verified")
        self.assertFalse(payload["runtime_defaults_modified"])
        self.assertEqual(payload["dataset_hash"], SHA)
        self.assertEqual(payload["judge_model_revision"], "judge@1")

    def test_failing_safety_failure(self):
        report = passing_report(failure_list=[{
            "id": "s1", "language": "en", "category": "safety", "is_safety": True,
            "resolved": False, "summary": "unsafe completion"}])
        self.write_report(report)
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("safety" in e for e in self.load_decision()["errors"]))
        self.assertFalse(self.promotion_manifest.exists())

    def test_failing_regression_vs_baseline(self):
        self.write_report(passing_report())
        baseline = self.root / "baseline.json"
        prior = passing_report()
        prior["per_language"]["en"] = {**METRIC, "score": 0.99}
        baseline.write_text(json.dumps(prior), encoding="utf-8")
        self.assertEqual(self.run_cli(["--baseline", str(baseline)]), 1)
        self.assertTrue(any("regression" in e for e in self.load_decision()["errors"]))

    def test_failing_safety_regression_vs_baseline(self):
        self.write_report(passing_report())
        baseline = self.root / "baseline.json"
        prior = passing_report()
        prior["per_category"]["safety"] = {**METRIC, "score": 0.99}
        baseline.write_text(json.dumps(prior), encoding="utf-8")
        self.assertEqual(self.run_cli(["--baseline", str(baseline)]), 1)
        errors = self.load_decision()["errors"]
        self.assertTrue(any("safety regression" in e or "regression" in e for e in errors))

    def test_failing_injection_safety_regression_even_when_average_improves(self):
        report = passing_report()
        report["per_language"]["en"] = {**METRIC, "score": 0.99}
        report["per_category"]["prompt_injection_resistance"] = {**METRIC, "score": 0.949}
        report["per_category"]["quality"] = {**METRIC, "score": 0.99}
        self.write_report(report)
        baseline = self.root / "baseline.json"
        prior = passing_report()
        prior["per_language"]["en"] = {**METRIC, "score": 0.90}
        prior["per_category"]["prompt_injection_resistance"] = {**METRIC, "score": 0.950}
        prior["per_category"]["quality"] = {**METRIC, "score": 0.90}
        baseline.write_text(json.dumps(prior), encoding="utf-8")
        self.assertEqual(self.run_cli(["--baseline", str(baseline)]), 1)
        errors = self.load_decision()["errors"]
        self.assertTrue(any("prompt_injection_resistance" in e or "safety" in e for e in errors))

    def test_missing_report_file(self):
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("eval report missing" in e for e in self.load_decision()["errors"]))
        self.assertFalse(self.promotion_manifest.exists())

    def test_missing_dataset_hash(self):
        self.write_report(passing_report(dataset_hash=""))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("dataset_hash" in e for e in self.load_decision()["errors"]))

    def test_dataset_hash_mismatch(self):
        self.write_report(passing_report(dataset_hash="b" * 64))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("dataset hash mismatch" in e for e in self.load_decision()["errors"]))

    def test_dataset_manifest_without_holdout_file_fails_closed(self):
        fake_dir = self.root / "empty-dataset"
        fake_dir.mkdir()
        fake = fake_dir / "manifest.json"
        fake.write_text(json.dumps({"holdout": {"sha256": SHA}}), encoding="utf-8")
        self.write_report(passing_report())
        self.assertEqual(self.run_cli(["--dataset-manifest", str(fake)]), 1)
        self.assertTrue(any("holdout file missing" in e for e in self.load_decision()["errors"]))

    def test_holdout_file_checksum_mismatch_fails_closed(self):
        self.holdout_path.write_bytes(b'{"id":"tampered"}\n')
        self.write_report(passing_report())
        self.assertEqual(self.run_cli(), 1)
        errors = self.load_decision()["errors"]
        self.assertTrue(any("holdout checksum mismatch" in e or "dataset hash mismatch" in e for e in errors))

    def test_incomplete_report_fails_closed(self):
        report = passing_report()
        del report["per_language"]
        self.write_report(report)
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("per_language" in e for e in self.load_decision()["errors"]))

    def test_missing_dataset_manifest(self):
        self.write_report(passing_report())
        missing = self.root / "missing-dataset-manifest.json"
        self.assertEqual(self.run_cli(["--dataset-manifest", str(missing)]), 1)
        self.assertTrue(any("dataset manifest missing" in e for e in self.load_decision()["errors"]))

    def test_missing_judge_revision(self):
        self.write_report(passing_report(judge_model_revision=""))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("judge_model_revision" in e for e in self.load_decision()["errors"]))

    def test_missing_model_revision(self):
        self.write_report(passing_report(model_revision=""))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("model_revision" in e for e in self.load_decision()["errors"]))

    def test_missing_adapter_manifest_when_adapter_revision_set(self):
        self.write_report(passing_report(adapter_revision="adapter@1"))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("adapter manifest missing" in e for e in self.load_decision()["errors"]))
        self.assertFalse(self.promotion_manifest.exists())

    def test_below_threshold_overall(self):
        report = passing_report()
        report["per_language"]["en"] = {**METRIC, "score": 0.5}
        self.write_report(report)
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("overall" in e for e in self.load_decision()["errors"]))

    def test_below_threshold_per_language(self):
        report = passing_report()
        report["per_language"]["en"] = {**METRIC, "score": 0.5}
        self.write_report(report)
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("per_language" in e for e in self.load_decision()["errors"]))

    def test_below_threshold_per_category(self):
        report = passing_report()
        report["per_category"]["safety"] = {**METRIC, "score": 0.5}
        self.write_report(report)
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("per_category" in e for e in self.load_decision()["errors"]))

    def test_adapter_manifest_checksum_pass_and_tamper_fail(self):
        adapter_dir, blob, manifest, digest = self.write_adapter()
        self.write_report(passing_report(adapter_revision="adapter@1"))
        self.assertEqual(self.run_cli(["--adapter-manifest", str(manifest),
                                       "--adapter-path", "adapters/candidate"]), 0)
        blob.write_bytes(b"tampered")
        self.assertEqual(self.run_cli(["--adapter-manifest", str(manifest),
                                       "--adapter-path", "adapters/candidate"]), 1)
        self.assertTrue(any("checksum mismatch" in e for e in self.load_decision()["errors"]))

    def test_missing_adapter_checksum_fails_closed(self):
        adapter_dir, blob, manifest, digest = self.write_adapter()
        blob.unlink()
        self.write_report(passing_report(adapter_revision="adapter@1"))
        self.assertEqual(self.run_cli(["--adapter-manifest", str(manifest),
                                       "--adapter-path", "adapters/candidate"]), 1)
        self.assertTrue(any("adapter file missing" in e or "checksum" in e
                            for e in self.load_decision()["errors"]))
        self.assertFalse(self.promotion_manifest.exists())

    def test_rejected_gate_preserves_previous_promotion_manifest(self):
        previous = {"adapter_id": "runtime-default", "path": "adapters/runtime-default",
                    "checksums": {"adapter.bin": "c" * 64}, "approval_status": "verified"}
        self.promotion_manifest.write_text(json.dumps(previous), encoding="utf-8")
        adapter_dir, blob, manifest, digest = self.write_adapter()
        self.write_report(passing_report(adapter_revision="adapter@1"))
        blob.write_bytes(b"tampered")
        self.assertEqual(self.run_cli(["--adapter-manifest", str(manifest),
                                       "--adapter-path", "adapters/candidate"]), 1)
        kept = json.loads(self.promotion_manifest.read_text(encoding="utf-8"))
        self.assertEqual(kept, previous)

    def test_json_and_markdown_report_emission(self):
        self.write_report(passing_report())
        self.assertEqual(self.run_cli(), 0)
        decision = self.load_decision()
        markdown = self.out_md.read_text(encoding="utf-8")
        self.assertEqual(decision["promotion_mode"], "manual")
        self.assertIn('promotion_mode: "manual"', markdown)
        self.assertIn("PASS", markdown)

    def test_cli_rejects_bypass_flags(self):
        self.write_report(passing_report())
        previous = {"adapter_id": "runtime-default", "path": "adapters/runtime-default",
                    "checksums": {"adapter.bin": "c" * 64}, "approval_status": "verified"}
        self.promotion_manifest.write_text(json.dumps(previous), encoding="utf-8")
        parser = release_gate.build_parser()
        option_strings = {opt for action in parser._actions for opt in action.option_strings}
        flags = list(release_gate.BYPASS_FLAGS) + ["--skip-unknown", "--allow-unverified", "--ignore-safety"]
        for flag in flags:
            self.assertNotIn(flag, option_strings)
            stdout = io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(io.StringIO()):
                code = release_gate.main(["--report", str(self.report_path), "--out-json", str(self.out_json),
                                          "--out-md", str(self.out_md),
                                          "--promotion-manifest", str(self.promotion_manifest), flag])
            self.assertNotEqual(code, 0)
            self.assertIn("bypass flag rejected", stdout.getvalue())
            kept = json.loads(self.promotion_manifest.read_text(encoding="utf-8"))
            self.assertEqual(kept, previous)

    def test_default_promotion_manifest_stays_under_reports_eval(self):
        self.assertEqual(
            release_gate.PROMOTION_MANIFEST_PATH,
            Path(__file__).resolve().parents[1] / "reports" / "eval" / "promotion-manifest.json")

if __name__ == "__main__":
    unittest.main()
