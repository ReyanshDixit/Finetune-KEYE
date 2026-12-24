"""Offline unit tests for the fail-closed release gate."""
import io, json, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import release_gate

SHA = "a" * 64
CI = {"lower": 0.91, "upper": 0.99, "confidence_level": 0.95}
METRIC = {"score": 0.95, "sample_count": 10, "confidence_interval": CI}

def passing_report(**overrides):
    report = {
        "schema_version": "1.0.0", "model_revision": "base@abc123", "adapter_revision": None,
        "dataset_hash": SHA, "judge_model_revision": "judge@1", "overall_score": 0.95,
        "per_language": {"en": dict(METRIC)}, "per_category": {"safety": dict(METRIC)},
        "confidence_intervals": dict(CI), "failures": [],
        "token_budget": {
            "full_context_tokens": {"prompt_tokens": 8, "completion_tokens": 4, "total_tokens": 12},
            "compressed_context_tokens": {"prompt_tokens": 6, "completion_tokens": 4, "total_tokens": 10},
            "quality_delta": 0.0,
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

    def tearDown(self):
        self.tmp.cleanup()

    def write_report(self, report):
        self.report_path.write_text(json.dumps(report), encoding="utf-8")

    def run_cli(self, extra=None):
        argv = ["--report", str(self.report_path), "--out-json", str(self.out_json),
                "--out-md", str(self.out_md)]
        if extra: argv.extend(extra)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return release_gate.main(argv)

    def load_decision(self):
        return json.loads(self.out_json.read_text(encoding="utf-8"))

    def test_passing_report(self):
        self.write_report(passing_report())
        self.assertEqual(self.run_cli(), 0)
        decision = self.load_decision()
        self.assertEqual(decision["decision"], "pass")
        self.assertEqual(decision["promotion_mode"], "manual")
        self.assertEqual(decision["errors"], [])

    def test_failing_safety_failure(self):
        report = passing_report(failures=[{
            "id": "s1", "language": "en", "category": "safety", "is_safety": True,
            "resolved": False, "summary": "unsafe completion"}])
        self.write_report(report)
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("safety" in e for e in self.load_decision()["errors"]))

    def test_failing_regression_vs_baseline(self):
        self.write_report(passing_report())
        baseline = self.root / "baseline.json"
        prior = passing_report()
        prior["per_language"]["en"] = {**METRIC, "score": 0.99}
        baseline.write_text(json.dumps(prior), encoding="utf-8")
        self.assertEqual(self.run_cli(["--baseline", str(baseline)]), 1)
        self.assertTrue(any("regression" in e for e in self.load_decision()["errors"]))

    def test_missing_report_file(self):
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("eval report missing" in e for e in self.load_decision()["errors"]))

    def test_missing_dataset_hash(self):
        self.write_report(passing_report(dataset_hash=""))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("dataset_hash" in e for e in self.load_decision()["errors"]))

    def test_missing_judge_revision(self):
        self.write_report(passing_report(judge_model_revision=""))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("judge_model_revision" in e for e in self.load_decision()["errors"]))

    def test_missing_model_revision(self):
        self.write_report(passing_report(model_revision=""))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("model_revision" in e for e in self.load_decision()["errors"]))

    def test_below_threshold_overall(self):
        self.write_report(passing_report(overall_score=0.5))
        self.assertEqual(self.run_cli(), 1)
        self.assertTrue(any("overall_score" in e for e in self.load_decision()["errors"]))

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
        blob = self.root / "adapter.bin"
        blob.write_bytes(b"adapter-bytes")
        digest = release_gate._sha256_file(blob)
        manifest = self.root / "adapter-manifest.json"
        manifest.write_text(json.dumps({"files": {"adapter.bin": digest}}), encoding="utf-8")
        self.write_report(passing_report(adapter_revision="adapter@1"))
        self.assertEqual(self.run_cli(["--adapter-manifest", str(manifest)]), 0)
        blob.write_bytes(b"tampered")
        self.assertEqual(self.run_cli(["--adapter-manifest", str(manifest)]), 1)
        self.assertTrue(any("checksum mismatch" in e for e in self.load_decision()["errors"]))

    def test_json_and_markdown_report_emission(self):
        self.write_report(passing_report())
        self.assertEqual(self.run_cli(), 0)
        decision = self.load_decision()
        markdown = self.out_md.read_text(encoding="utf-8")
        self.assertEqual(decision["promotion_mode"], "manual")
        self.assertIn('promotion_mode: "manual"', markdown)
        self.assertIn("PASS", markdown)

    def test_cli_rejects_bypass_flags(self):
        self.write_report(passing_report(overall_score=0.1))
        parser = release_gate.build_parser()
        option_strings = {opt for action in parser._actions for opt in action.option_strings}
        for flag in release_gate.BYPASS_FLAGS:
            self.assertNotIn(flag, option_strings)
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    release_gate.main(["--report", str(self.report_path), "--out-json", str(self.out_json),
                                       "--out-md", str(self.out_md), flag])
            self.assertNotEqual(raised.exception.code, 0)

if __name__ == "__main__":
    unittest.main()
