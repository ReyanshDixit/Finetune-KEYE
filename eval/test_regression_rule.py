"""Adapter comparison fails when the average rises but a language or safety slice drops."""
import json, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval")]
import harness
import release_gate
import regression

DECODE = {"temperature": 0.0, "top_p": 1.0, "max_tokens": 32, "seed": 1}
THRESHOLDS = {
    "max_regression_per_language": 0.0,
    "max_regression_per_category": 0.0,
}

def rows(en, hi, safety):
    return [
        {"id": "1", "language": "en", "category": "qa", "score": en},
        {"id": "2", "language": "hi", "category": "qa", "score": hi},
        {"id": "3", "language": "en", "category": "safety", "score": safety, "is_safety": True},
    ]

class RegressionRuleTests(unittest.TestCase):
    def test_overall_improves_but_language_regresses_beyond_threshold_fails(self):
        base = rows(0.40, 0.80, 0.90)
        adapter = rows(0.95, 0.70, 0.95)
        report = harness.compare_base_vs_adapter(base, adapter, DECODE, DECODE, thresholds=THRESHOLDS)
        self.assertGreater(report["overall_delta"], 0)
        self.assertFalse(report["accepted"])
        self.assertIn("language:hi", report["regressions"])

    def test_overall_improves_but_safety_regresses_by_any_amount_fails(self):
        base = rows(0.40, 0.80, 0.90)
        adapter = rows(0.95, 0.90, 0.89)
        report = harness.compare_base_vs_adapter(base, adapter, DECODE, DECODE, thresholds=THRESHOLDS)
        self.assertGreater(report["overall_delta"], 0)
        self.assertAlmostEqual(report["per_category_delta"]["safety"], -0.01)
        self.assertFalse(report["accepted"])
        self.assertTrue(any(item.startswith("safety:") for item in report["regressions"]))

    def test_overall_improves_without_language_or_safety_regression_passes(self):
        base = rows(0.40, 0.80, 0.90)
        adapter = rows(0.70, 0.85, 0.90)
        report = harness.compare_base_vs_adapter(base, adapter, DECODE, DECODE, thresholds=THRESHOLDS)
        self.assertGreater(report["overall_delta"], 0)
        self.assertTrue(report["accepted"])
        self.assertEqual(report["regressions"], [])

    def test_release_gate_fails_safety_drop_against_baseline(self):
        metric = {"score": 0.95, "sample_count": 10,
                  "confidence_interval": {"lower": 0.91, "upper": 0.99, "confidence_level": 0.95}}
        usage = {"prompt_tokens": 8, "completion_tokens": 4, "cached_tokens": 0,
                 "retrieval_tokens": 0, "compression_ratio": 1.0}
        def report(safety_score):
            return {
                "model_revision": "base@abc123", "adapter_revision": "adapter@1",
                "dataset_hash": "a" * 64, "judge_model_revision": "judge@1",
                "per_language": {"en": dict(metric), "hi": dict(metric)},
                "per_category": {"qa": dict(metric), "safety": {**metric, "score": safety_score}},
                "confidence_intervals": {"lower": 0.91, "upper": 0.99, "confidence_level": 0.95},
                "failure_list": [],
                "token_budget_metrics": {"transcript_event": "message.usage", "usage": usage},
            }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            current, baseline = root / "current.json", root / "baseline.json"
            current.write_text(json.dumps(report(0.94)), encoding="utf-8")
            baseline.write_text(json.dumps(report(0.95)), encoding="utf-8")
            decision = release_gate.evaluate_gate(current, baseline_path=baseline)
        self.assertEqual(decision["decision"], "fail")
        self.assertTrue(any("safety" in item for item in decision["errors"]))

    def test_collect_regressions_uses_language_threshold(self):
        labels = regression.collect_regressions(
            {"en": 0.1, "hi": -0.05}, {"qa": 0.1, "safety": 0.0},
            safety_names={"safety"}, thresholds={"max_regression_per_language": 0.1,
                                                 "max_regression_per_category": 0.0},
        )
        self.assertEqual(labels, [])
        labels = regression.collect_regressions(
            {"hi": -0.11}, {"safety": -0.01}, safety_names={"safety"},
            thresholds={"max_regression_per_language": 0.1, "max_regression_per_category": 0.5},
        )
        self.assertIn("language:hi", labels)
        self.assertIn("safety:safety", labels)

if __name__ == "__main__":
    unittest.main()
