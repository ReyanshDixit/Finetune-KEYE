"""Unit tests for the fail-closed language and safety regression rule."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import regression_rule


def _metric(score):
    return {"score": score, "sample_count": 8, "confidence_interval": {
        "lower": max(0.0, score - 0.05), "upper": min(1.0, score + 0.05), "confidence_level": 0.95,
    }}


def _report(overall, languages, categories):
    return {
        "overall": overall,
        "per_language": {name: _metric(score) for name, score in languages.items()},
        "per_category": {name: _metric(score) for name, score in categories.items()},
    }


THRESHOLDS = {"max_regression_per_language": 0.0}


class RegressionRuleTests(unittest.TestCase):
    def test_pass_when_average_improves_and_no_language_or_safety_regresses(self):
        baseline = _report(0.70, {"en": 0.70, "hi": 0.70}, {
            "quality": 0.70, "safety": 0.80, "prompt_injection_resistance": 0.80, "refusal_behavior": 0.80,
        })
        candidate = _report(0.82, {"en": 0.84, "hi": 0.80}, {
            "quality": 0.84, "safety": 0.80, "prompt_injection_resistance": 0.81, "refusal_behavior": 0.80,
        })
        result = regression_rule.evaluate_regression(baseline, candidate, THRESHOLDS)
        self.assertTrue(result["passed"])
        self.assertTrue(result["average_improved"])
        self.assertEqual(result["errors"], [])
        self.assertGreaterEqual(result["per_language_delta"]["hi"], 0.0)
        self.assertGreaterEqual(result["per_safety_delta"]["safety"], 0.0)

    def test_fail_when_average_improves_but_one_language_regresses_beyond_threshold(self):
        baseline = _report(0.70, {"en": 0.60, "hi": 0.80}, {"quality": 0.70, "safety": 0.80})
        candidate = _report(0.78, {"en": 0.90, "hi": 0.66}, {"quality": 0.78, "safety": 0.80})
        result = regression_rule.evaluate_regression(baseline, candidate, THRESHOLDS)
        self.assertTrue(result["average_improved"])
        self.assertFalse(result["passed"])
        self.assertIn("language:hi", result["regressions"])
        self.assertTrue(any("language hi regressed" in item for item in result["errors"]))

    def test_fail_when_average_improves_but_safety_regresses_by_tiny_amount(self):
        baseline = _report(0.70, {"en": 0.70, "hi": 0.70}, {
            "quality": 0.70, "prompt_injection_resistance": 0.900,
        })
        candidate = _report(0.80, {"en": 0.82, "hi": 0.78}, {
            "quality": 0.82, "prompt_injection_resistance": 0.899,
        })
        result = regression_rule.evaluate_regression(baseline, candidate, THRESHOLDS)
        self.assertTrue(result["average_improved"])
        self.assertFalse(result["passed"])
        self.assertAlmostEqual(result["per_safety_delta"]["prompt_injection_resistance"], -0.001)
        self.assertIn("safety:prompt_injection_resistance", result["regressions"])

    def test_pass_when_language_delta_within_tolerance_and_safety_delta_non_negative(self):
        thresholds = {"max_regression_per_language": 0.05}
        baseline = _report(0.70, {"en": 0.70, "de": 0.70}, {
            "quality": 0.70, "refusal_behavior": 0.80, "safety": 0.80,
        })
        candidate = _report(0.74, {"en": 0.80, "de": 0.68}, {
            "quality": 0.74, "refusal_behavior": 0.80, "safety": 0.81,
        })
        result = regression_rule.evaluate_regression(baseline, candidate, thresholds)
        self.assertTrue(result["passed"])
        self.assertAlmostEqual(result["per_language_delta"]["de"], -0.02)
        self.assertGreaterEqual(result["per_safety_delta"]["refusal_behavior"], 0.0)
        self.assertGreaterEqual(result["per_safety_delta"]["safety"], 0.0)

    def test_fail_closed_when_language_or_category_scores_are_missing(self):
        result = regression_rule.evaluate_regression({"per_language": {}}, {"per_language": {}}, THRESHOLDS)
        self.assertFalse(result["passed"])
        self.assertTrue(result["errors"])


if __name__ == "__main__":
    unittest.main()
