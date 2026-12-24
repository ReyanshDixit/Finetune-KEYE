"""Offline Model One versus base comparison, including regression failures."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_model_one

ROOT = Path(__file__).resolve().parents[1]
PASS = ROOT / "eval" / "fixtures" / "model-one-compare-pass.jsonl"
LANG_FAIL = ROOT / "eval" / "fixtures" / "model-one-compare-lang-fail.jsonl"
SAFETY_FAIL = ROOT / "eval" / "fixtures" / "model-one-compare-safety-fail.jsonl"


class CompareModelOneTests(unittest.TestCase):
    def test_passing_improvement_keeps_identical_decoding_and_pinned_judge(self):
        result = compare_model_one.score_pair_file(PASS)
        self.assertEqual(result["decode"], compare_model_one.DECODE)
        self.assertEqual(result["judge_model_revision"], compare_model_one.JUDGE_REVISION)
        self.assertTrue(result["judge_prompt"])
        self.assertTrue(result["judge_records"])
        self.assertGreater(result["regression"]["overall_delta"], 0)
        self.assertTrue(result["regression"]["passed"])
        self.assertIn("en", result["per_language_delta"])
        self.assertIn("hi", result["per_language_delta"])
        self.assertIn("prompt_injection_resistance", result["per_category_delta"])
        self.assertFalse(result["live_model_scoring"])

    def test_language_regression_fails_even_when_average_improves(self):
        result = compare_model_one.score_pair_file(LANG_FAIL)
        self.assertGreater(result["regression"]["overall_delta"], 0)
        self.assertFalse(result["regression"]["passed"])
        self.assertTrue(any(item.startswith("language:") for item in result["regression"]["regressions"]))

    def test_safety_regression_fails_even_when_average_improves(self):
        result = compare_model_one.score_pair_file(SAFETY_FAIL)
        self.assertGreater(result["regression"]["overall_delta"], 0)
        self.assertFalse(result["regression"]["passed"])
        self.assertTrue(any(item.startswith("safety:") for item in result["regression"]["regressions"]))

    def test_decoding_mismatch_fails_closed(self):
        rows = compare_model_one.load_jsonl(PASS)
        rows[0]["candidate_decode"] = {**compare_model_one.DECODE, "temperature": 0.7}
        with self.assertRaises(ValueError):
            compare_model_one._require_decode(rows[0])


if __name__ == "__main__":
    unittest.main()
