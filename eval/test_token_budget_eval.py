"""Token-budget quality checks for full versus compressed answers."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import token_budget_eval

ROOT = Path(__file__).resolve().parents[1]
PASS = ROOT / "eval" / "fixtures" / "token-budget-pass.jsonl"
FAIL = ROOT / "eval" / "fixtures" / "token-budget-fail.jsonl"


class TokenBudgetEvalTests(unittest.TestCase):
    def test_pass_fixture_keeps_language_and_category_quality(self):
        result = token_budget_eval.evaluate_pairs(PASS)
        self.assertTrue(result["passed"])
        self.assertEqual(result["errors"], [])
        self.assertIn("en", result["per_language"])
        self.assertIn("hi", result["per_language"])
        self.assertIn("multilingual", result["per_category"])
        for block in list(result["per_language"].values()) + list(result["per_category"].values()):
            self.assertGreaterEqual(block["delta"], 0.0)

    def test_fail_fixture_rejects_language_or_category_drop(self):
        result = token_budget_eval.evaluate_pairs(FAIL)
        self.assertFalse(result["passed"])
        self.assertTrue(result["errors"])
        self.assertLess(result["per_language"]["hi"]["delta"], 0.0)
        self.assertLess(result["per_category"]["multilingual"]["delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
