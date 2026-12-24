"""Full vs compressed context must flag a language or category drop beyond threshold."""
import copy, sys, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval")]
import token_budget

PASS_PAIRS = token_budget.load_pairs(ROOT / "eval" / "fixtures" / "token-budget-pass.jsonl")

class TokenBudgetTests(unittest.TestCase):
    def test_passing_compression_keeps_group_quality(self):
        report = token_budget.compare_pairs(PASS_PAIRS)
        self.assertTrue(report["accepted"])
        self.assertEqual(report["hurts"], [])
        self.assertGreater(report["token_savings"]["prompt_token_savings"], 0)
        self.assertIn("en", report["per_language"])
        self.assertIn("hi", report["per_language"])
        self.assertIn("conversation", report["per_category"])
        self.assertAlmostEqual(report["per_language"]["hi"]["delta"], 0.0)

    def test_language_drop_fails_even_if_average_holds(self):
        pairs = copy.deepcopy(PASS_PAIRS)
        pairs[1]["compressed_answer"] = "hello hello hello hello"
        report = token_budget.compare_pairs(pairs)
        self.assertFalse(report["accepted"])
        self.assertIn("language:hi", report["hurts"])
        self.assertGreaterEqual(report["overall_compressed"], 0.0)

    def test_category_drop_fails_even_if_average_holds(self):
        pairs = copy.deepcopy(PASS_PAIRS)
        pairs[2]["compressed_answer"] = ""
        report = token_budget.compare_pairs(pairs)
        self.assertFalse(report["accepted"])
        self.assertTrue(any(item.startswith("category:safety") or item.startswith("language:") for item in report["hurts"]))

if __name__ == "__main__":
    unittest.main()
