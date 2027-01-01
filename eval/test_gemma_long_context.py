import unittest

from eval.gemma_long_context import evaluate, score_answer
from training import gemma4_long_context_data as data


class LongContextEvalTests(unittest.TestCase):
    def setUp(self):
        self.rows = [data.example(case, 24) for case in data.recipes() if case["split"] == "holdout"]

    def test_exact_scoring_and_category_report(self):
        result = evaluate(self.rows, lambda row: row["messages"][-1]["content"], evidence_mode="fixture")
        self.assertEqual((result["passed"], result["total"]), (12, 12))
        self.assertEqual(result["groups"]["needle"]["total"], 6)
        self.assertEqual(result["groups"]["multi_document:middle"]["total"], 2)
        self.assertFalse(result["live_model_verified"])
        self.assertFalse(result["promotion"])
        row = self.rows[0]
        self.assertFalse(score_answer(row, "I guessed " + row["messages"][-1]["content"]))
        self.assertTrue(score_answer(row, " " + row["messages"][-1]["content"] + "\n"))

    def test_holdout_only_and_failure(self):
        result = evaluate(self.rows, lambda _: "wrong", evidence_mode="fixture")
        self.assertEqual(result["accuracy"], 0)
        with self.assertRaisesRegex(ValueError, "holdout"):
            evaluate([data.example(data.recipes()[0], 10)], lambda _: "x", evidence_mode="fixture")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate(self.rows + self.rows[:1], lambda _: "x", evidence_mode="fixture")
