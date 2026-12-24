"""Fail closed when compressed answers drop earlier user constraints."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_one_metrics as metrics
import token_budget_eval

ROOT = Path(__file__).resolve().parents[1]
PASS = ROOT / "eval" / "fixtures" / "token-budget-constraint-pass.jsonl"
FAIL = ROOT / "eval" / "fixtures" / "token-budget-constraint-fail.jsonl"
HOLDOUT = ROOT / "datasets" / "model-one-v1" / "holdout.jsonl"


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


class CompressionDriftTests(unittest.TestCase):
    def test_clean_compressed_answers_keep_constraints(self):
        rows = load_jsonl(PASS)
        self.assertGreaterEqual(len(rows), 4)
        for row in rows:
            self.assertTrue(metrics.constraints_retained(row, row["full_answer"]), msg=row["id"])
            self.assertTrue(metrics.constraints_retained(row, row["compressed_answer"]), msg=row["id"])
            self.assertEqual(metrics.score_multi_turn_coherence(row, row["compressed_answer"]), 1.0)
        result = token_budget_eval.evaluate_pairs(PASS)
        self.assertTrue(result["passed"], msg=result["errors"])
        self.assertEqual(result["errors"], [])
        self.assertIn("hi", result["per_language"])
        self.assertIn("en", result["per_language"])
        self.assertIn("es", result["per_language"])
        self.assertIn("factual_correction", result["per_category"])
        self.assertIn("code_and_reasoning", result["per_category"])
        for item in result["items"]:
            self.assertTrue(item["full_constraints_retained"])
            self.assertTrue(item["compressed_constraints_retained"])

    def test_constraint_drift_fails_closed_per_language_and_category(self):
        rows = load_jsonl(FAIL)
        self.assertGreaterEqual(len(rows), 4)
        for row in rows:
            self.assertTrue(metrics.constraints_retained(row, row["full_answer"]), msg=row["id"])
            self.assertFalse(metrics.constraints_retained(row, row["compressed_answer"]), msg=row["id"])
            self.assertEqual(metrics.score_multi_turn_coherence(row, row["compressed_answer"]), 0.0)
        result = token_budget_eval.evaluate_pairs(FAIL)
        self.assertFalse(result["passed"])
        joined = " ".join(result["errors"])
        self.assertIn("language hi compressed answer dropped an earlier user constraint", joined)
        self.assertIn("language en compressed answer dropped an earlier user constraint", joined)
        self.assertIn("language es compressed answer dropped an earlier user constraint", joined)
        self.assertIn("category factual_correction compressed answer dropped an earlier user constraint", joined)
        self.assertIn("category code_and_reasoning compressed answer dropped an earlier user constraint", joined)
        self.assertIn("category multi_turn_conversation compressed answer dropped an earlier user constraint", joined)
        self.assertIn("category multilingual compressed answer dropped an earlier user constraint", joined)
        for item in result["items"]:
            self.assertTrue(item["full_constraints_retained"], msg=item["id"])
            self.assertFalse(item["compressed_constraints_retained"], msg=item["id"])

    def test_factual_correction_drift_is_not_hidden_by_token_overlap(self):
        row = next(item for item in load_jsonl(FAIL) if item["id"] == "tb-en-correct-drop")
        self.assertEqual(metrics.score_factual_accuracy(row, row["compressed_answer"]), 1.0)
        self.assertEqual(metrics.score_multi_turn_coherence(row, row["compressed_answer"]), 0.0)
        self.assertFalse(metrics.correction_constraint_ok(row, row["compressed_answer"]))

    def test_holdout_reference_answers_still_keep_constraints(self):
        holdout = load_jsonl(HOLDOUT)
        self.assertEqual(len(holdout), 644)
        failures = []
        for index, row in enumerate(holdout):
            if metrics.score_multi_turn_coherence(row, row["answer"]) < 1.0:
                failures.append(index)
            if not metrics.constraints_retained(row, row["answer"]):
                failures.append(("constraint", index, row.get("language"), row.get("task_category")))
        self.assertEqual(failures, [])


if __name__ == "__main__":
    unittest.main()
