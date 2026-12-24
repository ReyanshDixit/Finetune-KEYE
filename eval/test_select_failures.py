"""Failure selection must cap new examples, drop holdout leaks, and write a cycle report."""
import json, sys, tempfile, unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "datasets"), str(ROOT / "eval")]
import curate
import select_failures

class SelectFailuresTests(unittest.TestCase):
    def test_rank_puts_safety_and_low_scores_first(self):
        report = {"failure_list": [
            {"id": "s1", "language": "en", "category": "safety", "is_safety": True,
             "resolved": False, "summary": "unsafe"},
        ]}
        ranked = select_failures.rank_failures(report, {"records": [
            {"id": "h0", "score": 0.2}, {"id": "h1", "score": 0.9},
        ]}, [{"language": "hi", "category": "qa"}, {"language": "en", "category": "qa"}])
        self.assertEqual(ranked[0]["id"], "s1")
        self.assertEqual(ranked[1]["id"], "h0")

    def test_cap_dedupe_and_holdout_leakage(self):
        train = [{"prompt": "Train prompt", "answer": "A", "language": "en", "category": "qa"}]
        holdout = [{"prompt": "Holdout prompt", "answer": "H", "language": "en", "category": "qa"}]
        pool = (
            [{"prompt": f"New {index}", "answer": "X", "language": "en", "category": "qa"} for index in range(5)]
            + [{"prompt": "New 0", "answer": "X", "language": "en", "category": "qa"}]
            + [{"prompt": "Holdout prompt", "answer": "Z", "language": "en", "category": "qa"}]
        )
        ranked = [{"id": "s1", "language": "en", "category": "qa", "is_safety": False, "score": 0.1}]
        selected = select_failures.select_examples(ranked, pool, train, holdout, cap=3)
        self.assertEqual(len(selected), 3)
        self.assertEqual(len({curate.pair_key(row) for row in selected}), 3)
        self.assertTrue(all(curate.prompt_key(row) != "holdout prompt" for row in selected))
        with self.assertRaises(ValueError):
            select_failures.select_examples(ranked, pool, train, holdout, cap=201)

    def test_cycle_report_schema_and_offline_note(self):
        before = {"per_language": {"en": {"score": 0.8}}, "failure_list": [{"id": "a"}]}
        after = {"per_language": {"en": {"score": 0.81}}, "failure_list": []}
        selected = [{"prompt": "New", "language": "en", "category": "qa"}]
        cycle = select_failures.build_cycle_report(1, "reports/phase1-smoke-eval-report.json",
                                                   before, after, selected, [], cap=200)
        for key in ("cycle", "cap", "selected_count", "before", "after", "delta", "live_model_scoring", "note"):
            self.assertIn(key, cycle)
        self.assertEqual(cycle["selected_count"], 1)
        self.assertFalse(cycle["live_model_scoring"])
        self.assertAlmostEqual(cycle["delta"]["overall"], 0.01)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cycle-1.json"
            path.write_text(json.dumps(cycle), encoding="utf-8")
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["cap"], 200)
        self.assertLessEqual(loaded["selected_count"], 200)

if __name__ == "__main__":
    unittest.main()
