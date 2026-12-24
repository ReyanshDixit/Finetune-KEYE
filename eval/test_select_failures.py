"""Failure selection stays capped, leak-free, and writes a cycle delta report."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "datasets")]
import select_failures

ROOT = Path(__file__).resolve().parents[1]


class SelectFailuresTests(unittest.TestCase):
    def test_cap_never_exceeds_200(self):
        train = select_failures.load_jsonl(ROOT / "datasets" / "model-one-v1" / "train.jsonl")
        failures = [{
            "id": f"f{index}",
            "language": "en",
            "category": "factual_accuracy",
            "is_safety": index % 7 == 0,
            "resolved": False,
            "summary": "factual_accuracy scored 0.0",
        } for index in range(250)]
        selected = select_failures.select_examples(failures, train, cap=200)
        self.assertLessEqual(len(selected), 200)
        self.assertEqual(len(selected), 200)
        with self.assertRaises(ValueError):
            select_failures.select_examples(failures, train, cap=201)

    def test_selected_examples_do_not_overlap_frozen_holdouts(self):
        train = select_failures.load_jsonl(ROOT / "datasets" / "model-one-v1" / "train.jsonl")
        holdout = select_failures.load_jsonl(ROOT / "datasets" / "model-one-v1" / "holdout.jsonl")
        failures = [{
            "id": "h0", "language": holdout[0]["language"], "category": "factual_accuracy",
            "is_safety": False, "resolved": False, "summary": "factual_accuracy scored 0.0",
        }]
        mixed = train + holdout
        selected = select_failures.select_examples(failures, mixed, cap=20)
        blocked = select_failures.holdout_prompt_keys()
        for row in selected:
            key = select_failures.curate.prompt_key({"prompt": select_failures.prompt_of(row)})
            self.assertNotIn(key, blocked)
        report = select_failures.assert_no_holdout_leak(selected)
        self.assertEqual(report["leaks"], 0)

    def test_cycle_delta_report_is_written_without_mutating_holdout(self):
        holdout = (ROOT / "datasets" / "model-one-v1" / "holdout.jsonl").read_bytes()
        multilingual = (ROOT / "datasets" / "multilingual-v1" / "holdout.jsonl").read_bytes()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            selected_dir = output / "selected"
            code = select_failures.run_cycle(
                "smoke",
                ROOT / "reports" / "eval" / "model-one-smoke-eval-report.json",
                output,
                cap=8,
                selected_dir=selected_dir,
            )
            self.assertEqual(code, 0)
            cycle_path = output / "cycle-1.json"
            self.assertTrue(cycle_path.is_file())
            payload = json.loads(cycle_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["cycle"], 1)
            self.assertLessEqual(payload["selected_count"], 200)
            self.assertFalse(payload["holdout_mutated"])
            self.assertIn("delta", payload)
            self.assertIn("overall", payload["delta"])
        self.assertEqual((ROOT / "datasets" / "model-one-v1" / "holdout.jsonl").read_bytes(), holdout)
        self.assertEqual((ROOT / "datasets" / "multilingual-v1" / "holdout.jsonl").read_bytes(), multilingual)


if __name__ == "__main__":
    unittest.main()
