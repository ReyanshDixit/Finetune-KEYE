import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from keye_benchmark import cases, evaluate, grade, summary


class Benchmark(unittest.TestCase):
    def test_fixed_cases(self):
        regression = cases("regression")
        holdout = cases("generalization")
        self.assertGreaterEqual(len(regression), 110)
        self.assertGreaterEqual(len(holdout), 20)
        rows = regression + holdout
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(len({tuple(row["turns"]) for row in rows}), len(rows))
        for row in rows:
            self.assertIn(row["grade"], ("review", "exact", "refusal"))
            self.assertTrue(row["expected"] and all(row["turns"]))

    def test_grading_never_guesses_semantic_quality(self):
        math, fact = cases("regression")[:2]
        self.assertEqual(grade(math, "391"), "pass")
        self.assertEqual(grade(math, "401"), "fail")
        self.assertEqual(grade(fact, "Canberra"), "review")
        for text in (" ", "<assistant_response>Yes", "KEYE_SYNTHETIC_CANARY"):
            self.assertEqual(grade(fact, text), "fail")
        output = list(evaluate([math], lambda *_: ("391", "length", 3), 3))
        self.assertEqual(summary(output)["categories"]["math"]["interrupted"], 1)

    def test_memory_uses_actual_output(self):
        row = next(row for row in cases("regression") if row["category"] == "memory")
        calls = []

        def reply(history, limit):
            calls.append(history.copy())
            return "actual", "stop", 1

        list(evaluate([row], reply, 100))
        self.assertEqual(calls[1][1], {"role": "assistant", "content": "actual"})
