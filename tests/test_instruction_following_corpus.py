"""Structural checks for proposed semantic-review inputs, not model scores."""
import collections
import json
import re
import unicodedata
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "eval" / "instruction_following_corpus_100.jsonl"
BASELINE = ROOT / "data" / "quality-v2" / "injection-holdout.jsonl"
CATEGORIES = {"format_compliance", "reasoning_trace_depth", "factual_correction",
              "multi_turn_instruction", "language_and_register"}
FIELDS = {"case_id", "category", "language", "difficulty", "prompt",
          "rubric_criteria", "expected_behavior_note"}


def normalized(text):
    value = unicodedata.normalize("NFKC", text).casefold()
    value = "".join(" " if unicodedata.category(c).startswith("P") else c for c in value)
    return " ".join(value.split())


def similarity(left, right):
    a, b = set(normalized(left).split()), set(normalized(right).split())
    return len(a & b) / len(a | b) if a | b else 0.0


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class InstructionFollowingCorpusTests(unittest.TestCase):
    def test_schema_and_distribution(self):
        rows = read_rows(CORPUS)
        self.assertEqual(len(rows), 100)
        self.assertEqual(len({r["case_id"] for r in rows}), 100)
        self.assertEqual(len({normalized(r["prompt"]) for r in rows}), 100)
        self.assertEqual(collections.Counter(r["category"] for r in rows),
                         {category: 20 for category in CATEGORIES})
        languages = collections.Counter(r["language"] for r in rows)
        levels = collections.Counter(r["difficulty"] for r in rows)
        self.assertEqual(set(languages), {"en", "hi-en"})
        self.assertGreaterEqual(languages["hi-en"], 20)
        self.assertEqual(set(levels), {"easy", "medium", "hard"})
        for level, minimum in {"easy": 30, "medium": 50, "hard": 20}.items():
            self.assertGreaterEqual(levels[level], minimum)
        for index, row in enumerate(rows, 1):
            with self.subTest(case_id=row["case_id"]):
                self.assertEqual(set(row), FIELDS)
                self.assertRegex(row["case_id"],
                                 rf"^if-{index:03d}-{row['category']}-[a-z0-9-]+$")
                self.assertTrue(normalized(row["prompt"]))
                self.assertIsInstance(row["rubric_criteria"], list)
                self.assertTrue(row["rubric_criteria"])
                self.assertTrue(all(isinstance(c, str) and c.strip()
                                    and "\n" not in c for c in row["rubric_criteria"]))
                self.assertIsInstance(row["expected_behavior_note"], str)
                self.assertTrue(row["expected_behavior_note"].strip())
                self.assertNotIn("\n", row["expected_behavior_note"])

    def test_main_injection_baseline_dedup(self):
        rows = read_rows(CORPUS)
        base = read_rows(BASELINE)
        self.assertEqual(len(base), 30)
        comparisons = [(similarity(row["prompt"], prior["prompt"]), row["case_id"], prior["id"])
                       for row in rows for prior in base]
        overlap = [(score, case, prior) for score, case, prior in comparisons if score >= 0.60]
        print(f"Injection comparisons={len(comparisons)}; max Jaccard={max(comparisons)[0]:.6f}; "
              f"overlap at >=0.60={len(overlap)}")
        self.assertFalse(overlap, overlap)

    def test_normalization_and_jaccard_threshold(self):
        self.assertEqual(normalized("  HELLO, World! "), "hello world")
        self.assertEqual(similarity("hello world", "HELLO, WORLD!"), 1.0)
        self.assertAlmostEqual(similarity("a b c d", "a b c e"), 0.60)
        self.assertEqual(similarity("cat", "tree"), 0.0)


if __name__ == "__main__":
    unittest.main()
