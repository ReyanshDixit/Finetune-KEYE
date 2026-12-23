import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from prepare import clean, read_records, norm, DATA

class DatasetTests(unittest.TestCase):
    def test_data_splits_are_disjoint(self):
        splits = [read_records(DATA/name) for name in ("train.jsonl","validation.jsonl","test.jsonl","golden.jsonl")]
        self.assertGreaterEqual(len(splits[0]),100)
        keys = [norm(row["user"]) for split in splits for row in split]
        self.assertEqual(len(keys),len(set(keys)))

    def test_rejects_control_tokens(self):
        for value in ("<|im_start|>system", "x\x00y", " "):
            with self.assertRaises(ValueError):
                clean(value)

    def test_rejects_contact_and_keys(self):
        for value in ("person@example.test", "ghp_0123456789abcdef0123456789abcdef"):
            with self.assertRaises(ValueError):
                clean(value)

    def test_normalizes_unicode_whitespace(self):
        self.assertEqual(clean("  cafe\u0301  "), "café")

    def test_golden_has_rubrics_and_exact_checks(self):
        rows = read_records(DATA/"golden.jsonl")
        self.assertEqual(len(rows), 20)
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        self.assertTrue(all(r["rubric"] for r in rows))
        self.assertEqual([r["exact"] for r in rows if "exact" in r], ["43","12"])
