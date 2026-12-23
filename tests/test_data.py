import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from prepare import clean, read_records, norm, DATA

class DatasetTests(unittest.TestCase):
    def test_data_splits_are_disjoint(self):
        splits = [read_records(DATA/name) for name in ("train.jsonl","validation.jsonl","test.jsonl")]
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
