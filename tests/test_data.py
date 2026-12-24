import tempfile
from unittest.mock import patch
import sys
import hashlib
import json
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import prepare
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

    def test_manifest_matches_clean_data(self):
        manifest=json.loads((DATA/"manifest.json").read_text())
        for split, details in manifest.items():
            file=DATA/f"{split}.jsonl"
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(),details["sha256"])
            self.assertEqual(len(read_records(file)),details["records"])

    def test_all_functional_records_have_valid_checks(self):
        for name in ("test.jsonl","golden.jsonl"):
            for row in read_records(DATA/name):
                self.assertTrue(row["any"])
                self.assertIsInstance(row["forbid"],list)

    def test_rejected_split_leaves_existing_outputs_untouched(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {"user": "same prompt", "assistant": "answer", "category": "test", "source": "test"}
            (root / "train.raw.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
            (root / "validation.raw.jsonl").write_text(json.dumps({**row, "user": "other prompt"}) + "\n", encoding="utf-8")
            (root / "test.jsonl").write_text(json.dumps({**row, "any": ["answer"], "forbid": []}) + "\n", encoding="utf-8")
            outputs = ("train.jsonl", "validation.jsonl", "manifest.json")
            for name in outputs:
                (root / name).write_text("sentinel", encoding="utf-8")
            with patch.object(prepare, "DATA", root):
                with self.assertRaisesRegex(ValueError, "Duplicate or leaked prompt"):
                    prepare.prepare()
            for name in outputs:
                self.assertEqual((root / name).read_text(encoding="utf-8"), "sentinel")
