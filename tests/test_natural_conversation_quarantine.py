"""Admission boundaries for the natural conversation quarantine."""
import hashlib
import json
import runpy
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = ROOT / "datasets/keye-natural-conversation-quarantine-v1"
VALIDATOR = runpy.run_path(str(CANDIDATE / "validate.py"))
SCREEN = VALIDATOR["screen"]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def replace_row(folder, transform):
    path = folder / "quarantine.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    transform(rows)
    for row in rows:
        row["content_hash"] = digest(json.dumps(row["messages"], ensure_ascii=False, sort_keys=True,
                                                separators=(",", ":")).encode())
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))+"\n" for row in rows)
    path.write_text(data, encoding="utf-8")
    manifest = folder / "manifest.json"
    record = json.loads(manifest.read_text(encoding="utf-8"))
    record["quarantine"]["sha256"] = digest(path.read_bytes())
    manifest.write_text(json.dumps(record), encoding="utf-8")


class NaturalConversationQuarantineTests(unittest.TestCase):
    def run_copy(self, transform):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch) / CANDIDATE.name
            shutil.copytree(CANDIDATE, folder)
            replace_row(folder, transform)
            with patch.dict(SCREEN.__globals__, {"HERE": folder}):
                return SCREEN(ROOT)

    def test_candidate_is_quarantine_only(self):
        result = SCREEN(ROOT)
        self.assertEqual(result["status"], "QUARANTINE_ONLY")
        self.assertEqual(result["candidate_records"], 64)
        self.assertEqual(result["candidate_pairs"], 77)
        self.assertEqual(result["python_fences_ast_assertion_checks"], 10)
        self.assertEqual(result["candidate_rows_with_overlap"], 0)
        self.assertEqual(result["admitted_train_records"], 0)
        self.assertFalse(result["private_leakage_verified"])
        self.assertFalse(result["human_review_claimed"])

    def test_promoting_candidate_flag_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "provenance/hash/role"):
            self.run_copy(lambda rows: rows[0].update(training_eligible=True))

    def test_duplicate_candidate_prompt_remains_quarantined(self):
        def duplicate(rows):
            rows[1]["messages"][0]["content"] = rows[0]["messages"][0]["content"]
        result = self.run_copy(duplicate)
        self.assertEqual(result["status"], "REJECT_OVERLAP")
        self.assertIn("natural-conversation-002", result["failed_ids"])
        verdict = result["verdicts"][1]
        self.assertEqual(verdict["checks"]["candidate_exact_cross_role"], 1)
        self.assertEqual(verdict["checks"]["candidate_near_prompt"], 1)

    def test_heldout_public_prompt_is_rejected(self):
        row = json.loads((ROOT/"eval/keye-v3/blind.jsonl").read_text(encoding="utf-8").splitlines()[0])
        self.assertIsInstance(row["turns"][0], str)
        def leak(rows):
            rows[0]["messages"][0]["content"] = row["turns"][0]
        result = self.run_copy(leak)
        self.assertIn("natural-conversation-001", result["failed_ids"])
        check = result["verdicts"][0]["checks"]
        self.assertTrue(check["public_exact_cross_role"] or check["public_near_prompt"])

    def test_privacy_pattern_is_rejected(self):
        address = "example"+"@"+"example.invalid"
        def insert(rows):
            rows[0]["messages"][0]["content"] += " "+address
        result = self.run_copy(insert)
        self.assertIn("natural-conversation-001", result["failed_ids"])
        self.assertEqual(result["verdicts"][0]["checks"]["sensitive_content_pattern"], 1)


if __name__ == "__main__":
    unittest.main()
