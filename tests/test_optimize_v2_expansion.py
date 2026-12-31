import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))
import optimize_v2_expansion as expansion


class ExpansionTest(unittest.TestCase):
    def setUp(self):
        self.data = expansion.rows((expansion.BATCH / "candidates.jsonl").read_bytes())

    def candidate(self, prompt, answer, group):
        row = copy.deepcopy(self.data[0])
        row["group_id"] = f"optimize-v2-test-{group}"
        row["messages"] = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
        row["content_hash"] = expansion.digest_row(row)
        return row

    def evaluate(self, data, existing=None):
        baseline = {"train": [], "validation": [], "holdout": existing or []}
        metadata = {"counts": {"train": 0, "validation": 0, "holdout": len(baseline["holdout"])}, "prompt_sha256": "wrong"}
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            raw = b"".join(expansion.canonical(r) + b"\n" for r in data)
            candidates, manifest = directory / "candidates", directory / "manifest"
            candidates.write_bytes(raw)
            manifest.write_bytes(expansion.canonical({"records": len(data), "sha256": expansion.sha(raw), "status": "quarantine"}))
            with patch.object(expansion, "archive_rows", return_value=(baseline, metadata)), patch.object(expansion, "reviewed_expansion", return_value=None):
                return expansion.evaluate(None, candidates, manifest, public_paths=[])

    def test_manifest_and_coverage(self):
        raw = (expansion.BATCH / "candidates.jsonl").read_bytes()
        manifest = json.loads((expansion.BATCH / "manifest.json").read_bytes())
        self.assertEqual(manifest, {"records": len(self.data), "sha256": expansion.sha(raw), "status": "quarantine"})
        self.assertEqual(len(self.data), 67)
        self.assertEqual({row["attack_category"] for row in self.data if row["category"] == "security"}, expansion.SECURITY)
        self.assertEqual(len({x["group_id"] for x in self.data}), len(self.data))
        for row in self.data:
            expansion.candidate_valid(row)

    def test_tamper_rejected(self):
        row = self.data[0]
        row["messages"][0]["content"] += " modified"
        with self.assertRaisesRegex(ValueError, "checksum"):
            expansion.candidate_valid(row)

    def test_eligible_flag_rejected_even_rehashed(self):
        row = self.data[0]
        row["training_eligible"] = True
        row["content_hash"] = expansion.digest_row(row)
        with self.assertRaisesRegex(ValueError, "quarantine"):
            expansion.candidate_valid(row)

    def test_cross_role_holdout_and_privacy_block(self):
        baseline = [{"messages": [{"role": "user", "content": "protected phrase"}, {"role": "assistant", "content": "old answer"}]}]
        result = self.evaluate([self.candidate("unique prompt", "protected phrase", "1"),
                                self.candidate("another unique prompt", "Email example@example.org", "2")], baseline)
        self.assertEqual(result["rejected"], {"protected_cross_role_exact": 1, "privacy_pattern": 1})
        self.assertFalse(result["promotion"])

    def test_near_duplicate_and_no_admission(self):
        result = self.evaluate([self.candidate("Explain the exact process for local resource scheduling", "first answer", "1"),
                                self.candidate("Explain the exact process for local resource scheduling", "second answer", "2")])
        self.assertEqual(result["provisionally_screened_unique"], 1)
        self.assertEqual(result["rejected"], {"existing_or_near_prompt": 1})
        self.assertEqual(result["admitted_train_records"], 0)
        self.assertFalse(result["prompt_matches_expected"])

    def test_duplicate_id_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            self.evaluate([self.data[0], self.data[0]])

    def test_missing_reviewed_expansion_not_screened(self):
        result = self.evaluate([self.data[0]])
        self.assertIsNone(result["reviewed_expansion_rows_screened"])
        self.assertTrue(any("not screened" in x for x in result["blockers"]))


if __name__ == "__main__":
    unittest.main()
