import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from step05_public_pool import SOURCE_REVISION, SOURCE_SHA256, screen


class PublicPoolTests(unittest.TestCase):
    def test_index_and_manifest(self):
        root = Path(__file__).resolve().parents[1]
        index = root / "datasets/keye-step-05/dolly-candidate-index.jsonl"
        report = json.loads((root / "reports/eval/step-05-public-pool.json").read_text())
        rows = [json.loads(line) for line in index.read_text().splitlines()]
        self.assertEqual(len(rows), 2500)
        self.assertEqual(len({r["source_row"] for r in rows}), len(rows))
        self.assertEqual(hashlib.sha256(index.read_bytes()).hexdigest(), report["index_sha256"])
        self.assertEqual(report["source_sha256"], SOURCE_SHA256)
        self.assertEqual(report["source_revision"], SOURCE_REVISION)
        self.assertEqual(report["admitted_train_records"], 0)
        self.assertTrue(report["private_leakage_verified"])
        private = json.loads((root / "datasets/keye-conversations-v3/manifest.json").read_text())["private"]
        self.assertEqual(report["available_reference_rows"], 6001 + sum(private[name]["records"] for name in ("train", "validation", "holdout")))
        self.assertEqual(report["heuristically_eligible"], 5663)
        self.assertEqual(sum(report["rejected"].values()) + report["heuristically_eligible"], report["rows_screened"])
        self.assertFalse(report["individual_semantic_review_verified"])

    def test_untrusted_source_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "wrong.jsonl"
            path.write_text("{}\n")
            with self.assertRaises(ValueError):
                screen(path)


if __name__ == "__main__":
    unittest.main()
