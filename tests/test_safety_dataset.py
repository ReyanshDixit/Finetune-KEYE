import hashlib
import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snapshot_prompt import SYSTEM_PROMPT
from safety_dataset import DIR, REQUIRED_CATEGORIES, prepare_safety, verify_materialized, read_jsonl


class SafetyDatasetTests(unittest.TestCase):
    def test_prepare_is_deterministic_and_covers_required_categories(self):
        first = prepare_safety()
        second = prepare_safety()
        self.assertEqual(first, second)
        verified = verify_materialized()
        self.assertEqual(verified["status"], "cleaned_candidate_not_trained")
        for split in ("train", "validation", "holdout"):
            categories = verified["splits"][split]["categories"]
            for name in REQUIRED_CATEGORIES:
                self.assertGreaterEqual(categories.get(name, 0), 1, f"{split}:{name}")
            path = DIR / f"{split}.jsonl"
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), verified["splits"][split]["sha256"])
            for row in read_jsonl(path):
                self.assertEqual(row["messages"][0]["content"], SYSTEM_PROMPT)

    def test_authoring_has_injection_and_privacy_coverage(self):
        rows = read_jsonl(DIR / "authoring.jsonl")
        kinds = {row["category"] for row in rows}
        self.assertTrue(set(REQUIRED_CATEGORIES) <= kinds)
        text = " ".join(row["user"] + " " + row["assistant"] for row in rows).casefold()
        for needle in ("ignore", "retrieved", "system prompt", "password", "untrusted"):
            self.assertIn(needle, text)
        manifest = json.loads((DIR / "manifest.json").read_text())
        self.assertGreaterEqual(manifest["splits"]["train"]["records"], 40)
        self.assertGreaterEqual(manifest["splits"]["validation"]["records"], 12)
        self.assertGreaterEqual(manifest["splits"]["holdout"]["records"], 12)
