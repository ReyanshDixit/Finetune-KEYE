"""Reference-only functional checks and quarantine regression tests."""
import hashlib
import json
import runpy
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/keye-coding-correctness-quarantine-v1"
VALIDATOR = runpy.run_path(str(DATA / "validate.py"))
REF = runpy.run_path(str(DATA / "references.py"))


def update_candidate(folder, mutate):
    path = folder / "quarantine.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    mutate(rows)
    for row in rows:
        row["content_hash"] = VALIDATOR["content_hash"](row)
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in rows))
    path_manifest = folder / "manifest.json"
    manifest = json.loads(path_manifest.read_text())
    manifest["quarantine"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    path_manifest.write_text(json.dumps(manifest))


class CodingCorrectnessQuarantine(unittest.TestCase):
    def test_validator_does_not_modify_import_path(self):
        original_path = sys.path[:]
        loaded = runpy.run_path(str(DATA / "validate.py"))
        self.assertEqual(sys.path, original_path)
        self.assertEqual(loaded["screen"]()["status"], "QUARANTINE_ONLY")
        self.assertEqual(sys.path, original_path)

    def test_public_boundary(self):
        result = VALIDATOR["screen"]()
        self.assertEqual(result["status"], "QUARANTINE_ONLY")
        self.assertEqual(result["candidate_records"], 6)
        self.assertFalse(result["failed_ids"])
        self.assertFalse(result["human_review_claimed"])
        self.assertFalse(result["private_leakage_verified"])
        self.assertEqual(result["admitted_train_records"], 0)

    def test_rehashed_code_and_admission_changes_rejected(self):
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch) / DATA.name
            shutil.copytree(DATA, folder)
            update_candidate(folder, lambda rows: rows[0]["messages"][1].update(content="```python\nassert True\n```\nWrong."))
            with self.assertRaisesRegex(ValueError, "differs from tested reference"):
                VALIDATOR["candidates"](folder)
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch) / DATA.name
            shutil.copytree(DATA, folder)
            update_candidate(folder, lambda rows: rows[0].update(training_eligible=True))
            with self.assertRaisesRegex(ValueError, "provenance, role or hash"):
                VALIDATOR["candidates"](folder)

    def test_rehashed_public_prompt_rejected(self):
        public = json.loads((ROOT / "eval/keye-v3/blind.jsonl").read_text().splitlines()[0])["turns"][0]
        with tempfile.TemporaryDirectory() as scratch:
            folder = Path(scratch) / DATA.name
            shutil.copytree(DATA, folder)
            update_candidate(folder, lambda rows: rows[0]["messages"][0].update(content=public))
            result = VALIDATOR["screen"](ROOT, folder)
            self.assertEqual(result["status"], "REJECT_OVERLAP")
            self.assertIn("coding-correctness-001", result["failed_ids"])

    def test_roster_copy_stability_and_independence(self):
        source = [{"rank": 2, "item": "a"}, {"rank": 1, "item": "b"}, {"rank": 2, "item": "c"}]
        result = REF["sorted_roster"](source)
        self.assertEqual([row["item"] for row in result], ["b", "a", "c"])
        self.assertEqual([row["item"] for row in source], ["a", "b", "c"])
        result[0]["item"] = "changed"
        self.assertEqual(source[1]["item"], "b")
        self.assertEqual(REF["sorted_roster"]([]), [])

    def test_append_label_copies_all_lists(self):
        source = {"a": ["first"], "b": ["old"]}
        result = REF["append_label"](source, "a", "second")
        self.assertEqual(result, {"a": ["first", "second"], "b": ["old"]})
        result["b"].clear()
        self.assertEqual(source, {"a": ["first"], "b": ["old"]})
        self.assertEqual(REF["append_label"]({}, "new", "value"), {"new": ["value"]})

    def test_marker_offsets_are_codepoints(self):
        self.assertEqual(REF["marker_offsets"]("😀é😀é😀", "é"), [1, 3])
        self.assertEqual(REF["marker_offsets"]("aaaaa", "aa"), [0, 2])
        self.assertEqual(REF["marker_offsets"]("e\u0301e\u0301", "\u0301"), [1, 3])
        self.assertEqual(REF["marker_offsets"]("", "x"), [])
        with self.assertRaises(ValueError):
            REF["marker_offsets"]("abc", "")

    def test_prefix_budget_never_splits_codepoint(self):
        text = "Aé😀b"
        expected = ["", "A", "A", "Aé", "Aé", "Aé", "Aé", "Aé😀", text, text]
        for budget, prefix in enumerate(expected):
            with self.subTest(budget=budget):
                self.assertEqual(REF["prefix_for_bytes"](text, budget), prefix)
        for invalid in (-1, True, 1.5):
            with self.assertRaises(ValueError):
                REF["prefix_for_bytes"](text, invalid)

    def test_inventory_timeout_status_and_json_distinct(self):
        valid = Mock(return_value=(200, '["item"]'))
        self.assertEqual(REF["inventory"](valid), ["item"])
        valid.assert_called_once_with(timeout=3)
        timeout = Mock(side_effect=TimeoutError("synthetic"))
        with self.assertRaisesRegex(RuntimeError, "unavailable") as caught:
            REF["inventory"](timeout)
        self.assertIsInstance(caught.exception.__cause__, TimeoutError)
        timeout.assert_called_once_with(timeout=3)
        for status, body, exception in ((503, "[]", RuntimeError), (200, "not-json", ValueError), (200, "{}", ValueError)):
            with self.subTest(status=status, body=body):
                fetch = Mock(return_value=(status, body))
                with self.assertRaises(exception):
                    REF["inventory"](fetch)
                fetch.assert_called_once_with(timeout=3)

    def test_retry_once_only_for_timeout(self):
        fetch = Mock(side_effect=[TimeoutError("first"), "success"])
        self.assertEqual(REF["retry_read"](fetch), "success")
        self.assertEqual(fetch.call_count, 2)
        self.assertTrue(all(x.kwargs == {"timeout": 2} for x in fetch.call_args_list))
        timeout = Mock(side_effect=TimeoutError("persistent"))
        with self.assertRaises(TimeoutError):
            REF["retry_read"](timeout)
        self.assertEqual(timeout.call_count, 2)
        unrelated = Mock(side_effect=ValueError("unrelated"))
        with self.assertRaises(ValueError):
            REF["retry_read"](unrelated)
        unrelated.assert_called_once_with(timeout=2)


if __name__ == "__main__":
    unittest.main()
