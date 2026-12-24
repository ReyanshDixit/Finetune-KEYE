"""Dataset checks for the frozen model-one-v1 slice."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path[:0] = [str(ROOT / "datasets"), str(ROOT / "training")]

import build_model_one
import check_leakage
from loss_mask import IGNORE_INDEX, encode_assistant_only, supervised_positions

DATASET = ROOT / "datasets" / "model-one-v1"
REQUIRED = (
    "provenance", "license", "source_url", "retrieval_date", "content_hash",
    "language", "task_category", "requires_search", "messages", "prompt", "answer",
)
CATEGORIES = set(build_model_one.CATEGORIES)


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


class TinyTokenizer:
    eos_token_id = 2
    all_special_ids = [1, 2]
    START = "<|im_start|>"
    END = "<|im_end|>"

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets, cursor = [], [], 0
        while cursor < len(text):
            if text.startswith(self.START, cursor):
                end, token = cursor + len(self.START), 1
            elif text.startswith(self.END, cursor):
                end, token = cursor + len(self.END), 2
            else:
                end, token = cursor + 1, ord(text[cursor]) + 3
            ids.append(token)
            offsets.append((cursor, end))
            cursor = end
        return type("Encoded", (), {"input_ids": ids, "offset_mapping": offsets})()


class ModelOneDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train = load_jsonl(DATASET / "train.jsonl")
        cls.holdout = load_jsonl(DATASET / "holdout.jsonl")
        cls.rows = cls.train + cls.holdout
        cls.manifest = json.loads((DATASET / "manifest.json").read_text(encoding="utf-8"))

    def test_net_new_count_and_frozen_multilingual_before_counts(self):
        self.assertGreaterEqual(len(self.rows), 3000)
        self.assertEqual(self.manifest["before"]["train"], 798)
        self.assertEqual(self.manifest["before"]["holdout"], 187)
        self.assertEqual(self.manifest["before"]["total"], 985)
        self.assertEqual(self.manifest["after"]["net_new"], len(self.rows))
        self.assertEqual(len(self.train), self.manifest["train"]["records"])
        self.assertEqual(len(self.holdout), self.manifest["holdout"]["records"])
        self.assertTrue(self.manifest["holdout"]["frozen"])

    def test_required_metadata_and_categories(self):
        seen_categories = set()
        hashes = set()
        pairs = set()
        for row in self.rows:
            for field in REQUIRED:
                self.assertIn(field, row)
            self.assertIn(row["task_category"], CATEGORIES)
            self.assertEqual(row["category"], row["task_category"])
            self.assertIsInstance(row["requires_search"], bool)
            self.assertEqual(row["license"], "CC0-1.0")
            self.assertEqual(len(row["content_hash"]), 64)
            self.assertEqual(row["content_hash"], build_model_one.content_hash(row["messages"]))
            if row["requires_search"]:
                self.assertTrue(row["source_url"])
                self.assertEqual(row["retrieval_date"], "2026-12-24")
            else:
                self.assertTrue(row["source_url"] is None or isinstance(row["source_url"], str))
            seen_categories.add(row["task_category"])
            self.assertNotIn(row["content_hash"], hashes)
            hashes.add(row["content_hash"])
            key = build_model_one.pair_key(row)
            self.assertNotIn(key, pairs)
            pairs.add(key)
        self.assertEqual(seen_categories, CATEGORIES)
        self.assertEqual(len(self.manifest["categories"]), 7)

    def test_holdout_checksum_integrity(self):
        train_bytes = (DATASET / "train.jsonl").read_bytes()
        holdout_bytes = (DATASET / "holdout.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(train_bytes).hexdigest(), self.manifest["train"]["sha256"])
        self.assertEqual(hashlib.sha256(holdout_bytes).hexdigest(), self.manifest["holdout"]["sha256"])
        self.assertEqual(hashlib.sha256(train_bytes + holdout_bytes).hexdigest(), self.manifest["combined_sha256"])

    def test_leakage_check_passes_on_frozen_split(self):
        report = check_leakage.check(
            DATASET / "train.jsonl",
            DATASET / "holdout.jsonl",
            ROOT / "datasets" / "multilingual-v1" / "holdout.jsonl",
        )
        self.assertEqual(report["leaks"], 0)
        multilingual = check_leakage.check(
            ROOT / "datasets" / "multilingual-v1" / "train.jsonl",
            ROOT / "datasets" / "multilingual-v1" / "holdout.jsonl",
        )
        self.assertEqual(multilingual["leaks"], 0)

    def test_leakage_check_fails_on_synthetic_prompt_leak(self):
        leaked = dict(self.holdout[0])
        train = [leaked, self.train[0]]
        holdout = [self.holdout[0]]
        with tempfile.TemporaryDirectory() as directory:
            train_path = Path(directory) / "train.jsonl"
            holdout_path = Path(directory) / "holdout.jsonl"
            train_path.write_text("".join(json.dumps(row) + "\n" for row in train), encoding="utf-8")
            holdout_path.write_text("".join(json.dumps(row) + "\n" for row in holdout), encoding="utf-8")
            with self.assertRaises(ValueError):
                check_leakage.check(train_path, holdout_path)

    def test_zero_overlap_with_multilingual_v1_holdout(self):
        reserved = set()
        for row in load_jsonl(ROOT / "datasets" / "multilingual-v1" / "holdout.jsonl"):
            reserved.add(build_model_one.normalize(row["prompt"]))
        for row in self.rows:
            self.assertNotIn(build_model_one.normalize(row["prompt"]), reserved)

    def test_assistant_only_loss_on_multiturn_and_tool_rows(self):
        tokenizer = TinyTokenizer()
        multi = next(row for row in self.rows if row["task_category"] == "multi_turn_conversation")
        tool = next(row for row in self.rows if row["task_category"] == "tool_use_search_fetch")
        for row in (multi, tool):
            input_ids, labels = encode_assistant_only(tokenizer, row["messages"])
            self.assertEqual(len(input_ids), len(labels))
            supervised = supervised_positions(labels)
            self.assertTrue(supervised)
            assistant_text = "".join(
                message["content"] for message in row["messages"] if message["role"] == "assistant"
            )
            self.assertTrue(assistant_text)
            masked_roles = {message["role"] for message in row["messages"] if message["role"] != "assistant"}
            self.assertTrue({"system", "user"} <= masked_roles or "user" in masked_roles)
            self.assertTrue(any(label == IGNORE_INDEX for label in labels))
            self.assertTrue(any(label != IGNORE_INDEX for label in labels))


if __name__ == "__main__":
    unittest.main()
