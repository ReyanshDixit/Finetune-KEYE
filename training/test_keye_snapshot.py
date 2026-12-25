import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import keye_snapshot as snapshot
from evaluate_qwen3_4b import comparison_order, summarize
from train_qwen3_4b import DEFAULT_CONFIG, configured_weights, read_splits, require_current_system_snapshot


class KeyeSnapshot(unittest.TestCase):
    def test_reviewed_snapshot_and_sampler(self):
        metadata, files = snapshot.build()
        expected = json.loads((snapshot.HERE / "manifest.json").read_bytes())["seed"]
        self.assertEqual(metadata, expected)
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp)
            for name, data in files.items():
                (target / (name + ".jsonl")).write_bytes(data)
            manifest = target / "manifest.json"
            manifest.write_text(json.dumps(metadata))
            rows, _ = read_splits(target)
            require_current_system_snapshot(target, rows)
            self.assertEqual([len(rows[name]) for name in snapshot.SPLITS], [54, 8, 8])
            self.assertEqual(configured_weights(target, DEFAULT_CONFIG)["oasst1_dialogue"], 2)
            metadata["train"]["sha256"] = "bad"
            manifest.write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                configured_weights(target, DEFAULT_CONFIG)

    def test_distinct_from_existing_evaluation_data(self):
        held = snapshot.benchmark_prompts()
        for name in ("data", "datasets"):
            for path in (snapshot.ROOT / name).rglob("*.jsonl"):
                if not any(key in path.name for key in ("holdout", "validation")):
                    continue
                for line in path.read_bytes().splitlines():
                    row = json.loads(line)
                    values = [row.get("prompt"), row.get("user")]
                    values.extend(m["content"] for m in row.get("messages", []) if m["role"] == "user")
                    held.update(snapshot.normalize(v) for v in values if isinstance(v, str))
        _, files = snapshot.build()
        for raw in files.values():
            for line in raw.splitlines():
                for msg in json.loads(line)["messages"]:
                    if msg["role"] == "user":
                        self.assertNotIn(snapshot.normalize(msg["content"]), held)

    def test_fail_closed_on_unverified_archive_and_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "changed.zip"
            with zipfile.ZipFile(path, "w") as output:
                output.writestr("analyst-tech-merged-v1/manifest.json", "{}")
            with self.assertRaisesRegex(ValueError, "Unverified pilot"):
                snapshot.build(path)
        first = json.loads((snapshot.HERE / "seed.jsonl").read_bytes().splitlines()[0])
        key = snapshot.normalize(first["messages"][0]["content"])
        with patch.object(snapshot, "benchmark_prompts", return_value={key}):
            with self.assertRaisesRegex(ValueError, "evaluation prompt"):
                snapshot.build()

    def test_quarantine_excludes_entire_private_group(self):
        row = {"group_id": "synthetic", "source": "test", "category": "test", "language": "en",
               "messages": [{"role": "user", "content": "Review my private example please"},
                            {"role": "assistant", "content": "example@example.test"}]}
        with patch.object(snapshot, "reviewed", return_value=[("train", row)]):
            meta, data = snapshot.build("synthetic")
        self.assertEqual(meta["quarantined_group_sha256"], [snapshot.digest(b"synthetic")])
        self.assertNotIn(b"example@example.test", data["train"])
        self.assertEqual(meta["train"]["records"], 54)

    def test_variant_order_and_denominators(self):
        self.assertEqual(comparison_order(1, False), ("tuned", "base"))
        self.assertEqual({comparison_order(i, True)[0] for i in range(3)}, {"base", "pilot", "tuned"})
        record = {"category": "coding", "variants": {"pilot": [
            {"finish_reason": "length", "output_tokens": 10, "seconds": 2.0},
            {"finish_reason": "prior_turn_failed"}]}}
        result = summarize([record], "category")["coding"]["pilot"]
        self.assertEqual(result["turns"], 2)
        self.assertEqual(result["tokens_per_second"], 5)
