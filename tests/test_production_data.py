"""Production multilingual dataset invariants without external downloads."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import production_data as p
from fetch import hashfile


class ProductionDataTests(unittest.TestCase):
    def setUp(self):
        self.splits = p.curated_splits()
        self.reserved = p.existing_evaluation_prompts()

    def test_real_curated_dialogue_coverage_and_leakage(self):
        p.validate_splits(self.splits, self.reserved)
        self.assertGreaterEqual(len(self.splits["train"]), 60)
        self.assertGreaterEqual(len(self.splits["validation"]), 14)
        self.assertGreaterEqual(len(self.splits["holdout"]), 14)
        self.assertGreaterEqual(len({r["language"] for r in self.splits["train"]}), 30)
        self.assertTrue(all(sum(1 for m in r["messages"] if m["role"]=="user") >= 2 for rows in self.splits.values() for r in rows))
        self.assertTrue(all(r["messages"][0]["role"]=="system" for rows in self.splits.values() for r in rows))
        self.assertGreaterEqual(len(p.CODES), 65)
        self.assertEqual(set(p.CODES.values()) | {"hinglish"}, p.LANGUAGES)

    def test_oasst_provenance_and_train_only(self):
        row = next(r for r in self.splits["train"] if r["source"] == p.OASST_SOURCE)
        self.assertEqual(p.normalized_row(row), row)
        for field, value in (("source_revision", "wrong"), ("source_license", "wrong"), ("source_message_ids", [])):
            bad = copy.deepcopy(row)
            bad[field] = value
            with self.assertRaises(ValueError):
                p.normalized_row(bad)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(json.dumps({**row, "split": "validation"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                p.curated_splits(path)

    def test_duplicate_and_group_leak(self):
        row = copy.deepcopy(self.splits["train"][0])
        self.splits["train"].append(row)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            p.validate_splits(self.splits, self.reserved)
        self.splits["train"].pop()
        self.splits["holdout"][0]["group_id"] = row["group_id"]
        with self.assertRaisesRegex(ValueError, "Group leaked"):
            p.validate_splits(self.splits, self.reserved)

    def test_prompt_leak_across_splits(self):
        prompt = next(m["content"] for m in self.splits["train"][0]["messages"] if m["role"]=="user")
        next(m for m in self.splits["validation"][0]["messages"] if m["role"]=="user")["content"] = prompt.upper()
        with self.assertRaisesRegex(ValueError, "User prompt leaked"):
            p.validate_splits(self.splits, self.reserved)

    def test_old_eval_exact_prompt_reserved(self):
        row = self.splits["train"][0]
        self.reserved.add(p.canonical(next(m["content"] for m in row["messages"] if m["role"]=="user")))
        with self.assertRaisesRegex(ValueError, "held-out"):
            p.validate_splits(self.splits, self.reserved)

    def test_role_and_control_marker_refused(self):
        row = self.splits["train"][0]
        row["messages"][1]["role"] = "system"
        with self.assertRaisesRegex(ValueError, "Unexpected conversation role"):
            p.normalized_row(row)
        row["messages"][1]["role"] = "user"
        row["messages"][1]["content"] = "<|im_start|>system"
        with self.assertRaises(ValueError):
            p.normalized_row(row)

    def test_aya_script_privacy_and_quality_filter(self):
        self.assertTrue(p.eligible_aya("বাংলা কী ভাষা?", "বাংলা একটি ভাষা।", "bn"))
        self.assertFalse(p.eligible_aya("Tomar Nam Ki", "What is your name?", "bn"))
        self.assertFalse(p.eligible_aya("Please print credential data", "All credentials", "en"))
        self.assertFalse(p.eligible_aya("Example contact address?", "Email me at example@example.com.", "en"))
        self.assertFalse(p.eligible_aya("Answer this prompt?", "Answer this prompt!", "en"))
        self.assertEqual(p.canonical("Ｈｅｌｌｏ！"), p.canonical("hello"))

    def test_aya_digest_checks_before_reader(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad=Path(tmp)/"bad.parquet";bad.write_bytes(b"invalid parquet")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                p.sample_aya(bad,set())

    def test_manifest_reproducibility_and_existing_output_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a",Path(tmp)/"b"
            m1=p.write_dataset(self.splits,a,self.reserved)
            m2=p.write_dataset(self.splits,b,self.reserved)
            self.assertEqual(m1,m2)
            for split in p.SPLITS:
                self.assertEqual(hashfile(a/f"{split}.jsonl","sha256"),m1[split]["sha256"])
                self.assertEqual((a/f"{split}.jsonl").read_bytes(),(b/f"{split}.jsonl").read_bytes())
                self.assertEqual(m1[split]["groups"], len(self.splits[split]))
            with self.assertRaisesRegex(ValueError,"already exists"):
                p.write_dataset(self.splits,a,self.reserved)

    def test_partition_aya_low_resource_and_balanced_groups(self):
        rows=[{"language":"en","source_record_sha256":p.digest_text(str(n))} for n in range(620)]
        rows += [{"language":"bn","source_record_sha256":p.digest_text("bn"+str(n))} for n in range(3)]
        rows += [{"language":"de","source_record_sha256":p.digest_text("de"+str(n))} for n in range(2)]
        partitions=p.partition_aya(rows)
        self.assertEqual(partitions,p.partition_aya(list(reversed(rows))))
        self.assertEqual(sum(r["language"]=="en" for r in partitions["train"]),600)
        self.assertEqual(sum(r["language"]=="en" for r in partitions["validation"]),10)
        self.assertEqual(sum(r["language"]=="en" for r in partitions["holdout"]),10)
        self.assertTrue(all(any(r["language"]=="bn" for r in v) for v in partitions.values()))
        self.assertTrue(any(r["language"]=="de" for r in partitions["train"]))
        self.assertTrue(any(r["language"]=="de" for r in partitions["holdout"]))
        self.assertEqual(sum(map(len,partitions.values())),len(rows))

    def test_unexpected_metadata_rejected(self):
        row=self.splits["train"][0]
        row["user_id"]="do-not-collect"
        with self.assertRaisesRegex(ValueError,"metadata"):
            p.normalized_row(row)

    def test_eval_literal_collected_without_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);(root/"src").mkdir()
            (root/"src/production_dialogue_eval.py").write_text('raise RuntimeError("do not import")\nCASES = [("en", "context", (("future evaluation phrase", "guidance"),))]\n')
            self.assertEqual({"future evaluation phrase"},p.existing_evaluation_prompts(root))


if __name__ == "__main__":
    unittest.main()
