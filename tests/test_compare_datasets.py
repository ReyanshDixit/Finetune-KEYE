"""Validation tests for the read-only local dataset comparison."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from compare_datasets import compare, format_report, main
from conversation_data import SPLITS


def row(group, language="en", pairs=1, source="fixture"):
    return {
        "group_id": group, "language": language, "source": source, "category": "fixture",
        "messages": [
            {"role": role, "content": f"{group} {index} {role}"}
            for index in range(pairs) for role in ("user", "assistant")
        ],
    }


def write_dataset(directory, rows):
    directory.mkdir(exist_ok=True)
    manifest = {}
    for split in SPLITS:
        payload = "".join(json.dumps(item, sort_keys=True) + "\n" for item in rows[split]).encode()
        (directory / f"{split}.jsonl").write_bytes(payload)
        manifest[split] = {"records": len(rows[split]), "sha256": hashlib.sha256(payload).hexdigest()}
    (directory / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")


def snapshot(path):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.iterdir() if f.is_file()}


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        directory = Path(self.temp.name)
        self.baseline, self.candidate = directory / "old", directory / "new"
        self.reference = directory / "reference.json"
        self.old = {split: [row(split)] for split in SPLITS}
        self.new = {split: [*self.old[split], row(f"{split}-new", "hi", 2, "reviewed source")] for split in SPLITS}
        write_dataset(self.baseline, self.old)
        write_dataset(self.candidate, self.new)
        self.reference.write_bytes((self.baseline / "manifest.json").read_bytes())

    def test_metrics_read_only_and_cli_success(self):
        before = snapshot(self.baseline), snapshot(self.candidate)
        result = compare(self.baseline, self.candidate, self.reference)
        for split in SPLITS:
            baseline, candidate = result["splits"][split].values()
            self.assertEqual(baseline["records"], 1)
            self.assertEqual(baseline["multi_turn"], 0)
            self.assertEqual(baseline["assistant_turns"], 1)
            self.assertEqual(baseline["language_labels"], 1)
            self.assertEqual(baseline["multi_turn_language_labels"], 0)
            self.assertEqual(candidate["records"], 2)
            self.assertEqual(candidate["multi_turn"], 1)
            self.assertEqual(candidate["assistant_turns"], 3)
            self.assertEqual(candidate["language_labels"], 2)
            self.assertEqual(candidate["multi_turn_language_labels"], 1)
            self.assertEqual(candidate["sources"], {"fixture": 1, "reviewed source": 1})
        rendered = format_report(result)
        self.assertIn("exact prefix", rendered)
        self.assertIn("evaluation-only", rendered)
        self.assertIn(result["split_sha256"]["baseline"]["train"], rendered)
        self.assertIn("reviewed source", rendered)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(main(["--baseline",str(self.baseline),"--candidate",str(self.candidate),
                                   "--baseline-reference",str(self.reference)]), 0)
        self.assertIn("PASS:", output.getvalue())
        self.assertEqual(before, (snapshot(self.baseline), snapshot(self.candidate)))

    def test_all_old_split_mutations_rejected_even_with_updated_hash(self):
        for split in SPLITS:
            with self.subTest(split=split):
                altered = {k: list(v) for k,v in self.new.items()}
                changed = json.loads(json.dumps(altered[split][0]))
                changed["messages"][1]["content"] = "Changed existing answer"
                altered[split][0] = changed
                write_dataset(self.candidate, altered)
                with self.assertRaisesRegex(ValueError, f"Old {split} bytes"):
                    compare(self.baseline, self.candidate, self.reference)

    def test_changed_baseline_rejected_even_with_new_manifest(self):
        # Gracefully reject the situation where both datasets are consistently
        # rewritten and their local manifests regenerated.
        altered = {k: list(v) for k,v in self.old.items()}
        altered["train"] = [row("changed-baseline")]
        write_dataset(self.baseline, altered)
        write_dataset(self.candidate, {k: [*v,row(k+"-new")] for k,v in altered.items()})
        with self.assertRaisesRegex(ValueError, "pinned reference"):
            compare(self.baseline, self.candidate, self.reference)

    def test_existing_trainer_checks_reused(self):
        file = self.candidate / "holdout.jsonl"
        file.write_bytes(file.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Dataset checksum mismatch"):
            compare(self.baseline, self.candidate, self.reference)
        changed = {k:list(v) for k,v in self.new.items()}
        duplicate_group = row("new-holdout-request")
        duplicate_group["group_id"] = changed["train"][0]["group_id"]
        changed["holdout"].append(duplicate_group)
        write_dataset(self.candidate, changed)
        with self.assertRaisesRegex(ValueError, "Group leakage"):
            compare(self.baseline, self.candidate, self.reference)
        # Same normalized history in two different groups is still blocked.
        duplicate_history = json.loads(json.dumps(self.old["train"][0]))
        duplicate_history["group_id"] = "new-group"
        changed["holdout"] = [*self.new["holdout"], duplicate_history]
        write_dataset(self.candidate, changed)
        with self.assertRaisesRegex(ValueError, "Duplicate normalized user-history"):
            compare(self.baseline, self.candidate, self.reference)

    def test_cli_failure_prints_no_success_or_data(self):
        (self.candidate / "train.jsonl").unlink()
        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            status = main(["--baseline",str(self.baseline),"--candidate",str(self.candidate),
                           "--baseline-reference",str(self.reference)])
        self.assertEqual(status,1)
        self.assertEqual(stdout.getvalue(),"")
        self.assertIn("Comparison blocked",stderr.getvalue())
        self.assertNotIn("PASS:",stderr.getvalue())

    def test_terminal_source_metadata_escaped(self):
        changed = {k:list(v) for k,v in self.new.items()}
        changed["train"].append(row("new-unsafe-source",source="bad\x1b[31m"))
        write_dataset(self.candidate, changed)
        rendered=format_report(compare(self.baseline,self.candidate,self.reference))
        self.assertNotIn("\x1b",rendered)
        self.assertIn("\\u001b",rendered)

    def test_vscode_task_explicit_read_only_launcher(self):
        tasks=json.loads((ROOT / ".vscode/tasks.json").read_text())["tasks"]
        task=next(item for item in tasks if item["label"]=="Local Assistant: Compare Reviewed Datasets (Read-only)")
        self.assertEqual(task["type"],"process")
        self.assertEqual(task["command"],"python3")
        self.assertIn("production-editorial-oasst2-reviewed-v1"," ".join(task["args"]))
        self.assertNotIn("runOptions",task)
        self.assertTrue(task["presentation"]["focus"])
