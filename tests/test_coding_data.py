import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from coding_data import DATA,readfile,sha
from code_sandbox import static_safe,python_code,FENCE
class CodingDataTests(unittest.TestCase):
    def test_split_group_disjointness_and_manifest(self):
        manifest=json.loads((DATA/"manifest.json").read_text())
        groups=set()
        for split in ("train","validation","test"):
            path=DATA/f"{split}.jsonl"; rows=readfile(path); keys={r["group"] for r in rows}
            self.assertFalse(groups.intersection(keys))
            groups.update(keys)
            self.assertEqual(sha(path),manifest[split]["sha256"])
            self.assertEqual(len(rows),manifest[split]["records"])
        self.assertEqual(len(readfile(DATA/"train.jsonl")),74)
    def test_mbpp_train_only_and_verified(self):
        rows=readfile(DATA/"mbpp-selected.jsonl")
        self.assertEqual(len(rows),20)
        self.assertTrue(all(601<=r["task_id"]<=974 and r["verification"]["status"]=="pass" and r["source_license"]=="CC-BY-4.0" for r in rows))
    def test_sandbox_static_denials(self):
        self.assertFalse(static_safe("import os"))
        self.assertFalse(static_safe("open('file')"))
        self.assertFalse(static_safe("eval('42')"))
        self.assertFalse(static_safe("raise SystemExit(0)"))
        self.assertFalse(static_safe("__builtins__"))
        self.assertTrue(static_safe("def f(x): return x+1"))
        self.assertEqual(python_code(FENCE+"python\nprint(1)\n"+FENCE),"print(1)")
