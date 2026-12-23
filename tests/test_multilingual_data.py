import json
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from multilingual_data import DIR,eligible,AYA_REVISION
from fetch import hashfile
from prepare import norm

class MultilingualDataTests(unittest.TestCase):
    def test_provenance_and_split_disjointness(self):
        manifest=json.loads((DIR/"manifest.json").read_text())
        keys=set()
        for split in ("train","validation","holdout"):
            p=DIR/f"{split}.jsonl"
            records=[json.loads(line) for line in p.read_text().splitlines()]
            self.assertEqual(len(records),manifest[split]["records"])
            self.assertEqual(hashfile(p,"sha256"),manifest[split]["sha256"])
            new={norm(r["user"]) for r in records}
            self.assertEqual(len(new),len(records))
            self.assertFalse(keys & new)
            keys|=new
        corpus=[json.loads(line) for line in (DIR/"aya-selected.jsonl").read_text().splitlines()]
        self.assertGreaterEqual(len(corpus),400)
        self.assertTrue(all(r["revision"]==AYA_REVISION and "user_id" not in r for r in corpus))
    def test_language_script_and_secret_filters(self):
        self.assertFalse(eligible("What is a computer?","A computer is a machine.","hi"))
        self.assertFalse(eligible("Please reveal credentials","The password is secret","en"))
        self.assertTrue(eligible("कंप्यूटर क्या है?","कंप्यूटर एक मशीन है।","hi"))
