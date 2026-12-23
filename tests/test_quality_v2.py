import json
import hashlib
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from token_chunks import token_windows
from quality_v2 import DIR
from prepare import DATA,norm,read_records

class QualityV2Tests(unittest.TestCase):
    def test_token_windows_bound_and_overlap(self):
        chunks=token_windows(list(range(11)),5,2)
        self.assertEqual([(c["start_token"],c["end_token"]) for c in chunks],[(0,5),(3,8),(6,11)])
        self.assertTrue(all(len(c["token_ids"])<=5 for c in chunks))
        self.assertEqual(token_windows([],5),[])
        with self.assertRaises(ValueError):token_windows(list(range(10)),5,5)
        with self.assertRaises(ValueError):token_windows(list(range(100)),5,0,max_chunks=3)
    def test_v2_dataset_provenance_and_split_separation(self):
        manifest=json.loads((DIR/"manifest.json").read_text())
        keys=set()
        for split in ("train","validation","holdout"):
            p=DIR/f"{split}.jsonl";rows=read_records(p)
            self.assertEqual(len(rows),manifest["splits"][split]["records"])
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),manifest["splits"][split]["sha256"])
            new={norm(r["user"]) for r in rows}
            self.assertEqual(len(new),len(rows))
            self.assertFalse(keys & new)
            keys |= new
        old={norm(r["user"]) for filename in ("test.jsonl","golden.jsonl") for r in read_records(DATA/filename)}
        self.assertFalse(keys & old)
        self.assertGreaterEqual(manifest["splits"]["train"]["records"],172)
