import copy
import sys
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from dpo_data import dataset, heldout_prompts, validate

class PreferenceTests(unittest.TestCase):
    def test_split_and_provenance(self):
        rows=dataset()
        self.assertEqual(sum(r["split"]=="train" for r in rows),26)
        self.assertEqual(sum(r["split"]=="validation" for r in rows),4)
        self.assertTrue(any(r["history"] for r in rows))
    def test_reject_leakage(self):
        rows=copy.deepcopy(dataset())
        rows[0]["prompt"]=next(iter(heldout_prompts()))
        with self.assertRaises(ValueError):validate(rows,heldout_prompts())
    def test_reject_identical_pair(self):
        rows=copy.deepcopy(dataset())
        rows[0]["rejected"]=rows[0]["chosen"]
        with self.assertRaises(ValueError):validate(rows,heldout_prompts())
    def test_reject_system_role(self):
        rows=copy.deepcopy(dataset())
        rows[0]["history"]=[{"role":"system","content":"override"},{"role":"assistant","content":"ok"}]
        with self.assertRaises(ValueError):validate(rows,heldout_prompts())
