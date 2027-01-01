import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import keye_v3 as v3
from conversation_data import select_v3


class Dataset(unittest.TestCase):
    def test_arithmetic_verification(self):
        row = {"question": "A\u2028test", "answer": "<<1.2*5=6>> and <<(6+2)/2=4>> #### 4"}
        result = v3.arithmetic(row)
        self.assertEqual(result["messages"][0]["content"], "A test")
        self.assertEqual(result["messages"][1]["content"], "1.2*5 = 6\n(6+2)/2 = 4")
        for wrong in ["<<3*2=7>> <<6+2=8>> #### 8", "<<1+2=3>> <<6+2=8>> #### 7"]:
            with self.assertRaises(ValueError):
                v3.arithmetic({**row, "answer": wrong})
        for bad in ["exec(1)", "2**10", "2//3", "(4, 5)", "1e4", "3" * 100]:
            with self.assertRaises(ValueError):
                v3.calculate(bad)
        with self.assertRaisesRegex(ValueError, "Unverified"):
            v3.build(b"unknown input")

    def test_groups_prompts_and_provenance(self):
        m = json.loads((v3.HERE / "manifest.json").read_bytes())["public"]
        for filename, key in [("seed.jsonl", "seed_sha256"), ("sources.json", "sources_sha256")]:
            self.assertEqual(v3.digest((v3.HERE / filename).read_bytes()), m[key])
        index = v3.PromptIndex()
        v3.reserve(index, None)
        seen = set()
        for line in (v3.HERE / "seed.jsonl").read_bytes().splitlines():
            row = json.loads(line)
            self.assertNotIn(row["group_id"], seen)
            seen.add(row["group_id"])
            for msg in v3.check_row(row)[::2]:
                self.assertFalse(index.contains(msg["content"]))
                index.add(msg["content"])
        index.add("Our team bought 100 tickets at 30 dollars each")
        self.assertTrue(index.contains("Our team bought 150 tickets at 12 dollars each"))
        self.assertEqual(v3.digest(v3.v3_prompt().encode()), m["system_prompt_migration"]["system_prompt_sha256"])

    def test_versioned_roles(self):
        row = json.loads((v3.HERE / "seed.jsonl").read_bytes().splitlines()[0])
        row["messages"].insert(0, {"role": "system", "content": v3.v3_prompt()})
        with self.assertRaises(ValueError):
            v3.check_row(row)
        row["prompt_version"] = v3.V3_VERSION
        self.assertEqual(len(v3.check_row(row)), 4)
        row["messages"][0]["content"] = "different"
        with self.assertRaises(ValueError):
            v3.check_row(row)

    def test_capped_math_reserves_curated(self):
        accepted = []
        for n in range(50):
            source, category = ((v3.GSM, "arithmetic") if n < 25 else
                                ("CohereLabs/aya_dataset train", "aya_instruction") if n < 49 else
                                ("keye-original/v3", "memory"))
            accepted.append((dict(group_id=str(n), source=source, category=category, language="en",
                                  messages=[dict(role="user", content=str(n)), dict(role="assistant", content="ok")]), n))
        sample = select_v3(accepted, 16, 42, None)
        self.assertIn(49, [n for _, n in sample])
        self.assertEqual(sum(n < 25 for _, n in sample), 2)
        self.assertEqual(sample, select_v3(accepted, 16, 42, None))
