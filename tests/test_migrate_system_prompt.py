import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import migrate_system_prompt as m
from snapshot_prompt import SYSTEM_PROMPT as SNAPSHOT_PROMPT
from prompt_system import SYSTEM_PROMPT, CODING_PROMPT, build_messages
from ollama_runtime import bounded_messages
from rey_beta import SKILL_NAMES, messages as beta_messages
from train_qwen3_4b import check_row, multi_turn, require_current_system_snapshot, read_splits
from expand_dataset import SYSTEM as EXPANSION_SYSTEM
from qwen3_capacity import SYSTEM as QWEN_SYSTEM, api
from production_dialogue_eval import SYSTEM as EVAL_SYSTEM

EXPECTED_HASH="5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a"


class MigrationTests(unittest.TestCase):
    def test_exact_bytes_all_role_builders(self):
        self.assertEqual(hashlib.sha256(SNAPSHOT_PROMPT.encode("utf-8")).hexdigest(),EXPECTED_HASH)
        self.assertEqual(len(SNAPSHOT_PROMPT.encode("utf-8")),1636)
        self.assertEqual(EXPANSION_SYSTEM, SNAPSHOT_PROMPT)
        self.assertEqual(m.ROLE, {"role": "system", "content": SNAPSHOT_PROMPT})
        runtime_role = {"role": "system", "content": SYSTEM_PROMPT}
        for prompt in (CODING_PROMPT,QWEN_SYSTEM,EVAL_SYSTEM):
            self.assertEqual(prompt,SYSTEM_PROMPT)
        for coding in (False,True):
            self.assertEqual(build_messages("hi",coding=coding)[0],runtime_role)
        for skill in SKILL_NAMES:
            self.assertEqual(beta_messages("hi",skill=skill)[0],runtime_role)
            self.assertEqual(bounded_messages("hi",[],beta=True,skill=skill)[0][0],runtime_role)
        with self.assertRaises(ValueError):
            api("/api/chat",{"messages":[{"role":"system","content":"wrong"}]})

    def test_replace_only_old_system_preserve_tool_trace_and_metadata(self):
        row={"group_id":"fixture","messages":[{"role":"system","content":"old"},
             {"role":"user","content":"Question"}, {"role":"tool_call","content":"{}"},
             {"role":"tool_response","content":"{}"}, {"role":"assistant","content":"Answer"}],
             "training_eligible":False}
        result=m.migrate_row(row)
        self.assertEqual(result["messages"][0],m.ROLE)
        self.assertEqual(result["messages"][1:],row["messages"][1:])
        self.assertEqual(result["training_eligible"],False)
        self.assertEqual(m.migrate_row(result),result)
        row["messages"].append({"role":"system","content":"wrong"})
        with self.assertRaises(ValueError):
            m.migrate_row(row)

    def test_flat_dpo_and_prompt_only(self):
        flat={"user":"Question","assistant":"Answer","source":"kept"}
        self.assertEqual(m.migrate_row(flat)["messages"][0],m.ROLE)
        self.assertEqual(m.migrate_row(flat)["source"],"kept")
        pref={"history":[],"prompt":"Question","chosen":"Yes.","rejected":"No."}
        result=m.migrate_row(pref)
        for key in ("chosen_messages","rejected_messages"):
            self.assertEqual(result[key][0],m.ROLE)
        self.assertEqual(result["rejected_messages"][-1]["content"],"No.")
        self.assertEqual(len(m.migrate_row({"prompt":"Question","expected":"blocked"})["messages"]),2)

    def test_typed_training_reader_requires_exact_explicit_role(self):
        row={"language":"en","category":"fixture","source":"fixture","group_id":"one",
             "messages":[m.ROLE,{"role":"user","content":"Question"},{"role":"assistant","content":"Answer"}]}
        self.assertEqual(len(check_row(row)),2)
        self.assertFalse(multi_turn(row))
        with self.assertRaises(ValueError):
            check_row({**row,"messages":[{"role":"system","content":"different"},*row["messages"][1:]]})

    @unittest.skipUnless(importlib.util.find_spec("pyarrow"),"install pyarrow for materialization")
    def test_versioned_snapshot_and_training_gate(self):
        with tempfile.TemporaryDirectory() as d:
            source=Path(d)/"source";source.mkdir();dest=Path(d)/"migrated"
            manifest={}
            for split in ("train","validation","holdout"):
                row={"language":"en","category":"fixture","source":"fixture","group_id":split,
                    "messages":[{"role":"user","content":split+" example"},{"role":"assistant","content":"Answer"}]}
                path=source/f"{split}.jsonl"
                path.write_text(json.dumps(row)+"\n")
                manifest[split]={"records":1,"sha256":m.sha(path)}
            (source/"manifest.json").write_text(json.dumps(manifest))
            result=m.migrate(source,dest,expected_manifest=m.sha(source/"manifest.json"))
            self.assertEqual(result["records"],3)
            self.assertEqual(result["system_roles"],3)
            self.assertEqual(result["system_prompt_sha256"],EXPECTED_HASH)
            for split in manifest:
                self.assertEqual(m.sha(source/f"{split}.jsonl"),manifest[split]["sha256"])
            data,_=read_splits(dest)
            require_current_system_snapshot(dest,data)
            raw,_=read_splits(source)
            with self.assertRaises(ValueError):
                require_current_system_snapshot(source,raw)
            with self.assertRaises(ValueError):
                m.migrate(source,dest)


if __name__=="__main__":
    unittest.main()
