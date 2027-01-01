import hashlib
import json
import tempfile
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from prompt_system import SYSTEM_PROMPT
from merge_technical_dataset import (merge, materialize_technical, MARKER_GROUP, MARKER_OLD,
                                      MARKER_SAFE, ROLE)
from conversation_data import (sha256, read_splits, require_current_system_snapshot, configured_weights,
                          select_training, IMPORT_SOURCES, trainer_batch)

def row(group, question, answer, category="context", source="synthetic", language="en"):
    return {"group_id":group,"language":language,"category":category,"source":source,
            "messages":[dict(ROLE),{"role":"user","content":question},{"role":"assistant","content":answer}]}

def research(group, question, answer, doc):
    source="https://example.org/"+doc
    r=row(group,question,answer,"technical_qa",source)
    r.update(training_eligible=False,provenance={"source":doc,"source_url":source,"license":"Apache-2.0",
         "evidence":answer,"evidence_sha256":hashlib.sha256(answer.encode()).hexdigest()})
    return r

class MergeTests(unittest.TestCase):
    def test_marker_safe_explicit_rewrite_and_role_boundaries(self):
        r=research(MARKER_GROUP,"What does the generation prompt do?",MARKER_OLD,"doc1")
        clean, provenance=materialize_technical(r)
        self.assertEqual(clean["messages"][-1]["content"],MARKER_SAFE)
        self.assertEqual(provenance["original_messages"][-1]["content"],MARKER_OLD)
        self.assertIsNotNone(provenance["transformation"])
        r["group_id"]="arbitrary"
        with self.assertRaisesRegex(ValueError,"reserved role marker"):
            materialize_technical(r)
    def test_weighted_selection_preserves_curated_and_coverage(self):
        items=[(row("tech","Technical question","Technical answer","technical_qa"),None)]
        for source in IMPORT_SOURCES:
            for i in range(30):
                items.append((row(f"{source}-{i}",f"{source} q {i}",f"{source} a {i}",
                     source,IMPORT_SOURCES[source]),None))
        weights={"aya_instruction":1,"oasst1_dialogue":2,"oasst2_dialogue":2}
        selected=select_training(items,21,42,weights)
        self.assertEqual(selected,select_training(items,21,42,weights))
        self.assertEqual(len({x["group_id"] for x,_ in selected}),21)
        self.assertIn(items[0],selected)
        counts={k:sum(r["category"]==k for r,_ in selected) for k in weights}
        self.assertGreater(counts["oasst1_dialogue"],counts["aya_instruction"])
        self.assertGreater(counts["oasst2_dialogue"],counts["aya_instruction"])
        with self.assertRaises(ValueError):select_training(items,21,42,{"aya_instruction":1})
    def test_trainer_batch(self):
        try:import torch
        except ImportError:self.skipTest("CPU torch optional in lightweight CI")
        batch=trainer_batch(([4,5,6],[-100,5,6]),"cpu")
        self.assertEqual(list(batch["input_ids"].shape),[1,3])
        self.assertEqual(batch["labels"].tolist(),[[-100,5,6]])
        with self.assertRaises(ValueError):trainer_batch(([4,5],[-100,6]),"cpu")

    def fixture(self, root):
        try:import pyarrow as pa;import pyarrow.parquet as pq
        except ImportError:self.skipTest("Install pyarrow==21.0.0")
        baseline=root/"baseline";technical=root/"tech";baseline.mkdir();technical.mkdir()
        cfg= json.loads((Path(__file__).resolve().parents[1]/"config/conversation-sampling.json").read_text())
        m={};t={"prompt_sha256":cfg["system_prompt_sha256"],"status":"reviewed_candidate_not_training_approved","splits":{}}
        for i,split in enumerate(("train","validation","holdout")):
            content=json.dumps(row(str(i),"Original question "+str(i),"Original answer "+str(i)),ensure_ascii=False)
            p=baseline/(split+".jsonl");p.write_text(content+"\n")
            pq.write_table(pa.table({"record_json":[content]}),p.with_suffix(".parquet"))
            m[split]={"records":1,"sha256":sha256(p),"parquet_sha256":sha256(p.with_suffix(".parquet"))}
        m["system_prompt_migration"]={"version":cfg["system_prompt_version"],"system_prompt_sha256":cfg["system_prompt_sha256"],"records":3}
        (baseline/"manifest.json").write_text(json.dumps(m))
        for i,split in enumerate(("train","validation")):
            p=technical/(split+".jsonl");p.write_text(json.dumps(research("tech"+str(i),"New question "+str(i),"New answer "+str(i),"doc"+str(i)))+"\n")
            t["splits"][split]={"rows":1,"sha256":sha256(p)}
        (technical/"manifest.json").write_text(json.dumps(t))
        cfg.update(baseline_manifest_sha256=sha256(baseline/"manifest.json"),technical_manifest_sha256=sha256(technical/"manifest.json"))
        config=root/"config.json";config.write_text(json.dumps(cfg))
        return baseline,technical,config
    def test_merge_preserves_parent_and_validation_alias(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);baseline,tech,config=self.fixture(root)
            out=root/"merged";result=merge(baseline,tech,out,config)
            self.assertEqual(result["splits"],{"train":2,"validation":2,"holdout":1})
            self.assertEqual((out/"holdout.jsonl").read_bytes(),(baseline/"holdout.jsonl").read_bytes())
            self.assertEqual((out/"holdout.parquet").read_bytes(),(baseline/"holdout.parquet").read_bytes())
            self.assertEqual((out/"val.jsonl").read_bytes(),(out/"validation.jsonl").read_bytes())
            rows,_=read_splits(out);require_current_system_snapshot(out,rows)
            self.assertEqual(configured_weights(out,config)["oasst2_dialogue"],2)
            self.assertTrue((out/"train.jsonl").read_bytes().startswith((baseline/"train.jsonl").read_bytes()))
            with self.assertRaises(FileExistsError):merge(baseline,tech,out,config)
            (out/"val.jsonl").write_text("wrong")
            with self.assertRaisesRegex(ValueError,"Validation alias"):configured_weights(out,config)
    def test_reject_tampered_source(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);baseline,tech,config=self.fixture(root)
            (tech/"train.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError,"Technical split hash mismatch"):
                merge(baseline,tech,root/"merged",config)
            self.assertFalse((root/"merged").exists())
if __name__=="__main__":unittest.main()
