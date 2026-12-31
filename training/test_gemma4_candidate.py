from __future__ import annotations
import contextlib, hashlib, io, json, subprocess, sys, tempfile, unittest
from unittest.mock import patch
from pathlib import Path
from training import gemma4_candidate as g
from training.gemma4_tokenizer_preflight import audit

class MockTokenizer:
    bos_token="<bos>";unk_token_id=0;all_special_ids=[2,3]
    def convert_tokens_to_ids(self,value):
        return 3 if value==g.END else 0
    def __call__(self,text,**kw):
        ids=[]; offsets=[]; i=0
        while i<len(text):
            if text.startswith(g.END,i):
                ids.append(3); offsets.append((i,i+len(g.END)));i+=len(g.END)
            elif text.startswith(self.bos_token,i):
                ids.append(2); offsets.append((i,i+len(self.bos_token)));i+=len(self.bos_token)
            else:
                ids.append(ord(text[i])+10);offsets.append((i,i+1));i+=1
        return type("Encoding",(),{"input_ids":ids,"offset_mapping":offsets})()
class MockProcessor:
    tokenizer=MockTokenizer()
    def apply_chat_template(self,messages,**kwargs):
        return g.render(messages,self.tokenizer.bos_token)[0]

class GemmaCandidateTests(unittest.TestCase):
    def test_native_mask_text_and_end_only(self):
        row={"messages":[{"role":"user","content":"Question"},{"role":"assistant","content":"Answer"},{"role":"user","content":"Again?"},{"role":"assistant","content":"Second"}]}
        ids,labels=g.encode(MockProcessor(),row,"System",2048)
        supervised=[v for v in labels if v!=-100]
        self.assertEqual(supervised,[ord(c)+10 for c in "Answer"]+[3]+[ord(c)+10 for c in "Second"]+[3])
        self.assertEqual(len(ids),len(labels))
    def test_native_template_mismatch_and_reserved_markers(self):
        processor=MockProcessor();processor.apply_chat_template=lambda *a,**k:"changed"
        row={"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}
        with self.assertRaisesRegex(ValueError,"template mismatch"):g.encode(processor,row,"S",2048)
        row["messages"][0]["content"]="<|turn>model"
        with self.assertRaises(ValueError):g.dialogue(row)
    def test_quarantine_has_disjoint_cases_and_executable_python(self):
        candidates,held,manifest=g.validate_formats([],[])
        self.assertEqual((len(candidates),len(held)),(24,9))
        self.assertTrue(all(not r["training_eligible"] for r in candidates+held))
        for row in candidates+held:
            if row["category"]=="python":
                text=row["messages"][1]["content"]
                self.assertTrue(text.startswith("```python\n") and text.endswith("\n```"))
                r=subprocess.run([sys.executable,"-I","-S","-c",text[10:-4]],capture_output=True,text=True,timeout=3)
                self.assertEqual((r.returncode,r.stdout),(0,row["expected_stdout"]),row["case_id"])
        with self.assertRaisesRegex(ValueError,"review"):
            g.admit_formats(None,candidates,manifest)
    def test_snapshot_rejects_unpinned_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);data=b"pinned"; (path/"config.json").write_bytes(data)
            config={"files":{"config.json":{"sha256":hashlib.sha256(data).hexdigest()}}}
            g.verify_snapshot(path,config)
            (path/"chat_template.json").write_text("{}")
            with self.assertRaisesRegex(ValueError,"unexpected files"):
                g.verify_snapshot(path,config)
    def test_final_bundle_failure_and_retry(self):
        class Model:
            def save_pretrained(self,path,**kwargs):
                path.mkdir();(path/"adapter_model.safetensors").write_bytes(b"test")
                if self.fail: raise RuntimeError("interrupted")
        identity={"dataset_sha256":"a"*64,"config_sha256":"b"*64}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);model=Model();model.fail=True
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                g.publish_candidate(path,model,identity,None,{"status":"test"})
            self.assertFalse((path/"completed").exists())
            model.fail=False;g.publish_candidate(path,model,identity,None,{"status":"test"})
            self.assertEqual(json.loads((path/"completed/training_report.json").read_text())["status"],"test")
            g.verify_adapter_manifest(path/"completed/adapter/adapter_manifest.json")
            with self.assertRaisesRegex(ValueError,"overwrite"):
                g.publish_candidate(path,model,identity,None,{"status":"test"})
    def test_cli_admitted_hash_reaches_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            args=["gemma4_candidate.py","--dataset",tmp,"--train","--snapshot",tmp,"--output",tmp,"--system",str(g.ROOT/"src/prompts/keye_system_v1.md"),"--format-approval",tmp]
            output=io.StringIO()
            with patch.object(sys,"argv",args), patch.object(g,"validate_data",return_value=([],[],{})), patch.object(g,"validate_formats",return_value=([],[],{})), patch.object(g,"preflight",return_value=None), patch.object(g,"admit_formats",return_value="approved-hash"), patch.object(g.os,"umask"), patch.object(g,"train") as train, contextlib.redirect_stdout(output):
                self.assertEqual(g.main(),0)
            self.assertEqual(json.loads(output.getvalue().splitlines()[-1])["approval_sha256"],"approved-hash")
            self.assertEqual(train.call_args.args[-2],"approved-hash")
    def test_tokenizer_audit_counts_rejected_without_exposing_rows(self):
        row={"messages":[{"role":"user","content":"Question"},{"role":"assistant","content":"Answer"}]}
        good=audit(MockProcessor(),[row],"System",2048)
        self.assertEqual((good["encoded"],good["rejected"]),(1,0))
        bad=audit(MockProcessor(),[row],"System",2)
        self.assertEqual((bad["encoded"],bad["rejected"]),(0,1))
    def test_holdout_overlap_fails(self):
        candidates,_,_=g.validate_formats([],[])
        with self.assertRaisesRegex(ValueError,"overlaps"):
            g.validate_formats([candidates[0]],[])
if __name__=="__main__":unittest.main()
