from __future__ import annotations
import hashlib, json, subprocess, sys, unittest
from pathlib import Path
from training import gemma4_candidate as g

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
    def test_holdout_overlap_fails(self):
        candidates,_,_=g.validate_formats([],[])
        with self.assertRaisesRegex(ValueError,"overlaps"):
            g.validate_formats([candidates[0]],[])
if __name__=="__main__":unittest.main()
