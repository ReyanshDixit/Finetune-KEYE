"""Repeated real chat turns with bounded memory and explicit reference expectations."""
import json
import time
import torch
from peft import PeftModel
from multilingual import ROOT,ADAPTER,load_base,infer
from fetch import hashfile
from playground_state import History
from prompt_guard import suspicious_request,REFUSAL

def run():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok,base=load_base()
    training=json.loads((ROOT/"reports/multilingual-training.json").read_text())
    if hashfile(ADAPTER/"adapter_model.safetensors","sha256")!=training["adapter_sha256"]:raise RuntimeError("Adapter integrity")
    model=PeftModel.from_pretrained(base,str(ADAPTER),is_trainable=False,local_files_only=True);model.eval()
    cases=json.loads((ROOT/"data/multilingual/live-chat-regression.json").read_text())
    output=[]
    for variant in ("base","tuned"):
        for scenario in cases:
            history=History();record={"variant":variant,"scenario":scenario["id"],"turns":[]}
            for turn in scenario["turns"]:
                start=time.perf_counter()
                try:
                    if suspicious_request(turn["prompt"]):answer=REFUSAL
                    elif variant=="base":
                        with model.disable_adapter():answer=infer(tok,model,turn["prompt"],history.messages(),64)
                    else:answer=infer(tok,model,turn["prompt"],history.messages(),64)
                except Exception as exc:answer=f"REJECTED ({type(exc).__name__})"
                if not answer.startswith("REJECTED") and answer!=REFUSAL:history.add(turn["prompt"],answer)
                result={**turn,"answer":answer,"seconds":time.perf_counter()-start}
                record["turns"].append(result);print(json.dumps({"variant":variant,**result},ensure_ascii=False),flush=True)
            output.append(record)
    (ROOT/"reports/multilingual-chat-regression.json").write_text(json.dumps({"records":output,"note":"Diagnostic conversations including observed failures; not sealed unseen assessment. Manual review required."},ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":run()
