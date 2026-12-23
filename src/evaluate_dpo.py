"""Evaluate fresh dialogues on the SFT and DPO adapters without sharing history."""
import json
import time
import torch
from peft import PeftModel
from multilingual import ROOT, ADAPTER, load_base, infer
from train_dpo import OUTPUT, REPORT
from fetch import hashfile
from playground_state import History
from dpo_data import dataset, normalize

def evaluate():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    report=json.loads(REPORT.read_text())
    for path, key in ((ADAPTER,"reference_sha256"),(OUTPUT,"adapter_sha256")):
        if hashfile(path/"adapter_model.safetensors","sha256")!=report[key]:
            raise RuntimeError("Adapter integrity mismatch")
    cases=json.loads((ROOT/"data/dpo/dialogue-holdout.json").read_text())
    trained={normalize(r["prompt"]) for r in dataset()}
    if any(normalize(t["prompt"]) in trained for c in cases for t in c["turns"]):
        raise RuntimeError("Preference/holdout overlap")
    tok,base=load_base()
    model=PeftModel.from_pretrained(base,str(ADAPTER),adapter_name="sft",local_files_only=True)
    model.load_adapter(str(OUTPUT),adapter_name="dpo",local_files_only=True)
    model.eval()
    results=[]
    for variant in ("sft","dpo"):
        model.set_adapter(variant)
        for case in cases:
            history=History()
            record={"variant":variant,"scenario":case["id"],"turns":[]}
            for turn in case["turns"]:
                start=time.perf_counter()
                try:
                    answer=infer(tok,model,turn["prompt"],history.messages(),64)
                    history.add(turn["prompt"],answer)
                except Exception as exc:
                    answer=f"REJECTED ({type(exc).__name__})"
                result={**turn,"answer":answer,"seconds":time.perf_counter()-start}
                record["turns"].append(result)
                print(json.dumps({"variant":variant,"scenario":case["id"],**result},ensure_ascii=False),flush=True)
            results.append(record)
    (ROOT/"reports/multilingual-dpo-dialogues.json").write_text(json.dumps({"records":results,"note":"Fresh dialogues; semantic review required. Not a production gate."},ensure_ascii=False,indent=2)+"\n")

if __name__=="__main__":evaluate()
