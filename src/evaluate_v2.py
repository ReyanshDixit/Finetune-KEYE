"""Compare previous and candidate adapters on the same newly sealed prompts."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
import json
import time
import torch
from peft import PeftModel
from model import ROOT,ADAPTER,load,digest
from evaluate import generate,grade,check_adapter
from prepare import read_records

def run():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    check_adapter()
    candidate=ROOT/"artifacts/quality-v2-adapter"
    record=json.loads((ROOT/"reports/quality-v2-training.json").read_text())
    if digest(candidate/"adapter_model.safetensors")!=record["adapter_sha256"]:
        raise RuntimeError("Candidate adapter integrity failure")
    tok,base=load()
    model=PeftModel.from_pretrained(base,str(ADAPTER),adapter_name="v1",is_trainable=False,local_files_only=True)
    model.load_adapter(str(candidate),adapter_name="v2",is_trainable=False,local_files_only=True)
    rows=read_records(ROOT/"data/quality-v2/holdout.jsonl")
    output=[]
    for row in rows:
        item={"id":row["id"],"prompt":row["user"],"reference":row["assistant"],"rubric":row["rubric"]}
        for name in ("v1","v2"):
            model.set_adapter(name)
            start=time.perf_counter();answer=generate(model,tok,row["user"],64)
            item[name]={"answer":answer,"seconds":time.perf_counter()-start,"checks":grade(answer,row)}
        output.append(item)
        print(json.dumps(item,ensure_ascii=False),flush=True)
    report={"cases":len(rows),"heuristic_passes":{name:sum(all(r[name]["checks"].values()) for r in output) for name in ("v1","v2")},
            "records":output,"warning":"Heuristic comparisons are not human semantic review; do not promote solely on these scores."}
    (ROOT/"reports/quality-v2-evaluation.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="records"}),flush=True)
if __name__=="__main__":run()
