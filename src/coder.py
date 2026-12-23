"""Separate small coding model: SFT, connected draft-review-revise generation, and test feedback."""
import argparse
import json
import math
import os
import random
import time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"]="1"
os.environ["TRANSFORMERS_OFFLINE"]="1"
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from fetch import hashfile
from fetch_coder import BASE, BASE_ID, REVISION, WEIGHT_SHA256, FILES
from coding_data import readfile
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/coding"
ADAPTER=ROOT/"artifacts/coder-adapter"
SYSTEM="You are a careful software engineer. Follow the task exactly. Write complete, secure code, critique concrete defects, revise consistently with the specification, and never claim tests passed unless actual execution evidence is provided. Ask essential questions only."
MAX_SEQ=768

def chat(user,answer=None):
    items=[{"role":"system","content":SYSTEM},{"role":"user","content":user}]
    if answer is not None:
        items.append({"role":"assistant","content":answer})
    return items

def load_coder():
    report=json.loads((ROOT/"reports/coder-base-model.json").read_text())
    if report["repo_id"]!=BASE_ID or report["revision"]!=REVISION or set(report["files"])!=set(FILES) or report["files"]["model.safetensors"]["sha256"]!=WEIGHT_SHA256:
        raise RuntimeError("Unexpected coding base snapshot")
    for name in FILES:
        p=BASE/name
        if not p.is_file() or hashfile(p,"sha256")!=report["files"][name]["sha256"]:
            raise RuntimeError(f"Coder base checksum mismatch: {name}")
    tok=AutoTokenizer.from_pretrained(str(BASE),trust_remote_code=False,local_files_only=True)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(str(BASE),trust_remote_code=False,local_files_only=True,use_safetensors=True,dtype="float32")
    return tok,model

def encode(tok,row):
    prefix=tok.apply_chat_template(chat(row["user"]),tokenize=False,add_generation_prompt=True)
    full=tok.apply_chat_template(chat(row["user"],row["assistant"]),tokenize=False,add_generation_prompt=False)
    p=tok(prefix,add_special_tokens=False).input_ids
    ids=tok(full,add_special_tokens=False).input_ids
    if ids[:len(p)]!=p or len(ids)<=len(p):
        raise ValueError("Assistant token boundary mismatch")
    if len(ids)>MAX_SEQ:
        raise ValueError(f"Sequence exceeds budget: {row['group']} {row['stage']}")
    inp=torch.tensor([ids])
    labels=torch.tensor([[-100]*len(p)+ids[len(p):]])
    return {"input_ids":inp,"attention_mask":torch.ones_like(inp),"labels":labels}

@torch.inference_mode()
def validate(model,tok,rows):
    model.eval()
    total=tokens=0
    for row in rows:
        batch=encode(tok,row)
        n=int((batch["labels"]!=-100).sum())
        total+=model(**batch,use_cache=False).loss.item()*n
        tokens+=n
    return total/tokens

def train(epochs):
    random.seed(42); torch.manual_seed(42)
    tok,base=load_coder()
    model=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=.05,target_modules=["q_proj","v_proj","o_proj"],bias="none"))
    model.config.use_cache=False
    params=[p for p in model.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=2e-4,weight_decay=.01)
    tr=readfile(DATA/"train.jsonl");val=readfile(DATA/"validation.jsonl")
    for row in tr+val: encode(tok,row)
    baseline=validate(model,tok,val)
    print(f"Coder baseline validation loss={baseline:.4f}; training records={len(tr)}",flush=True)
    clock=time.monotonic();hist=[]
    for epoch in range(epochs):
        random.shuffle(tr);model.train()
        for row in tr:
            optimizer.zero_grad(set_to_none=True)
            loss=model(**encode(tok,row),use_cache=False).loss
            if not math.isfinite(loss.item()):
                raise RuntimeError("Nonfinite coding loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step();hist.append(loss.item())
            if len(hist)==1 or len(hist)%10==0: print(f"coder epoch={epoch+1} step={len(hist)} loss={loss.item():.4f}",flush=True)
    after=validate(model,tok,val)
    ADAPTER.mkdir(parents=True,exist_ok=True)
    model.peft_config["default"].base_model_name_or_path=BASE_ID
    model.peft_config["default"].revision=REVISION
    model.save_pretrained(str(ADAPTER),safe_serialization=True)
    path=ADAPTER/"adapter_model.safetensors"
    report={"base":BASE_ID,"revision":REVISION,"epochs":epochs,"steps":len(hist),"training_records":len(tr),
            "validation_records":len(val),"validation_loss_before":baseline,"validation_loss_after":after,
            "elapsed_seconds":time.monotonic()-clock,"training_loss":hist,"adapter_sha256":hashfile(path,"sha256"),
            "adapter_bytes":path.stat().st_size,"trainable_parameters":sum(p.numel() for p in params),
            "data_manifest_sha256":hashfile(DATA/"manifest.json","sha256"),"seed":42}
    (ROOT/"reports/coder-training.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="training_loss"},indent=2),flush=True)

@torch.inference_mode()
def generate(model,tok,prompt,maximum):
    model.eval()
    rendered=tok.apply_chat_template(chat(prompt),tokenize=False,add_generation_prompt=True)
    inputs=tok(rendered,return_tensors="pt",add_special_tokens=False)
    if inputs.input_ids.shape[1]>1024:
        raise ValueError("Coding prompt exceeds bounded context")
    start=time.perf_counter()
    out=model.generate(**inputs,do_sample=False,max_new_tokens=maximum,pad_token_id=tok.pad_token_id,use_cache=True,max_time=45.)
    return {"content":tok.decode(out[0,inputs.input_ids.shape[1]:],skip_special_tokens=True).strip(),
            "generated_tokens":int(out.shape[1]-inputs.input_ids.shape[1]),"seconds":time.perf_counter()-start}

def load_adapter():
    t,base=load_coder()
    report=json.loads((ROOT/"reports/coder-training.json").read_text())
    if hashfile(ADAPTER/"adapter_model.safetensors","sha256")!=report["adapter_sha256"]:
        raise RuntimeError("Coding adapter checksum mismatch")
    return t,PeftModel.from_pretrained(base,str(ADAPTER),is_trainable=False,local_files_only=True)

def workflow(model,tok,task,language,full=True):
    write=f"Write {language} code for this task. Return only a fenced code block. Task: {task}"
    draft=generate(model,tok,write,160)
    result={"draft":draft}
    if full:
        review=generate(model,tok,f"Review this {language} draft against the task. Identify concrete defects, do not claim execution. Task: {task}\nDraft:\n{draft['content']}",96)
        revised=generate(model,tok,f"Revise this {language} code using the review. Preserve the task requirements and return only a fenced code block. Task: {task}\nDraft:\n{draft['content']}\nReview:\n{review['content']}",160)
        result.update({"review":review,"revised":revised})
    return result

def evaluate():
    tok,model=load_adapter()
    groups=[g for g in readfile(DATA/"scenarios.jsonl") if g["split"]=="test"]
    results=[]
    start=time.monotonic()
    for g in groups:
        record={"id":g["id"],"language":g["language"],"task":g["task"],"reference":g["solution"]}
        full=g["language"]=="python"
        with model.disable_adapter():
            record["base"]=workflow(model,tok,g["task"],g["language"],full)
        record["tuned"]=workflow(model,tok,g["task"],g["language"],full)
        results.append(record)
        print(json.dumps(record,ensure_ascii=False),flush=True)
    (ROOT/"reports/coder-generations.json").write_text(json.dumps({"records":results,"seconds":time.monotonic()-start,"note":"Python groups use self-review/revise; other languages are sampled for generation and human review only."},indent=2)+"\n")

def repair():
    tok,model=load_adapter()
    report=json.loads((ROOT/"reports/coder-functional.json").read_text())
    generated=json.loads((ROOT/"reports/coder-generations.json").read_text())["records"]
    records=[]
    for item in report["records"]:
        if item["variant"]!="tuned" or item["stage"]!="revised" or item["verdict"]["status"]=="pass":
            continue
        row=next(x for x in generated if x["id"]==item["id"])
        prior=row["tuned"]
        prompt=f"Repair the Python code for this task. Independent sandbox evaluation of the earlier revision returned {item['verdict']['status']}. Return only a corrected fenced code block. Task: {row['task']}\nEarlier revised code:\n{prior['revised']['content']}\nReview:\n{prior['review']['content']}"
        fixed=generate(model,tok,prompt,160)
        records.append({"id":item["id"],"previous_verdict":item["verdict"],"repair":fixed})
        print(json.dumps(records[-1]),flush=True)
    (ROOT/"reports/coder-test-guided-repair.json").write_text(json.dumps({"records":records},indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("train","evaluate","repair","workflow"))
    p.add_argument("--epochs",type=int,default=1,choices=(1,2,3))
    p.add_argument("--language",default="python")
    p.add_argument("--task")
    a=p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if a.mode=="train":train(a.epochs)
    elif a.mode=="evaluate":evaluate()
    elif a.mode=="repair":repair()
    else:
        if not a.task:p.error("--task required")
        tok,model=load_adapter()
        print(json.dumps(workflow(model,tok,a.task,a.language),indent=2))
