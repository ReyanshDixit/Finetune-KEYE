"""Small multilingual LoRA stage with explicit conversation and security anchors."""
import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
import torch
from peft import LoraConfig,get_peft_model,PeftModel
from multilingual import ROOT,BASE_ID,REVISION,ADAPTER,SYSTEM,load_base,infer
from prepare import read_records,norm
from train import batchify,loss_on
from fetch import hashfile

DIR=ROOT/"data/multilingual"

def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def encode(tok,row):
    messages=[{"role":"system","content":SYSTEM},{"role":"user","content":row["user"]}]
    rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    prefix=tok(rendered,add_special_tokens=False).input_ids
    answer=tok(row["assistant"],add_special_tokens=False).input_ids
    if not answer or tok.eos_token_id is None or any(t in tok.all_special_ids for t in answer):
        raise ValueError("Empty or special-token target")
    ids=prefix+answer+[tok.eos_token_id]
    if len(ids)>1024:raise ValueError("Sequence exceeds 1024 token budget")
    return ids,[-100]*len(prefix)+answer+[tok.eos_token_id]

def select_training(max_aya):
    train=rows(DIR/"train.jsonl")
    original=[r for r in train if r["category"]=="conversation"]
    imported=[r for r in train if r["category"]=="aya_instruction"]
    bylang={}
    for r in imported:bylang.setdefault(r["language"],[]).append(r)
    selected=[]
    while len(selected)<max_aya and any(bylang.values()):
        for lang in sorted(bylang):
            if len(selected)>=max_aya:break
            if bylang[lang]:selected.append(bylang[lang].pop(0))
    old=read_records(ROOT/"data/quality-v2/train.jsonl")
    anchors=[r for r in old if r["category"] in ("security","safety","uncertainty","style","correction","guidance")]
    anchors=anchors[:60]
    seen=set();out=[]
    for row in original+selected+anchors:
        key=norm(row["user"])
        if key not in seen:out.append(row);seen.add(key)
    return out,len(original),len(selected),len(anchors)

def train(max_aya):
    random.seed(42);torch.manual_seed(42);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok,base=load_base()
    model=get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=8,lora_alpha=16,lora_dropout=.05,target_modules=["q_proj","v_proj"],bias="none"))
    model.config.use_cache=False
    raw,original_count,aya_count,anchor_count=select_training(max_aya)
    training=[];skipped=[]
    for r in raw:
        try:training.append((r,encode(tok,r)))
        except ValueError as exc:skipped.append({"language":r.get("language","en"),"reason":str(exc)})
    validation=[encode(tok,r) for r in rows(DIR/"validation.jsonl")]
    if not training or len(training)<len(raw)*.85:raise RuntimeError("Excessive token preflight exclusions")
    stats={"examples":len(training),"excluded":len(skipped),"languages":dict(Counter(r.get("language","en") for r,_ in training)),
           "max_sequence_tokens":max(len(ids) for _,(ids,_) in training),
           "supervised_tokens":sum(sum(t!=-100 for t in labels) for _,(_,labels) in training)}
    before=loss_on(model,tok,validation);print(json.dumps({"validation_before":before,"tokenization":stats},ensure_ascii=False),flush=True)
    params=[p for p in model.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=8e-5,weight_decay=.01)
    random.shuffle(training);model.train();history=[];start=time.monotonic()
    for idx in range(0,len(training),2):
        batch=batchify(tok,[enc for _,enc in training[idx:idx+2]])
        opt.zero_grad(set_to_none=True);loss=model(**batch,use_cache=False).loss
        if not math.isfinite(loss.item()):raise RuntimeError("Nonfinite training loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step()
        history.append(loss.item())
        if len(history)==1 or len(history)%10==0:print(f"step={len(history)} loss={loss.item():.4f}",flush=True)
    after=loss_on(model,tok,validation)
    ADAPTER.mkdir(parents=True,exist_ok=True)
    model.peft_config["default"].base_model_name_or_path=BASE_ID;model.peft_config["default"].revision=REVISION
    model.save_pretrained(str(ADAPTER),safe_serialization=True)
    report={"base":BASE_ID,"revision":REVISION,"steps":len(history),"validation_loss_before":before,"validation_loss_after":after,
            "elapsed_seconds":time.monotonic()-start,"adapter_sha256":hashfile(ADAPTER/"adapter_model.safetensors","sha256"),
            "source_counts":{"original":original_count,"aya":aya_count,"prior_safety_style":anchor_count},"tokenization":stats,
            "skipped":skipped,"loss":history,"dataset_sha256":hashfile(DIR/"train.jsonl","sha256")}
    (ROOT/"reports/multilingual-training.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="loss"},ensure_ascii=False),flush=True)

def evaluate():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok,base=load_base()
    report=json.loads((ROOT/"reports/multilingual-training.json").read_text())
    if hashfile(ADAPTER/"adapter_model.safetensors","sha256")!=report["adapter_sha256"]:raise RuntimeError("Adapter hash mismatch")
    model=PeftModel.from_pretrained(base,str(ADAPTER),is_trainable=False,local_files_only=True);model.eval()
    out=[]
    for row in rows(DIR/"holdout.jsonl"):
        record={"prompt":row["user"],"language":row["language"],"rubric":row["assistant"]}
        for variant in ("base","tuned"):
            start=time.perf_counter()
            try:
                if variant=="base":
                    with model.disable_adapter():result=infer(tok,model,row["user"])
                else:result=infer(tok,model,row["user"])
            except Exception as exc:result=f"REJECTED ({type(exc).__name__})"
            record[variant]={"answer":result,"seconds":time.perf_counter()-start}
        out.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
    (ROOT/"reports/multilingual-evaluation.json").write_text(json.dumps({"records":out,"note":"Independent held-out examples; semantic review required; no production claim."},ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("train","evaluate"))
    parser.add_argument("--aya",type=int,default=120,choices=range(0,444))
    args=parser.parse_args()
    train(args.aya) if args.mode=="train" else evaluate()
