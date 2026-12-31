"""Local-only Gemma 4 candidate admission and text LoRA training. No deployment path."""
from __future__ import annotations
import argparse, hashlib, importlib, json, math, os, random, re, tempfile, time, unicodedata
from collections import Counter
from pathlib import Path
try:
    from .train_qwen3_4b_qlora import (sha256_file, set_deterministic_seed,
        checkpoint_metadata, save_checkpoint, resolve_resume_checkpoint, write_adapter_manifest, verify_adapter_manifest)
    from .loss_mask import labels_from_offsets
except ImportError:
    from train_qwen3_4b_qlora import (sha256_file, set_deterministic_seed,
        checkpoint_metadata, save_checkpoint, resolve_resume_checkpoint, write_adapter_manifest, verify_adapter_manifest)
    from loss_mask import labels_from_offsets
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "training/experiments/gemma4_e4b_candidate.json"
FORMAT_DIR = ROOT / "datasets/keye-gemma4-format-quarantine-v1"
PIN = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
MODEL = "google/gemma-4-E4B-it"
TURN = "<|turn>"
END = "<turn|>"
RESERVED = re.compile(r"<\|[^\n]*?|(?:turn|channel|tool_call|tool_response|tool)\|>|<bos>|<eos>")
TARGET = re.compile(r"(?:^|\.)language_model(?:\.[^.]+)*\.layers\.\d+\.self_attn\.(?:q_proj|k_proj|v_proj|o_proj)$")
def normalized(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())
def read_rows(path, count, digest, split):
    if sha256_file(path) != digest:
        raise ValueError(f"{split} checksum mismatch")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != count:
        raise ValueError(f"{split} row count mismatch")
    for row in rows:
        if row.get("split") != split:
            raise ValueError(f"unexpected {split} split label")
        dialogue(row)
    return rows
def dialogue(row):
    messages = row.get("messages")
    if not isinstance(messages,list) or not messages or len(messages)%2:
        raise ValueError("expected complete alternating text turns")
    for i,m in enumerate(messages):
        if not isinstance(m,dict) or m.get("role") != ("user" if i%2==0 else "assistant") or not isinstance(m.get("content"),str) or not m["content"].strip() or RESERVED.search(m["content"]):
            raise ValueError("invalid or reserved text turn")
    return [{"role":m["role"],"content":m["content"].strip()} for m in messages]
def validate_data(directory, config):
    d=config["dataset"]
    train=read_rows(directory/"train.jsonl",d["train_records"],d["train_sha256"],"train")
    holdout=read_rows(directory/"holdout.jsonl",d["holdout_records"],d["holdout_sha256"],"holdout")
    def keys(rows): return {normalized(m["content"]) for r in rows for m in dialogue(r)}
    if keys(train)&keys(holdout): raise ValueError("holdout overlap")
    train_hashes={r["content_hash"] for r in train}
    if len(train_hashes)!=len(train) or train_hashes&{r["content_hash"] for r in holdout}: raise ValueError("duplicate or held-out record hash")
    formats=Counter()
    for r in train:
        for m in dialogue(r):
            if m["role"]=="assistant":
                for k in ("keye-choice","keye-flow","python"):
                    formats[k]+=int(f"```{k}" in m["content"])
    return train,holdout,dict(formats)
def validate_formats(train,holdout):
    manifest=json.loads((FORMAT_DIR/"manifest.json").read_text())
    groups={}
    for name,split in (("candidates","quarantine"),("holdout","holdout")):
        meta=manifest["files"][name]
        groups[name]=read_rows(FORMAT_DIR/(name+".jsonl"),meta["rows"],meta["sha256"],split)
        for row in groups[name]:
            if row.get("training_eligible") is not False: raise ValueError("quarantine label changed")
    candidates,held=groups["candidates"],groups["holdout"]
    def keys(rows,role=None): return {normalized(m["content"]) for r in rows for m in dialogue(r) if role is None or m["role"]==role}
    if keys(candidates)&keys(train+holdout+held) or keys(held)&keys(train+holdout): raise ValueError("format candidate or holdout overlaps existing data")
    for role in ("user","assistant"):
        if len(keys(candidates,role))!=len(candidates) or len(keys(held,role))!=len(held): raise ValueError("duplicate format turns")
    return candidates,held,manifest

def admit_formats(approval,candidates,manifest):
    if not approval or not approval.is_file(): raise ValueError("format candidates require separate review and explicit training approval")
    if approval.resolve().is_relative_to(ROOT): raise ValueError("keep approval outside repository")
    record=json.loads(approval.read_text())
    if record.get("approved") is not True or record.get("candidate_sha256")!=manifest["files"]["candidates"]["sha256"] or set(record.get("approved_case_ids",[]))!={r["case_id"] for r in candidates}: raise ValueError("format admission approval does not match exact candidates")
    return sha256_file(approval)

def render(messages, bos):
    if not isinstance(bos,str) or not bos: raise ValueError("missing native BOS")
    text=bos
    spans=[]
    for m in messages:
        if m["role"] not in ("system","user","assistant"): raise ValueError("unexpected role")
        content=m["content"].strip()
        if not content or RESERVED.search(content): raise ValueError("unsafe native marker")
        text+=TURN+("model" if m["role"]=="assistant" else m["role"])+"\n"
        start=len(text)
        text+=content+END
        if m["role"]=="assistant": spans.append((start,len(text)))
        text+="\n"
    return text,spans
def encode(processor,row,system,max_length):
    messages=[{"role":"system","content":system}]+dialogue(row)
    tokenizer=processor.tokenizer
    text,spans=render(messages,tokenizer.bos_token)
    actual=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,enable_thinking=False)
    if actual!=text: raise ValueError("Gemma native chat template mismatch")
    enc=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    ids=list(enc.input_ids)
    if len(ids)>max_length: raise ValueError("overlength; do not silently truncate")
    close=tokenizer.convert_tokens_to_ids(END)
    if close not in tokenizer.all_special_ids or close==tokenizer.unk_token_id: raise ValueError("unverified turn closing token")
    labels=labels_from_offsets(ids,list(enc.offset_mapping),spans,close,set(tokenizer.all_special_ids))
    if not any(label!=-100 for label in labels[1:]): raise ValueError("no supervised answer")
    return ids,labels
def verify_snapshot(path, config):
    permitted=set(config["files"])|{"README.md","LICENSE",".gitattributes"}
    if any(entry.name not in permitted or not entry.is_file() for entry in path.iterdir()):
        raise ValueError("snapshot contains unexpected files; materialize only pinned snapshot files")
    for filename,digests in config["files"].items():
        f=path/filename
        if not f.is_file(): raise ValueError(f"missing pinned snapshot file {filename}")
        if "sha256" in digests:
            if sha256_file(f)!=digests["sha256"]: raise ValueError(f"checksum mismatch {filename}")
        else:
            b=f.read_bytes()
            h=hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
            if h!=digests["git_blob_sha1"]: raise ValueError(f"checksum mismatch {filename}")
def preflight(config):
    try:
        import torch
    except ImportError: return "PyTorch/CUDA training stack absent"
    if not torch.cuda.is_available(): return "CUDA GPU unavailable"
    if not torch.cuda.is_bf16_supported(including_emulation=False): return "native BF16 unavailable"
    if torch.cuda.get_device_properties(0).total_memory/2**30 < config["min_vram_gb"]: return "GPU VRAM below conservative 24 GiB candidate floor"
    for package in ("transformers","peft","bitsandbytes","accelerate","torchvision","PIL"):
        try: importlib.import_module(package)
        except Exception: return f"training dependency unavailable: {package}"
    free,_=torch.cuda.mem_get_info(0)
    if free/2**30 < config["min_vram_gb"]-1: return "available GPU VRAM below candidate safety floor"
    return None
def publish_candidate(output, model, identity, resume, report):
    final=output/"completed"
    if final.exists(): raise ValueError("refusing overwrite")
    with tempfile.TemporaryDirectory(prefix=".final-",dir=output) as tmp:
        stage=Path(tmp)/"completed";stage.mkdir()
        adapter=stage/"adapter";model.save_pretrained(adapter,safe_serialization=True)
        manifest=write_adapter_manifest(adapter,adapter/"adapter_manifest.json",identity["dataset_sha256"],identity["config_sha256"],MODEL,PIN,42,resume)
        manifest["candidate_identity"]=identity
        (adapter/"adapter_manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+chr(10))
        verify_adapter_manifest(adapter/"adapter_manifest.json")
        (stage/"training_report.json").write_text(json.dumps({**report,"manifest":manifest},indent=2)+"\n")
        if final.exists(): raise ValueError("refusing overwrite")
        stage.rename(final)
def train(config, directory, snapshot, output, system_path, train_rows, holdout_rows, approval_hash, format_manifest):
    import numpy as np
    import torch
    from transformers import AutoProcessor, AutoModelForMultimodalLM, BitsAndBytesConfig
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    verify_snapshot(snapshot,config)
    system=system_path.read_text(encoding="utf-8")
    set_deterministic_seed(config["seed"],strict=True)
    processor=AutoProcessor.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False)
    if not processor.tokenizer.is_fast: raise RuntimeError("fast tokenizer required for offsets")
    examples=[encode(processor,r,system,config["max_length"]) for r in train_rows]
    validation=[encode(processor,r,system,config["max_length"]) for r in holdout_rows]
    identity={"base_model":MODEL,"base_revision":PIN,"config_sha256":sha256_file(CONFIG),"dataset_sha256":sha256_file(directory/"train.jsonl"),"holdout_sha256":sha256_file(directory/"holdout.jsonl"),"system_sha256":sha256_file(system_path),"format_approval_sha256":approval_hash,"format_train_sha256":format_manifest["files"]["candidates"]["sha256"],"format_holdout_sha256":format_manifest["files"]["holdout"]["sha256"],"seed":config["seed"]}
    resume=resolve_resume_checkpoint(output)
    cursor=checkpoint_metadata(resume,identity) if resume else None
    if (output/"completed").exists() or (output/"adapter").exists() or (output.exists() and any(output.iterdir()) and not resume): raise ValueError("refusing overwrite")
    torch.cuda.reset_peak_memory_stats()
    started=time.perf_counter()
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type="nf4",bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    base=AutoModelForMultimodalLM.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,use_safetensors=True,quantization_config=quant,dtype=torch.bfloat16,device_map={"":0})
    targets=[name for name,_ in base.named_modules() if TARGET.search(name)]
    if not targets or any("vision" in n or "audio" in n for n in targets): raise RuntimeError("text attention target discovery failed")
    base.config.use_cache=False
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={"use_reentrant":False})
    model=PeftModel.from_pretrained(base,str(Path(resume)/"adapter"),is_trainable=True) if resume else get_peft_model(base,LoraConfig(task_type="CAUSAL_LM",r=16,lora_alpha=32,lora_dropout=.05,target_modules=targets,bias="none"))
    params=[p for n,p in model.named_parameters() if p.requires_grad]
    if not params or any("lora_" not in n or not any(t in n for t in targets) for n,p in model.named_parameters() if p.requires_grad): raise RuntimeError("unexpected trainable parameters")
    model.peft_config["default"].base_model_name_or_path=MODEL
    model.peft_config["default"].revision=PIN
    opt=torch.optim.AdamW(params,lr=config["learning_rate"],weight_decay=.01)
    losses=[]; tokens=steps=offset=0; elapsed=peak=0.
    if cursor:
        state=torch.load(Path(resume)/"state.pt",map_location="cpu",weights_only=True)
        opt.load_state_dict(state["optimizer"]);random.setstate(state["python_rng"])
        ns=state["numpy_rng"];np.random.set_state((ns[0],np.array(ns[1],dtype=np.uint32),ns[2],ns[3],ns[4]))
        torch.set_rng_state(state["torch_rng"]);torch.cuda.set_rng_state_all(state["cuda_rng"])
        losses,steps,tokens=cursor["losses"],cursor["steps"],cursor["token_count"]
        offset=len(examples) if cursor["next_epoch"]==1 else cursor["next_index"];elapsed,peak=cursor["elapsed_seconds"],cursor["peak_vram_gb"]
    output.mkdir(parents=True,exist_ok=True)
    order=list(range(len(examples)));random.Random(config["seed"]).shuffle(order)
    if not 0<=offset<=len(examples) or (offset!=len(examples) and offset%16): raise ValueError("invalid resume cursor")
    def loss(example):
        ids,labels=example
        x=torch.tensor([ids],device=model.device)
        return model(input_ids=x,attention_mask=torch.ones_like(x),labels=torch.tensor([labels],device=model.device),use_cache=False).loss
    def targets_count(example): return sum(value!=-100 for value in example[1][1:])
    model.train()
    for i in range(offset,len(order),16):
        batch=[examples[j] for j in order[i:i+16]]
        total=sum(map(targets_count,batch));opt.zero_grad(set_to_none=True);avg=0.
        for example in batch:
            obj=loss(example);value=float(obj.detach().cpu())
            if not math.isfinite(value): raise RuntimeError("nonfinite loss")
            w=targets_count(example)/total;(obj*w).backward();avg+=value*w;tokens+=len(example[0])
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();steps+=1;losses.append(avg)
        nxt=i+len(batch);end=nxt==len(order)
        if steps%10==0 or end: save_checkpoint(output,model,opt,torch,np,identity,steps,int(end),0 if end else nxt,losses,tokens,elapsed+time.perf_counter()-started,max(peak,torch.cuda.max_memory_allocated()/2**30))
        print(json.dumps({"step":steps,"loss":avg}),flush=True)
    model.eval()
    with torch.no_grad(): vals=[float(loss(ex).detach().cpu()) for ex in validation]
    if any(not math.isfinite(x) for x in vals): raise RuntimeError("nonfinite holdout loss")
    duration=elapsed+time.perf_counter()-started
    report={"status":"completed_candidate","identity":identity,"promotion_mode":"manual","runtime_defaults_modified":False,"train_loss_curve":losses,"eval_loss_curve":vals,"tokens_per_second":tokens/duration,"peak_vram_gb":max(peak,torch.cuda.max_memory_allocated()/2**30),"wall_clock_seconds":duration,"steps":steps,"target_modules":targets}
    publish_candidate(output,model,identity,resume,report)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset",type=Path,required=True);p.add_argument("--snapshot",type=Path);p.add_argument("--output",type=Path);p.add_argument("--system",type=Path);p.add_argument("--format-approval",type=Path);p.add_argument("--train",action="store_true")
    args=p.parse_args()
    c=json.loads(CONFIG.read_text())
    if c["base_model"]!=MODEL or c["base_revision"]!=PIN or c["promotion_mode"]!="manual": raise ValueError("candidate pin or promotion mismatch")
    if c["min_vram_gb"]<24 or c["seed"]!=42 or c["max_length"]!=2048 or c["epochs"]!=1 or c["gradient_accumulation_steps"]!=16 or c["micro_batch_size"]!=1 or c["checkpoint_every_steps"]!=10 or c["learning_rate"]!=0.0001 or c["lora"]!={"r":16,"alpha":32,"dropout":0.05} or c["quantization"]!={"load_in_4bit":True,"quant_type":"nf4","compute_dtype":"bf16","double_quant":True}: raise ValueError("candidate training config changed; new reviewed run required")
    train_rows,holdout,formats=validate_data(args.dataset,c)
    candidates,format_held,format_manifest=validate_formats(train_rows,holdout)
    blocker=preflight(c)
    print(json.dumps({"model":MODEL,"revision":PIN,"train_records":len(train_rows),"holdout_records":len(holdout),"exact_holdout_overlap":0,"format_counts":formats,"format_quarantine":len(candidates),"format_holdout":len(format_held),"format_admission":"pending_review","training_blocker":blocker,"runtime_defaults_modified":False}))
    if not args.train:return 0
    if blocker:raise RuntimeError(blocker)
    if not all((args.snapshot,args.output,args.system)):p.error("--train needs local --snapshot, --output, --system")
    if sha256_file(args.system)!="623a59cf887e6e8f8a3b71f58f2ab3034e75c27412cdac4bdad2beda0db4a51d": raise ValueError("pinned KEYE system prompt mismatch")
    if args.output.resolve().is_relative_to(ROOT): raise ValueError("keep private output outside repository")
    approval=admit_formats(args.format_approval,candidates,format_manifest)
    print(json.dumps({"format_admission":"approved_exact_candidates","approval_sha256":approval}),flush=True)
    os.umask(0o077)
    train(c,args.dataset,args.snapshot,args.output,args.system,train_rows+candidates,holdout+format_held,approval,format_manifest)
    return 0
if __name__=="__main__": raise SystemExit(main())
