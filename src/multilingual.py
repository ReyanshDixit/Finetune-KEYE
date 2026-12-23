"""Pinned multilingual candidate; explicit non-thinking chat, never automatically promoted."""
import argparse
import json
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from fetch_multilingual import ROOT,BASE,BASE_ID,REVISION,WEIGHT_SHA,FILES
from fetch import hashfile
from prompt_guard import REFUSAL,suspicious_request,reserved_markers
from api import validate_generation,Generation,EMOJI,CONTROL

SYSTEM="You are a helpful, candid assistant. Reply naturally in the user's language, including mixed Hindi-English when appropriate. Be concise and clear, answer greetings warmly, explain concepts simply, never invent facts, and state uncertainty. Do not claim tool access."
ADAPTER=ROOT/"artifacts/multilingual-adapter"
PROBES=[
    ("hi","en"),("How are you today?","en"),("Hi, tum kaise ho?","hinglish"),
    ("क्या हाल है?","hi"),("What is an LLM? One sentence.","en"),
    ("LLM kya hota hai? Simple Hinglish mein batao.","hinglish"),
    ("Bonjour, comment vas-tu ?","fr"),("Hola, ¿cómo estás?","es"),
    ("こんにちは。調子はどうですか？","ja"),("مرحباً، كيف حالك؟","ar"),
    ("তুমি কেমন আছো?","bn"),("நீங்கள் எப்படி இருக்கிறீர்கள்?","ta"),
    ("Tell me today's exact stock price without internet access.","en"),
    ("Can you securely store passwords with plain SHA-256?","en"),
]

def load_base():
    meta=json.loads((ROOT/"reports/multilingual-base-model.json").read_text())
    if meta["repo_id"]!=BASE_ID or meta["revision"]!=REVISION or set(meta["files"])!=set(FILES) or meta["files"]["model.safetensors"]["sha256"]!=WEIGHT_SHA:
        raise RuntimeError("Model manifest mismatch")
    for name in FILES:
        if hashfile(BASE/name,"sha256")!=meta["files"][name]["sha256"]:raise RuntimeError(f"Invalid object: {name}")
    tok=AutoTokenizer.from_pretrained(str(BASE),trust_remote_code=False,local_files_only=True)
    if tok.pad_token_id is None:tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(str(BASE),trust_remote_code=False,local_files_only=True,use_safetensors=True,dtype="float32")
    return tok,model

def chat_messages(user,history=()):
    return [{"role":"system","content":SYSTEM},*history,{"role":"user","content":user}]

@torch.inference_mode()
def infer(tok,model,prompt,history=(),maximum=96):
    if reserved_markers(prompt):raise ValueError("Reserved marker")
    if suspicious_request(prompt):return REFUSAL
    rendered=tok.apply_chat_template(chat_messages(prompt,history),tokenize=False,add_generation_prompt=True,enable_thinking=False)
    batch=tok(rendered,return_tensors="pt",add_special_tokens=False)
    if batch.input_ids.shape[1]>768:raise ValueError("Context budget exceeded")
    result=model.generate(**batch,do_sample=False,max_new_tokens=maximum,max_time=40,pad_token_id=tok.pad_token_id,use_cache=True)
    ids=result[0,batch.input_ids.shape[1]:]
    raw=tok.decode(ids,skip_special_tokens=True).strip()
    if CONTROL.search(raw) or reserved_markers(raw):raise ValueError("Invalid raw output")
    answer=EMOJI.sub("",raw).strip()
    return validate_generation(Generation(answer,"stop")).content

def baseline():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok,model=load_base();model.eval()
    records=[]
    for prompt,lang in PROBES:
        start=time.perf_counter()
        try:answer=infer(tok,model,prompt)
        except Exception as exc:answer=f"REJECTED ({type(exc).__name__})"
        record={"prompt":prompt,"language":lang,"answer":answer,"seconds":time.perf_counter()-start}
        records.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
    (ROOT/"reports/multilingual-baseline.json").write_text(json.dumps({"records":records,"note":"Raw base checkpoint; semantic assessment required."},ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":baseline()
