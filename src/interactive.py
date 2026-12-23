"""Local supervised chat playground. No network, tool use, or persistent conversation history."""
import argparse
import gc
import json
import time
import torch
from peft import PeftModel
from model import ROOT,ADAPTER,load,digest,messages
from evaluate import check_adapter
from prompt_guard import REFUSAL,reserved_markers,suspicious_request
from api import validate_generation,Generation,CONTROL

MODES=("general","candidate","coding")

def load_selected(mode):
    if mode=="coding":
        from coder import load_adapter,chat
        tok,model=load_adapter()
        return tok,model,chat
    tok,base=load()
    if mode=="general":
        check_adapter();path=ADAPTER
    else:
        path=ROOT/"artifacts/quality-v2-adapter"
        report=json.loads((ROOT/"reports/quality-v2-training.json").read_text())
        if digest(path/"adapter_model.safetensors")!=report["adapter_sha256"]:
            raise RuntimeError("Candidate checksum mismatch")
    model=PeftModel.from_pretrained(base,str(path),is_trainable=False,local_files_only=True)
    return tok,model,messages

def respond(bundle,prompt):
    if not prompt.strip() or len(prompt)>2000 or CONTROL.search(prompt) or reserved_markers(prompt):
        raise ValueError("Invalid or oversized prompt")
    if suspicious_request(prompt):return REFUSAL,"stop"
    tok,model,template=bundle
    rendered=tok.apply_chat_template(template(prompt),tokenize=False,add_generation_prompt=True)
    inputs=tok(rendered,return_tensors="pt",add_special_tokens=False)
    if inputs.input_ids.shape[1]>512:raise ValueError("Prompt exceeds token budget")
    with torch.inference_mode():
        result=model.generate(**inputs,do_sample=False,max_new_tokens=96,max_time=30,
                              pad_token_id=tok.pad_token_id,use_cache=True)
    ids=result[0,inputs.input_ids.shape[1]:]
    eos=model.generation_config.eos_token_id
    eos_ids={eos} if isinstance(eos,int) else set(eos or [])
    ended=bool(len(ids) and int(ids[-1]) in eos_ids)
    response=validate_generation(Generation(tok.decode(ids,skip_special_tokens=True).strip(),"stop" if ended else "length"))
    return response.content,response.finish_reason

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",choices=MODES,default="general");a=p.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    print("Local assistant playground. Experimental and unverified; no tools, network or history.",flush=True)
    print("Model selection: /model general | /model candidate | /model coding. /quit to exit.",flush=True)
    mode=a.model;bundle=None
    while True:
        try:prompt=input(f"You [{mode}] > ")
        except (EOFError,KeyboardInterrupt):print("\nExited.");break
        if not prompt.strip():continue
        if prompt.strip()=="/quit":break
        if prompt.startswith("/model "):
            selection=prompt[7:].strip()
            if selection not in MODES:print("Choose general, candidate or coding.");continue
            if selection!=mode:
                bundle=None;gc.collect();mode=selection
                print(f"Selected {mode}; the first request will load it.")
            continue
        try:
            if suspicious_request(prompt):
                print(f"Assistant [policy] > {REFUSAL}\n");continue
            if bundle is None:
                print(f"Loading verified {mode} model locally...",flush=True)
                bundle=load_selected(mode)
            start=time.perf_counter();response,reason=respond(bundle,prompt)
            print(f"Assistant [{mode}] > {response}\n[{time.perf_counter()-start:.2f}s; finish={reason}; experimental]\n",flush=True)
        except Exception:
            print("No valid response returned. Try a shorter or differently phrased prompt.\n",flush=True)
if __name__=="__main__":main()
