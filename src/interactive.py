"""Local supervised chat playground. No network, tool use, or persistent conversation history."""
import argparse
import gc
import json
import time
import torch
from peft import PeftModel
from model import ROOT,ADAPTER,load,digest,messages
from evaluate import check_adapter
from prompt_guard import REFUSAL,suspicious_request
from prompt_system import validate_text,tokenize_runtime,decode_generated
from api import validate_generation,Generation

from playground_state import MODES,History,choose_auto
ACTIVE=ROOT/"reports/playground-default.json"

def load_selected(mode):
    if mode.startswith("multilingual"):
        from multilingual import load_base,ADAPTER as ML_ADAPTER,chat_messages
        tok,base=load_base()
        if mode=="multilingual-base":
            return tok,base.eval(),chat_messages
        report=json.loads((ROOT/"reports/multilingual-training.json").read_text())
        if digest(ML_ADAPTER/"adapter_model.safetensors")!=report["adapter_sha256"]:
            raise RuntimeError("Multilingual candidate checksum mismatch")
        return tok,PeftModel.from_pretrained(base,str(ML_ADAPTER),is_trainable=False,local_files_only=True),chat_messages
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

def respond(bundle,prompt,mode,history):
    validate_text(prompt,2000)
    if suspicious_request(prompt):return REFUSAL,"stop"
    tok,model,_template=bundle
    multilingual=mode.startswith("multilingual")
    batch=tokenize_runtime(tok,prompt,history.messages(),budget=768 if multilingual else 512,
                           thinking=False if multilingual else None,coding=mode=="coding",trim=True)
    inputs=batch.inputs
    with torch.inference_mode():
        result=model.generate(**inputs,do_sample=False,max_new_tokens=96,
                              max_time=40 if multilingual else 30,
                              pad_token_id=tok.pad_token_id,use_cache=True)
    ids=result[0,inputs.input_ids.shape[1]:]
    text,reason=decode_generated(tok,ids,model.generation_config.eos_token_id)
    response=validate_generation(Generation(text,reason))
    if batch.dropped_turns:
        history.drop_oldest(batch.dropped_turns)
        print(f"Context limit: omitted {batch.dropped_turns} oldest complete turn(s).",flush=True)
    # An incomplete generation should not become established conversation context.
    if response.finish_reason=="stop":
        history.add(prompt,response.content)
    return response.content,response.finish_reason

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--model",choices=MODES,default="auto");a=p.parse_args()
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    print("Local assistant playground. Experimental and unverified; no tools or network. All modes retain short in-memory context.",flush=True)
    print("Model selection: /model auto | general | candidate | coding | multilingual-base | multilingual. /reset clears context, /quit exits.",flush=True)
    requested=a.model;mode=choose_auto(ACTIVE) if requested=="auto" else requested;bundle=None;history=History()
    while True:
        active=choose_auto(ACTIVE) if requested=="auto" else requested
        if active!=mode:
            bundle=None;gc.collect();history.clear();mode=active
            print(f"Selected verified local evaluation checkpoint: {mode}",flush=True)
        try:prompt=input(f"You [{mode}] > ")
        except (EOFError,KeyboardInterrupt):print("\nExited.");break
        if not prompt.strip():continue
        if prompt.strip()=="/quit":break
        if prompt.strip()=="/reset":history.clear();print("Context cleared.");continue
        if prompt.startswith("/model "):
            selection=prompt[7:].strip()
            if selection not in MODES:print("Choose auto, general, candidate, coding, multilingual-base or multilingual.");continue
            requested=selection
            print(f"Selected {selection}; the next request loads it when needed.")
            continue
        try:
            validate_text(prompt,2000)
            if suspicious_request(prompt):
                print(f"Assistant [policy] > {REFUSAL}\n");continue
            if bundle is None:
                print(f"Loading verified {mode} model locally...",flush=True)
                bundle=load_selected(mode)
            start=time.perf_counter();response,reason=respond(bundle,prompt,mode,history)
            print(f"Assistant [{mode}] > {response}\n[{time.perf_counter()-start:.2f}s; finish={reason}; experimental]\n",flush=True)
        except Exception:
            print("No valid response returned. Try a shorter or differently phrased prompt.\n",flush=True)
if __name__=="__main__":main()
