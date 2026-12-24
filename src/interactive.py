"""Experimental local chat playground. Loopback backend only; no remote tools or persistent history."""
import argparse
import gc
import json
import time
from pathlib import Path
from privacy import PRIVACY_REFUSAL,privacy_request
from prompt_guard import REFUSAL,suspicious_request
from prompt_system import validate_text,tokenize_runtime,decode_generated
from api import Generation
from cli_display import DEFAULT_TITLE,validate_title,display_reply,describe_error

from playground_state import MODES,History,choose_auto
from ollama_runtime import MODE as OLLAMA_MODE,OllamaRuntime
import rey_beta
ROOT=Path(__file__).resolve().parents[1]
ACTIVE=ROOT/"reports/playground-default.json"

_torch_configured=False
def load_selected(mode, *, beta=False, skill="auto"):
    global _torch_configured
    if mode==OLLAMA_MODE:
        return OllamaRuntime(beta=beta,skill=skill)
    import torch
    from peft import PeftModel
    from model import ADAPTER,load,digest,messages
    from evaluate import check_adapter
    if not _torch_configured:
        torch.set_num_threads(4);torch.set_num_interop_threads(1)
        _torch_configured=True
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
    if privacy_request(prompt):return PRIVACY_REFUSAL,"stop"
    if suspicious_request(prompt):return REFUSAL,"stop"
    if mode==OLLAMA_MODE:
        shown,dropped=bundle.generate_for_display(prompt,history.messages())
        response=shown.display
        if shown.normalized:
            print("[display_normalized=true; decorative emoji removed from display only; raw output unchanged; formatting violation remains]",flush=True)
        if dropped:
            history.drop_oldest(dropped)
            print(f"Context limit: omitted {dropped} oldest complete turn(s).",flush=True)
        if response.finish_reason=="stop":
            history.add(prompt,shown.raw.content)
        return response.content,response.finish_reason
    import torch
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
    response=display_reply(Generation(text,reason)).display
    if batch.dropped_turns:
        history.drop_oldest(batch.dropped_turns)
        print(f"Context limit: omitted {batch.dropped_turns} oldest complete turn(s).",flush=True)
    # An incomplete generation should not become established conversation context.
    if response.finish_reason=="stop":
        history.add(prompt,response.content)
    return response.content,response.finish_reason

def main():
    p=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    p.add_argument("--model",choices=MODES,default="auto")
    p.add_argument("--title",help="Session title, 1-80 characters; not saved or sent to the model")
    p.add_argument("--rey-beta",action="store_true",help="Opt in to the Rey beta prompt on the pinned Qwen3 4B model")
    p.add_argument("--skill",choices=rey_beta.SKILL_NAMES,default="auto",help="Choose an application-owned response skill for Rey beta")
    a=p.parse_args()
    if a.rey_beta and a.model!=OLLAMA_MODE:
        p.error("--rey-beta requires --model qwen3-4b")
    if not a.rey_beta and a.skill!="auto":
        p.error("--skill requires --rey-beta")
    name=rey_beta.NAME if a.rey_beta else "Assistant"
    try:title=validate_title(a.title if a.title is not None else (rey_beta.NAME if a.rey_beta else DEFAULT_TITLE))
    except ValueError as exc:p.error(str(exc))
    print(f"Session: {title}",flush=True)
    if a.rey_beta:
        print(f"{rey_beta.NAME} (beta) | Built by {rey_beta.CREATOR} | {rey_beta.VERSION} | Skill: {a.skill}",flush=True)
    print("Local assistant playground. Experimental and unverified; no remote tools or network; qwen3-4b uses only local loopback. All modes retain short in-memory context.",flush=True)
    print("Model selection: /model auto | general | candidate | coding | multilingual-base | multilingual | qwen3-4b. /title NAME renames this session, /reset clears context, /quit exits.",flush=True)
    if a.rey_beta:
        print("Beta uses the same pinned Qwen3 4B weights; /skill NAME changes response guidance and clears context.",flush=True)
    requested=a.model;mode=choose_auto(ACTIVE) if requested=="auto" else requested;bundle=None;history=History()
    while True:
        active=choose_auto(ACTIVE) if requested=="auto" else requested
        if active!=mode:
            bundle=None;gc.collect();history.clear();mode=active
            print(f"Selected experimental local evaluation checkpoint: {mode}",flush=True)
        try:prompt=input(f"{title} | You [{mode}] > ")
        except (EOFError,KeyboardInterrupt):print("\nExited.");break
        if not prompt.strip():continue
        if prompt.strip()=="/quit":break
        if prompt.strip()=="/reset":history.clear();print("Context cleared.");continue
        if prompt.strip()=="/title":
            print(f"Session: {title}. Use /title NAME to rename it.",flush=True)
            continue
        if prompt.startswith("/title "):
            try:
                title=validate_title(prompt[7:])
                print(f"Session: {title}",flush=True)
            except ValueError as exc:print(str(exc),flush=True)
            continue
        if a.rey_beta and (prompt=="/skill" or prompt.startswith("/skill ")):
            selection=prompt[7:].strip() if prompt.startswith("/skill ") else ""
            if selection not in rey_beta.SKILL_NAMES:
                print(f"Current skill: {a.skill}. Choose: {', '.join(rey_beta.SKILL_NAMES)}.",flush=True);continue
            if selection!=a.skill:
                a.skill=selection;history.clear();bundle=None
                print(f"Selected skill: {selection}. Context cleared.",flush=True)
            continue
        if prompt.startswith("/model "):
            selection=prompt[7:].strip()
            if a.rey_beta and selection!=OLLAMA_MODE:
                print("Rey beta is pinned to qwen3-4b; restart without --rey-beta to change models.",flush=True);continue
            if selection not in MODES:print("Choose auto, general, candidate, coding, multilingual-base, multilingual or qwen3-4b.");continue
            requested=selection
            print(f"Selected {selection}; the next request loads it when needed.")
            continue
        try:
            validate_text(prompt,2000)
            if privacy_request(prompt):
                print(f"{name} [policy] > {PRIVACY_REFUSAL}\n");continue
            if suspicious_request(prompt):
                print(f"{name} [policy] > {REFUSAL}\n");continue
            if bundle is None:
                print(f"Loading experimental {mode} model locally...",flush=True)
                bundle=(load_selected(mode,beta=True,skill=a.skill) if a.rey_beta else load_selected(mode))
            start=time.perf_counter();response,reason=respond(bundle,prompt,mode,history)
            print(f"{name} [{mode}] > {response}\n[{time.perf_counter()-start:.2f}s; finish={reason}; experimental]\n",flush=True)
            if reason=="length":
                print("Incomplete response: generation reached its limit; this turn was not saved to context.",flush=True)
        except Exception as exc:
            print(describe_error(exc)+"\n",flush=True)
if __name__=="__main__":main()
