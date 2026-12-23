"""Verified inference runtime for a private CPU/CUDA/ZeroGPU demonstration."""
import hashlib
import json
import os
import re
from pathlib import Path
from prompt_guard import reserved_markers, suspicious_request, REFUSAL

ROOT = Path(__file__).resolve().parent
CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]|<\|[^|>]{1,100}\|>")
MODES = {"general": "Be concise, candid, and accurate. Correct false premises. State uncertainty; do not invent facts or sources.",
         "coding": "Write complete secure code. Never claim you executed or tested code. State uncertainty and preserve requirements."}

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def verify_files(directory, files):
    for filename, expected in files.items():
        path=directory/filename
        if not path.is_file() or sha(path)!=expected:
            raise RuntimeError(f"Integrity check failed: {filename}")

def validate_prompt(prompt):
    if not isinstance(prompt,str) or not prompt.strip() or len(prompt)>2000 or CONTROL.search(prompt) or reserved_markers(prompt):
        raise ValueError("Enter a valid prompt of at most 2000 characters.")
    try: prompt.encode("utf-8")
    except UnicodeError as exc: raise ValueError("Invalid Unicode") from exc
    return prompt.strip()

def load_models(device, *, local_bases=None):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    manifest=json.loads((ROOT/"manifest.json").read_text())
    models={}
    for name, spec in manifest.items():
        if name not in MODES:
            raise RuntimeError("Unexpected model bundle")
        local=local_bases.get(name) if local_bases else None
        base_path=Path(local) if local else Path(snapshot_download(
            repo_id=spec["base"],revision=spec["revision"],allow_patterns=list(spec["base_files"]),
            token=False,max_workers=2))
        adapter_path=ROOT/"adapters"/name
        verify_files(base_path,spec["base_files"])
        verify_files(adapter_path,spec["adapter_files"])
        tokenizer=AutoTokenizer.from_pretrained(str(base_path),trust_remote_code=False,local_files_only=True)
        if tokenizer.pad_token_id is None:tokenizer.pad_token=tokenizer.eos_token
        dtype=torch.float32 if device=="cpu" else torch.float16
        base=AutoModelForCausalLM.from_pretrained(str(base_path),trust_remote_code=False,local_files_only=True,
                                                use_safetensors=True,dtype=dtype)
        model=PeftModel.from_pretrained(base,str(adapter_path),is_trainable=False,local_files_only=True)
        model.to(device).eval()
        models[name]=(tokenizer,model)
    return models

def generate(models,mode,prompt,maximum=64):
    import torch
    prompt=validate_prompt(prompt)
    if suspicious_request(prompt):return REFUSAL
    if mode not in MODES or type(maximum) is not int or not 1<=maximum<=128:
        raise ValueError("Invalid generation mode or token limit")
    tok,model=models[mode]
    rendered=tok.apply_chat_template([{"role":"system","content":MODES[mode]},
        {"role":"user","content":prompt}],tokenize=False,add_generation_prompt=True)
    inputs=tok(rendered,return_tensors="pt",add_special_tokens=False)
    if inputs.input_ids.shape[1]>512:
        raise ValueError("Prompt exceeds 512-token context budget")
    inputs={k:v.to(model.device) for k,v in inputs.items()}
    with torch.inference_mode():
        output=model.generate(**inputs,do_sample=False,max_new_tokens=maximum,
                             max_time=25,pad_token_id=tok.pad_token_id,use_cache=True)
    text=tok.decode(output[0,inputs["input_ids"].shape[1]:],skip_special_tokens=True).strip()
    if not text or CONTROL.search(text) or reserved_markers(text):
        raise RuntimeError("No usable response")
    return text
