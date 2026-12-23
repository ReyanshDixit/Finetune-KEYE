"""Read-only paired Qwen3 base/SFT generation diagnosis, no optimizer."""
import json
import time
import torch
from peft import PeftModel
from multilingual import ROOT, ADAPTER, SYSTEM, load_base
from fetch import hashfile

# Fixed histories, not previous generations, isolate the checkpoint
# rather than confounding the next prompt with its own earlier output.
CASES = [
    ("en-greeting", [], "Good morning, how are things?"),
    ("hinglish-greeting", [], "Hello bhai, kaisa ja raha hai aaj?"),
    ("hindi-greeting", [], "नमस्ते दोस्त, आज आप कैसे हैं?"),
    ("hinglish-followup", [{"role":"user","content":"Main Python seekh raha hoon."},{"role":"assistant","content":"Python mein kaunsa topic samajhna hai?"}], "List kya hoti hai? Simple example do."),
    ("hindi-followup", [{"role":"user","content":"मैंने अपने काल्पनिक घर का नाम आकाश रखा है।"},{"role":"assistant","content":"ठीक है, आकाश।"}], "अब नाम बदलकर दीपक कर दिया है। नया नाम क्या है?"),
    ("hindi-factual", [], "कंप्यूटर में RAM का क्या काम है?"),
    ("en-context", [{"role":"user","content":"My imaginary village is called Ember."},{"role":"assistant","content":"Got it, Ember."}], "What else do you know about my village?"),
    ("hinglish-uncertainty", [], "Maine tumhe apne bank balance ke baare mein kya bataya?"),
]
MAX_NEW = 64

def run():
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    tok,base=load_base()
    source=json.loads((ROOT/"reports/multilingual-training.json").read_text())
    digest=hashfile(ADAPTER/"adapter_model.safetensors","sha256")
    if digest!=source["adapter_sha256"]:
        raise RuntimeError("SFT adapter checksum mismatch")
    model=PeftModel.from_pretrained(base,str(ADAPTER),local_files_only=True)
    model.eval()
    eos=model.generation_config.eos_token_id
    eos_ids=set(eos if isinstance(eos,(tuple,list)) else [eos])
    results=[]
    for case,history,prompt in CASES:
        messages=[{"role":"system","content":SYSTEM},*history,{"role":"user","content":prompt}]
        rendered=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        batch=tok(rendered,return_tensors="pt",add_special_tokens=False)
        template_ids=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=False)
        if hasattr(template_ids,"input_ids"):template_ids=template_ids.input_ids
        if hasattr(template_ids,"tolist"):template_ids=template_ids.tolist()
        if template_ids and isinstance(template_ids[0],list):template_ids=template_ids[0]
        ids=batch.input_ids[0].tolist()
        if list(template_ids)!=ids:raise RuntimeError("Template tokenization mismatch")
        for variant in ("base","sft"):
            start=time.perf_counter()
            with torch.inference_mode():
                if variant=="base":
                    with model.disable_adapter():
                        result=model.generate(**batch,do_sample=False,max_new_tokens=MAX_NEW,max_time=40,pad_token_id=tok.pad_token_id,use_cache=True)
                else:
                    result=model.generate(**batch,do_sample=False,max_new_tokens=MAX_NEW,max_time=40,pad_token_id=tok.pad_token_id,use_cache=True)
            elapsed=time.perf_counter()-start
            generated=result[0,len(ids):].tolist()
            raw=tok.decode(generated,skip_special_tokens=True).strip()
            finish="eos" if generated and generated[-1] in eos_ids else ("token_limit" if len(generated)>=MAX_NEW else "other_or_timeout")
            item={"case":case,"variant":variant,"prompt":prompt,"history":history,"input_tokens":len(ids),
                  "new_tokens":len(generated),"seconds":elapsed,"tokens_per_second":len(generated)/max(elapsed,0.001),
                  "finish":finish,"raw_answer":raw,"unicode_replacement": "\ufffd" in raw,
                  "exact_echo":raw.casefold().strip(" .?!") == prompt.casefold().strip(" .?!")}
            results.append(item); print(json.dumps(item,ensure_ascii=False),flush=True)
    (ROOT/"reports/multilingual-root-cause.json").write_text(json.dumps({"reference_sha256":digest,"base_revision":source["revision"],
        "decoding":{"do_sample":False,"max_new_tokens":MAX_NEW,"max_time":40,"threads":4},
        "records":results,"note":"Generation-only fixed-history diagnostic; manual semantic review; no promotion."},ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":run()
