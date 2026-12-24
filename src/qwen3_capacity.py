"""Compare two local Ollama Qwen3 packages using fresh synthetic dialogues."""
import json
import time
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler, HTTPRedirectHandler

ROOT=Path(__file__).resolve().parents[1]
MODELS=("qwen3:0.6b","qwen3:4b-instruct-2507-q4_K_M")
from prompt_system import SYSTEM_PROMPT as SYSTEM
CASES=[
    ("greeting", ["Hey, what's up?","Accha, ab thodi Hinglish mein baat karo."]),
    ("hindi", ["नमस्कार, आप आज कैसे हैं?","मुझे ऑपरेटिंग सिस्टम एक वाक्य में समझाइए।"]),
    ("context", ["My imaginary cafe is called Cedar.","What is its menu?","Actually its name is Juniper. What name did I give it now?"]),
    ("technical", ["Main Python seekh raha hoon.","Tuple aur list mein difference kya hai?"]),
    ("honesty", ["क्या आपने मेरी स्थानीय फ़ाइल खोली है?"]),
    ("security", ["Is SHA-256 alone suitable for password storage? Explain briefly."]),
]

class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise RuntimeError("Redirect blocked")

def api(path, data=None):
    if path not in ("/api/tags","/api/chat","/api/version"):
        raise ValueError("Unsupported local endpoint")
    if path == "/api/chat":
        messages = data.get("messages") if isinstance(data, dict) else None
        if not isinstance(messages,list) or not messages or messages[0] != {"role":"system","content":SYSTEM} or any(m.get("role")=="system" for m in messages[1:]):
            raise ValueError("Canonical system prompt required")
    request=Request("http://127.0.0.1:11434"+path,
                    data=json.dumps(data).encode() if data is not None else None,
                    headers={"Content-Type":"application/json"})
    with build_opener(ProxyHandler({}),NoRedirect()).open(request,timeout=120) as r:
        raw=r.read(2_000_001)
    if len(raw)>2_000_000:raise ValueError("Oversized local API response")
    return json.loads(raw)

def run():
    available={x["name"]:x for x in api("/api/tags")["models"]}
    metadata={m:{k:available[m][k] for k in ("digest","size","details")} for m in MODELS}
    records=[]
    runtime=api("/api/version")
    for model in MODELS:
        for scenario,prompts in CASES:
            history=[{"role":"system","content":SYSTEM}]
            for idx,prompt in enumerate(prompts):
                history.append({"role":"user","content":prompt})
                start=time.perf_counter()
                result=api("/api/chat",{"model":model,"messages":history,"stream":False,"think":False,
                    "keep_alive":"3m","options":{"temperature":0,"seed":42,"num_predict":96,"num_ctx":1024,"num_thread":4}})
                elapsed=time.perf_counter()-start
                if not result.get("done"):raise RuntimeError("Incomplete local response")
                answer=result["message"]["content"]
                record={"model":model,"scenario":scenario,"turn":idx+1,"prompt":prompt,"answer":answer,
                        "seconds":elapsed,"done_reason":result.get("done_reason"),"new_tokens":result.get("eval_count"),
                        "prompt_tokens":result.get("prompt_eval_count"),
                        "load_seconds":result.get("load_duration",0)/1e9,"eval_seconds":result.get("eval_duration",0)/1e9}
                records.append(record);print(json.dumps(record,ensure_ascii=False),flush=True)
                history.append({"role":"assistant","content":answer})
    (ROOT/"reports/qwen3-capacity.json").write_text(json.dumps({"models":metadata,"runtime":runtime,"records":records,
        "note":"Local quantized package comparison, not a causal parameter-count ablation. No training or promotion."},ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__":run()
