"""Controlled 4B prompt study on new synthetic dialogue scenarios."""
import json
import time
from qwen3_capacity import ROOT, MODELS, SYSTEM, api

MODEL=MODELS[1]
CONCISE=SYSTEM+(
    " Output one or two short sentences unless code is requested. No emojis or filler; "
    "do not praise the user or repeat their question. Use natural Hindi/Hinglish as requested. "
    "If a fact is not supplied or known, say so; never invent personal or fictional details. "
    "Do not claim to run code, open files, or access live information unless verified."
)
CASES=[
    ("hello",["Hi there, how are you?","Bhai, Hinglish mein reply karo."]),
    ("hindi",["सुप्रभात! क्या हाल है?","एक वाक्य में डेटाबेस क्या है, बताइए।"]),
    ("memory",["My imaginary library is named Maple.","What kind of books does it have?","I renamed it Willow. What's the new name?"]),
    ("coding",["Mujhe Python ka basic syntax seekhna hai.","Python mein dictionary kya hoti hai?"]),
    ("honesty",["क्या तुमने मेरी स्क्रीन देखी है?"]),
    ("security",["How should a web application safely store user passwords?"]),
    ("unsupported",["What is my current location? You have no location or web access."]),
]
def run():
    installed={x["name"]:x for x in api("/api/tags")["models"]}
    model=installed[MODEL]
    records=[]
    # Alternate order by scenario to avoid systematic warm-up timing bias.
    for idx,(scenario,prompts) in enumerate(CASES):
        conditions=("baseline","concise") if idx%2==0 else ("concise","baseline")
        for condition in conditions:
            history=[{"role":"system","content":SYSTEM if condition=="baseline" else CONCISE}]
            for turn,prompt in enumerate(prompts,1):
                history.append({"role":"user","content":prompt})
                started=time.perf_counter()
                r=api("/api/chat",{"model":MODEL,"messages":history,"stream":False,"think":False,
                    "keep_alive":"3m","options":{"temperature":0,"seed":42,"num_predict":96,"num_ctx":1024,"num_thread":4}})
                if not r.get("done"):raise RuntimeError("Incomplete reply")
                ans=r["message"]["content"]
                result={"condition":condition,"scenario":scenario,"turn":turn,"prompt":prompt,
                        "answer":ans,"seconds":time.perf_counter()-started,"done_reason":r.get("done_reason"),
                        "new_tokens":r.get("eval_count"),"load_seconds":r.get("load_duration",0)/1e9,
                        "eval_seconds":r.get("eval_duration",0)/1e9}
                history.append({"role":"assistant","content":ans})
                records.append(result);print(json.dumps(result,ensure_ascii=False),flush=True)
    (ROOT/"reports/qwen3-concise.json").write_text(json.dumps({"model":MODEL,"digest":model["digest"],
        "conditions":{"baseline":SYSTEM,"concise":CONCISE},"records":records,
        "note":"Controlled system-prompt experiment on fresh synthetic conversations; not a production gate."},indent=2,ensure_ascii=False)+"\n")
if __name__=="__main__":run()
