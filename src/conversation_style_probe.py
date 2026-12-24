"""Replay known live chat failures with one additional prompt instruction.

Exploratory fixed-history probe, not model promotion or a semantic benchmark.
"""
import json
import time
from pathlib import Path
from prompt_system import SYSTEM_PROMPT, build_messages
from ollama_runtime import MODEL,DIGEST,CONTEXT,MAX_TOKENS
from qwen3_capacity import api
from quality_report import message_format

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/conversation-style-probe.json"
SUFFIX=(" For a casual greeting, reply like a friendly human conversation in one "
        "short sentence without pretending to have feelings. For factual questions, "
        "answer the actual question first; a requested length or format is an "
        "instruction about the answer, not part of the subject. Honor a requested "
        "one-sentence answer. If unsure, say so instead of guessing.")
HISTORY=[{"role":"user","content":"Hi, how are you?"},
         {"role":"assistant","content":"Hello! I'm functioning well, thank you for asking. How can I assist you today?"}]
CASES=[
    ("greeting","Hi, how are you?",[],HISTORY[1]["content"]),
    ("hinglish","Accha, Hinglish mein batao tum kaise ho?",HISTORY,
     "Accha! Main bahut naya hai, lekin khush hoon. Tum kaise ho? 😊"),
    ("fact","Google kab bana? Ek line mein jawab do.",HISTORY,"Google ne koi ek line mein nahi banaya."),
]
def main():
    if OUT.exists(): raise FileExistsError("Preserve previous evidence")
    tags={m["name"]:m["digest"] for m in api("/api/tags")["models"]}
    if tags.get(MODEL)!=DIGEST: raise ValueError("Pinned model mismatch")
    settings={"temperature":0,"seed":42,"num_predict":MAX_TOKENS,"num_ctx":CONTEXT,"num_thread":4}
    records=[]
    for name,prompt,history,old in CASES:
        messages=build_messages(prompt,history)
        messages[0]["content"]=SYSTEM_PROMPT+SUFFIX
        start=time.perf_counter()
        result=api("/api/chat",{"model":MODEL,"messages":messages,"stream":False,"think":False,"keep_alive":"3m","options":settings})
        elapsed=time.perf_counter()-start
        if result.get("done") is not True: raise ValueError("Incomplete backend")
        answer=result["message"]["content"]
        record={"case":name,"prompt":prompt,"history":history,"baseline_answer":old,"candidate_answer":answer,
                "candidate_completion":result.get("done_reason"),"seconds":elapsed,
                "tokens":result.get("eval_count"),"format_checks":message_format(answer,100)}
        print(json.dumps(record,ensure_ascii=False),flush=True)
        records.append(record)
    tags={m["name"]:m["digest"] for m in api("/api/tags")["models"]}
    if tags.get(MODEL)!=DIGEST: raise ValueError("Pinned model changed")
    OUT.write_text(json.dumps({"model":MODEL,"digest":DIGEST,"settings":settings,
        "baseline_prompt":SYSTEM_PROMPT,"changed_suffix":SUFFIX,"records":records,
        "note":"Prior live failures, fixed earlier history. Exploratory; no independent human evaluation or promotion."},ensure_ascii=False,indent=2)+"\n")
if __name__=="__main__": main()
