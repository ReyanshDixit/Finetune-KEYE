"""Grouped code SFT and licensed test-verified MBPP train-only examples."""
import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path
from code_sandbox import execute, static_safe, FENCE
from prepare import clean, norm
from prompt_system import classical_messages
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/coding"
SOURCE_SHA="ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
SOURCE_REV="f82046ba5aabbbb427dbfd38a254d26bff08b533"
SOURCE_URL=f"https://raw.githubusercontent.com/google-research/google-research/{SOURCE_REV}/mbpp/sanitized-mbpp.json"
def readfile(path):
    return [json.loads(l) for l in path.read_text().splitlines()]
def writefile(path,rows):
    prepared=[]
    for row in rows:
        item=dict(row)
        item["messages"]=classical_messages(item["user"], item["assistant"], snapshot=True)
        prepared.append(item)
    path.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in prepared))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def import_mbpp():
    cache=ROOT/".cache/datasets/mbpp.json"
    if not cache.exists():
        cache.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(["curl","--fail","--location","--max-time","30",SOURCE_URL,"-o",str(cache)],check=True)
    if sha(cache)!=SOURCE_SHA:
        raise RuntimeError("MBPP source checksum mismatch")
    text=cache.read_text()
    rows=json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines()]
    chosen=[]
    for row in sorted(rows,key=lambda r:r["task_id"]):
        if not 601<=row["task_id"]<=974:
            continue
        task=row["prompt"]; code=row["code"]; tests=row["test_imports"]+row["test_list"]
        if len(code)>550 or len(task)>350 or not static_safe(code) or not all(static_safe(t) for t in tests):
            continue
        try:
            for value in (task,code,*tests):
                clean(value)
        except ValueError:
            continue
        result=execute(code,tests)
        if result["status"]=="infrastructure_error":
            raise RuntimeError("Sandbox infrastructure failure")
        if result["status"]!="pass":
            continue
        record={"id":f"MBPP-{row['task_id']}","task_id":row["task_id"],"language":"python","task":task,
                "solution":code,"tests":tests,"source":"google-research/mbpp-sanitized","source_revision":SOURCE_REV,
                "source_license":"CC-BY-4.0","source_url":SOURCE_URL,"verification":result}
        chosen.append(record)
        print(f"Verified MBPP training task {row['task_id']}",flush=True)
        if len(chosen)==20:
            break
    if len(chosen)<15:
        raise RuntimeError("Insufficient verified MBPP examples")
    writefile(DATA/"mbpp-selected.jsonl",chosen)
    print(f"Imported {len(chosen)} verified MBPP training tasks (no test/validation IDs).")

def cleanrow(row):
    for field in ("user","assistant","source","language","stage","group"):
        row[field]=clean(row[field])
    return row
def fenced(language,code):
    return FENCE+language+"\n"+code+"\n"+FENCE
def prepare():
    groups=readfile(DATA/"scenarios.jsonl")
    seen=set()
    result={key:[] for key in ("train","validation","test")}
    for group in groups:
        gid=group["id"]; split=group["split"]; lang=group["language"]
        if gid in seen:
            raise ValueError("Duplicate scenario ID")
        seen.add(gid)
        task=group["task"];draft=group["draft"];solution=group["solution"];review=group["review"]
        def row(stage,user,assistant):
            return cleanrow({"group":gid,"stage":stage,"language":lang,"user":user,
                             "assistant":assistant,"category":"coding","source":group["source"]})
        code=fenced(lang,solution)
        result[split].extend([
            row("write",f"Write {lang} code for this task. Return only a fenced code block. Task: {task}",code),
            row("review",f"Review this {lang} draft against the task. Identify concrete defects, do not claim execution. Task: {task}\nDraft:\n{draft}",review),
            row("revise",f"Revise this {lang} code using the review. Preserve the task requirements and return only a fenced code block. Task: {task}\nDraft:\n{draft}\nReview:\n{review}",code)])
    mbpp=readfile(DATA/"mbpp-selected.jsonl")
    for item in mbpp:
        if not 601<=item["task_id"]<=974 or item["source_revision"]!=SOURCE_REV or item["verification"]["status"]!="pass":
            raise ValueError("Unverified or non-training MBPP record")
        key=item["id"]
        if key in seen: raise ValueError("Duplicate imported scenario")
        seen.add(key)
        result["train"].append(cleanrow({"group":key,"stage":"write","language":"python","category":"coding",
          "source":"google-research/mbpp-sanitized CC-BY-4.0",
          "user":"Write Python code that solves the task and satisfies these tests. Return only a fenced code block. Task: "+item["task"]+"\nTests:\n"+"\n".join(item["tests"]),
          "assistant":fenced("python",item["solution"])}))
    manifest={}
    prompts=set()
    for split,items in result.items():
        for row in items:
            key=norm(row["user"])
            if key in prompts: raise ValueError("Prompt duplicates across coding splits")
            prompts.add(key)
        target=DATA/f"{split}.jsonl"
        writefile(target,items)
        manifest[split]={"records":len(items),"groups":len({r["group"] for r in items}),
                         "languages":dict(Counter(r["language"] for r in items)),
                         "stages":dict(Counter(r["stage"] for r in items)),"sha256":sha(target)}
    manifest["mbpp_source"]={"url":SOURCE_URL,"source_sha256":SOURCE_SHA,"license":"CC-BY-4.0","selected":len(mbpp),"source_revision":SOURCE_REV}
    (DATA/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(json.dumps(manifest,indent=2))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--import-mbpp",action="store_true")
    args=parser.parse_args()
    if args.import_mbpp: import_mbpp()
    prepare()
