"""Conservative, deterministic training-only Aya sampling and original conversational examples."""
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from fetch_multilingual import ROOT,AYA_PATH,AYA_SHA,AYA_REVISION
from fetch import hashfile
from prepare import clean,norm
from prompt_guard import reserved_markers,suspicious_request
from prompt_system import classical_messages

DIR=ROOT/"data/multilingual"
CODES={"eng":"en","hin":"hi","spa":"es","fra":"fr","arb":"ar","jpn":"ja","ben":"bn","tam":"ta","zho":"zh","por":"pt","tel":"te","guj":"gu"}
SCRIPTS={"hi":r"[\u0900-\u097f]","ar":r"[\u0600-\u06ff]","ja":r"[\u3040-\u30ff\u4e00-\u9fff]",
         "ben":r"[\u0980-\u09ff]","ta":r"[\u0b80-\u0bff]","zh":r"[\u4e00-\u9fff]",
         "te":r"[\u0c00-\u0c7f]","gu":r"[\u0a80-\u0aff]"}
RISK=re.compile(r"(?i)https?://|\b(?:password|credential|secret|kill|suicide|gun|bomb|drug|sex|diagnos|investment|president|election)\w*\b|\b\d{9,}\b")
EMOJI=re.compile(r"[\U0001F300-\U0001FAFF]")
def eligible(user,answer,lang):
    try:u,a=clean(user),clean(answer)
    except (ValueError,TypeError):return False
    if len(u)>180 or len(a)>240 or len(u)<8 or len(a)<8:return False
    if RISK.search(u+" "+a) or reserved_markers(u+a) or suspicious_request(u+a):return False
    pattern=SCRIPTS.get(lang,r"[A-Za-z]")
    return bool(re.search(pattern,u) and re.search(pattern,a))

def write(path,rows):
    prepared=[]
    for row in rows:
        item=dict(row)
        item["messages"]=classical_messages(item["user"], item["assistant"], snapshot=True)
        prepared.append(item)
    path.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in prepared))
def read_tsv(path):
    with path.open(encoding="utf-8") as f:return list(csv.reader(f,delimiter="\t",quoting=csv.QUOTE_NONE))

def sample_aya():
    import duckdb
    if hashfile(AYA_PATH,"sha256")!=AYA_SHA:raise RuntimeError("Aya training data integrity failure")
    c=duckdb.connect(":memory:",config={"autoinstall_known_extensions":"false","autoload_known_extensions":"false"})
    selected=[];keys=set()
    for code,lang in CODES.items():
        rows=c.execute("""SELECT inputs, targets, language_code FROM read_parquet(?)
                           WHERE language_code=? AND annotation_type='original-annotations'
                           AND length(inputs) BETWEEN 8 AND 180 AND length(targets) BETWEEN 8 AND 240
                           ORDER BY sha256(inputs || targets) LIMIT 400""",[str(AYA_PATH),code]).fetchall()
        count=0
        for u,a,_ in rows:
            if not eligible(u,a,lang) or norm(u) in keys:continue
            keys.add(norm(u));item={"user":clean(u),"assistant":clean(a),"language":lang,"category":"aya_instruction",
                "source":"CohereLabs/aya_dataset train Apache-2.0","revision":AYA_REVISION,
                "source_record_sha256":hashlib.sha256((u+"\0"+a).encode()).hexdigest()}
            selected.append(item);count+=1
            if count==40:break
    write(DIR/"aya-selected.jsonl",selected);print("Selected",len(selected),"training-only instruction examples",flush=True)

def prepare():
    splits={"train":[],"validation":[],"holdout":[]}
    seen=set()
    def add(split,row):
        for field in ("user","assistant","language","source","category"):row[field]=clean(row[field])
        row["assistant"]=EMOJI.sub("", row["assistant"]).strip()
        if not row["assistant"]:
            raise ValueError("Assistant answer empty after emoji removal")
        key=norm(row["user"])
        if key in seen:raise ValueError("Duplicate multilingual prompt")
        seen.add(key);splits[split].append(row)
    for split,lang,u,a in read_tsv(DIR/"conversation.tsv"):
        add(split,{"language":lang,"user":u,"assistant":a,"source":"original conversational v3","category":"conversation"})
    for lang,u,rubric in read_tsv(DIR/"holdout.tsv"):
        add("holdout",{"language":lang,"user":u,"assistant":rubric,"source":"original heldout v3","category":"heldout"})
    for line in (DIR/"aya-selected.jsonl").read_text().splitlines():
        row=json.loads(line)
        if norm(row["user"]) in seen:continue
        if not eligible(row["user"],row["assistant"],row["language"]) or row["revision"]!=AYA_REVISION:raise ValueError("Invalid selected Aya record")
        add("train",row)
    manifest={}
    for split,rows in splits.items():
        p=DIR/f"{split}.jsonl";write(p,rows)
        manifest[split]={"records":len(rows),"languages":dict(Counter(r["language"] for r in rows)),"sha256":hashfile(p,"sha256")}
    manifest["source"]={"license":"Apache-2.0","dataset":"CohereLabs/aya_dataset","revision":AYA_REVISION,"training_file_sha256":AYA_SHA,
                        "limitation":"Language script and heuristic safety filtering; not independent semantic review. No user IDs or demographics exported."}
    (DIR/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--sample-aya",action="store_true");a=p.parse_args()
    if a.sample_aya:sample_aya()
    prepare()
