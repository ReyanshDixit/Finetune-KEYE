"""Versioned expanded SFT data and frozen candidate holdout; no promotion on heuristic scores."""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter
from prepare import DATA, clean, norm, read_records
from prompt_system import classical_messages
ROOT=Path(__file__).resolve().parents[1]
DIR=DATA/"quality-v2"
SOURCES={"original":"original-synthetic-v2",
         "MDN":"https://developer.mozilla.org/en-US/docs/Web/JavaScript/Guide/Grammar_and_types",
         "OWASP":"https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html",
         "SQLite":"https://sqlite.org/wal.html",
         "Python":"https://docs.python.org/3/tutorial/floatingpoint.html"}

def records(path):
    with path.open(encoding="utf-8",newline="") as f:
        yield from csv.reader(f,delimiter="\t",quoting=csv.QUOTE_NONE)

def write(path,rows):
    prepared=[]
    for row in rows:
        item=dict(row)
        item["messages"]=classical_messages(item["user"], item["assistant"], snapshot=True)
        prepared.append(item)
    path.write_text("".join(json.dumps(r,sort_keys=True,ensure_ascii=False)+"\n" for r in prepared))

def prepare_v2():
    sets={key:read_records(DATA/f"{key}.jsonl") for key in ("train","validation")}
    old_holdout=read_records(DATA/"test.jsonl")+read_records(DATA/"golden.jsonl")
    seen={norm(r["user"]) for rows in sets.values() for r in rows}|{norm(r["user"]) for r in old_holdout}
    added=Counter()
    def unique(row):
        for k in ("category","user","assistant","source"):
            row[k]=clean(row[k])
        key=norm(row["user"])
        if key in seen: raise ValueError("Duplicate prompt")
        seen.add(key)
        return row
    for split,category,user,assistant,source in records(DIR/"authoring.tsv"):
        sets[split].append(unique({"category":category,"user":user,"assistant":assistant.replace("\\n","\n"),
                                   "source":SOURCES[source]}));added[split]+=1
    holdout=[]
    for i,(category,user,assistant,any_terms,forbidden,rubric) in enumerate(records(DIR/"holdout.tsv"),1):
        row=unique({"id":f"V2-{i:02d}","category":category,"user":user,"assistant":assistant,
                    "source":"original-heldout-v2","any":any_terms.split("|"),"forbid":forbidden.split("|"),
                    "rubric":clean(rubric),"max_words":70})
        if category=="style": row["exact"]=assistant
        holdout.append(row)
    sets["holdout"]=holdout
    manifest={"added":dict(added),"old_holdout_excluded":len(old_holdout),"splits":{}}
    for split,rows in sets.items():
        target=DIR/f"{split}.jsonl";write(target,rows)
        manifest["splits"][split]={"records":len(rows),"sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
                                    "categories":dict(Counter(r["category"] for r in rows))}
    (DIR/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    print(json.dumps(manifest,indent=2))
if __name__=="__main__":
    prepare_v2()
