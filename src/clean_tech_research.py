"""Produce a reviewed, source-grounded technical QA candidate; never train."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from bs4 import BeautifulSoup
from datasketch import MinHash, MinHashLSH
from collect_tech_research import verify, sha
from snapshot_prompt import SYSTEM_PROMPT

PROMPT_SHA = "5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a"
PII = re.compile(r"(?i)\b[\w.+-]+@[\w.-]+\.[a-z]{2,}\b|\b(?:sk-|gh[pousr]_)[a-z0-9_-]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY|(?:password|api[_ -]?key|secret|access[_ -]?token)\s*[:=]\s*['\"]?[a-z0-9_-]{12,}|(?:\+\d{1,3}[ .-])?(?:\(\d{3}\)|\d{3})[ .-]\d{3}[ .-]\d{4}\b|\b\d{1,5}\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\s+(?:Street|Avenue|Road|Lane|Boulevard)\b")
TOXIC = re.compile(r"(?i)\b(?:kill yourself|racial slur|fuck you|piece of shit|worthless idiot|dumbass|go die)\b")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]")
BOILER = re.compile(r"(?i)^(?:cookie|accept all|sign in|log in|subscribe|advertis|navigation|table of contents|copyright|all rights reserved|follow us|join our|sponsor|click here|see also|read more|learn more|for more information|previous|next|back to top|note:|warning:)")
FORMAT = re.compile(r"(?m)^\s*(?:\|.*\||[-*+]\s|\d+\.\s|\.{2}\s|[=~^_-]{3,}\s*$|#{1,6}\s|<[^>]+>\s*$|\[!\w+\])")
def canonical(s):
    return " ".join(unicodedata.normalize("NFKC",s).casefold().split())

def hash_text(s):
    return sha(canonical(s).encode())

def shingles(s):
    s=canonical(s)
    # Character shingles handle non-space-delimited languages too.
    return {s[i:i+5].encode() for i in range(max(0,len(s)-4))}

def sig(s):
    m=MinHash(num_perm=64,seed=42)
    m.update_batch(list(shingles(s)))
    return m

class Index:
    def __init__(self):
        self.exact={}; self.texts={}; self.lsh=MinHashLSH(threshold=.70,num_perm=64)
    def lookup(self,s):
        k=hash_text(s)
        if k in self.exact:return self.exact[k]+"_exact"
        if len(canonical(s))<40:return None
        a=shingles(s)
        for key in sorted(self.lsh.query(sig(s))):
            b=shingles(self.texts[key][0])
            if len(a&b)/len(a|b)>=.85:return self.texts[key][1]+"_near"
        return None
    def add(self,s,origin):
        k=hash_text(s)
        if k in self.exact:return
        self.exact[k]=origin
        if len(canonical(s))>=40:
            self.texts[k]=(s,origin);self.lsh.insert(k,sig(s))

def messages(value):
    if isinstance(value,list):
        for v in value:yield from messages(v)
    elif isinstance(value,dict):
        if value.get("role") in {"user","assistant","tool"} and isinstance(value.get("content"),str):
            yield value["content"]
        else:
            for k,v in value.items():
                if k in {"messages","chosen","rejected","prompt","conversation","conversations","history","chosen_messages","rejected_messages"}:
                    if isinstance(v,str):yield v
                    else:yield from messages(v)
                elif k in {"user","assistant"} and isinstance(v,str):yield v

def load_baseline(roots,index):
    report=[]
    for root in roots:
        m=json.loads((root/"manifest.json").read_text())
        entries=m.get("system_prompt_migration",{}).get("files")
        if not entries:
            entries={k+".jsonl":v for k,v in m.get("splits",m).items()
                     if isinstance(v,dict) and "sha256" in v and "records" in v}
        # Migration inventory is authoritative where present.
        if not entries:raise ValueError("Unrecognized baseline manifest")
        count=0;files=[]
        for rel,e in sorted(entries.items()):
            p=root/rel
            if not p.is_file():
                # Reviewed/quarantine manifests may use split keys rather than filenames.
                p=root/(rel+".jsonl")
            if not p.is_file() or sha(p.read_bytes())!=e["sha256"]:
                raise ValueError(f"Baseline hash mismatch: {p}")
            rows=0
            for line in p.open(encoding="utf-8"):
                row=json.loads(line);rows+=1
                for s in messages(row):
                    if s.strip() and s!=SYSTEM_PROMPT:index.add(s,"existing")
            if rows!=e["records"]:raise ValueError(f"Baseline row count mismatch: {p}")
            count+=rows;files.append({"path":p.relative_to(root).as_posix(),"sha256":e["sha256"],"rows":rows})
        report.append({"snapshot":root.name,"manifest_sha256":sha((root/"manifest.json").read_bytes()),"rows":count,"files":files})
    return report

def paragraphs(raw, *, line_paragraphs=False):
    raw=re.sub(r"<!--.*?-->", "",raw,flags=re.S)
    raw=re.sub(r"(?ms)^\s*(?:```|~~~).*?^\s*(?:```|~~~)\s*$","\n\n",raw)
    raw=re.sub(r"(?m)^\s*!\[.*$","",raw)
    soup=BeautifulSoup(raw,"html.parser")
    for tag in soup(["script","style","nav","header","footer","aside","iframe","svg","img","button","form","pre","noscript"]):tag.decompose()
    # Retain plain Markdown; remove inline HTML and hyperlink markup.
    raw=soup.get_text()
    raw=re.sub(r"!\[[^\]]*\]\([^)]*\)","",raw)
    raw=re.sub(r"\[([^\]]+)\]\([^)]*\)",r"\1",raw)
    raw=re.sub(r"(?m)^\s*:[a-z]+:.*$","",raw)
    for block in re.split(r"\n" if line_paragraphs else r"\n\s*\n",raw):
        lines=[x.strip() for x in block.splitlines() if not FORMAT.match(x) and not BOILER.match(x.strip())]
        text=" ".join(" ".join(lines).split())
        if text:yield text

def filter_reason(s):
    if PII.search(s):return "pii_or_credential"
    if TOXIC.search(s):return "toxicity_heuristic"
    if EMOJI.search(s):return "emoji"
    if len(s)<65 or len(s)>1300 or len(s.split())<12:return "low_information_or_length"
    if not re.search(r"[.!?]$",s) or re.search(r"\.{3}|…|https?://|\bTODO\b|\[\[|\]\(|```|\$\$|\\(?:begin|end)\{",s):return "incomplete_or_markup"
    if s.count("`")%2 or s.count("[")!=s.count("]") or s.count("(")!=s.count(")"):return "broken_markup"
    if len(set(s.casefold().split()))/len(s.split())<.35:return "repetition"
    if BOILER.match(s):return "boilerplate"
    return None

def extract(raw):
    verify(raw)
    manifest=json.loads((raw/"manifest.json").read_text())
    stats=Counter();candidates=[]
    for e in manifest["documents"]:
        if e["kind"] not in {"technical_document","paper_fulltext"}:continue
        for s in paragraphs((raw/e["path"]).read_text(encoding="utf-8"),line_paragraphs=e["kind"]=="paper_fulltext"):
            stats["paragraphs_examined"]+=1
            reason=filter_reason(s)
            if reason:stats[reason]+=1;continue
            candidates.append({"id":sha((e["path"]+"\0"+s).encode()),"source":e["path"],"source_url":e["source_url"],"license":e["license"],"revision":e["revision"],"source_sha256":e["sha256"],"evidence":s,"evidence_sha256":sha(s.encode())})
    return candidates,stats

def display_answer(s):
    # Resolve documentation-specific cross-reference wrappers while preserving
    # the literal API symbol. The untouched excerpt remains in provenance.
    s=re.sub(r"\[`([^`]+)`\]",lambda m:"`"+m.group(1).lstrip("~")+"`",s)
    s=re.sub(r"``([^`]+)``",r"`\1`",s)
    return s

def run(raw,roots,review,output):
    if sha(SYSTEM_PROMPT.encode())!=PROMPT_SHA:raise ValueError("Wrong system prompt")
    index=Index();baseline=load_baseline(roots,index)
    candidates,stats=extract(raw)
    unique=[]
    for c in candidates:
        reason=index.lookup(c["evidence"])
        if reason:stats["chunk_"+reason]+=1;continue
        index.add(c["evidence"],"new");unique.append(c)
    reviewed=json.loads(review.read_text())
    byid={c["id"]:c for c in unique}
    qa_index=Index()
    # Cross-check questions/answers against the *existing* corpus as well.
    # A source excerpt itself is not a previous training row.
    rows={"train":[],"validation":[]};used=set();doc_splits={}
    for item in reviewed:
        c=byid.get(item["id"])
        if c is None:stats["review_chunk_unavailable_or_duplicate"]+=1;continue
        q=item["question"].strip();a=item["answer"].strip()
        if not q.endswith("?") or not a or a not in c["evidence"] or filter_reason(a) or PII.search(q) or TOXIC.search(q) or EMOJI.search(q):
            raise ValueError("Invalid reviewed QA: "+item["id"])
        if "papers/fulltext/" in c["source"] and not re.search(r"(?i)\b(?:paper|study|authors|researchers)\b",q):raise ValueError("Paper questions must attribute source claims")
        if c["id"] in used:raise ValueError("Repeated reviewed chunk")
        a=display_answer(a)
        for val in (q,a):
            reason=index.lookup(val)
            if reason and reason.startswith("existing"):break
            reason=qa_index.lookup(val)
            if reason:break
        else:
            split=item["split"]
            if split not in rows or doc_splits.setdefault(c["source"],split)!=split:raise ValueError("Source document split leakage")
            for val in (q,a):qa_index.add(val,"new")
            rows[split].append({"group_id":"tech-"+c["id"],"language":"en","category":"technical_qa","source":c["source_url"],"messages":[{"role":"system","content":SYSTEM_PROMPT},{"role":"user","content":q},{"role":"assistant","content":a}],"provenance":c,"training_eligible":False})
            used.add(c["id"]);continue
        stats["qa_"+reason]+=1
    if not all(rows.values()):raise ValueError("Empty reviewed split")
    output.mkdir(parents=True,exist_ok=False)
    splits={}
    for split,data in rows.items():
        p=output/(split+".jsonl")
        p.write_text("".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in data),encoding="utf-8")
        splits[split]={"rows":len(data),"sha256":sha(p.read_bytes()),"source_documents":len({r["provenance"]["source"] for r in data})}
    manifest={"status":"reviewed_candidate_not_training_approved","raw_manifest_sha256":sha((raw/"manifest.json").read_bytes()),"prompt_sha256":PROMPT_SHA,"review_sha256":sha(review.read_bytes()),"baseline":baseline,"baseline_distinct_texts":sum(v=="existing" for v in index.exact.values()),"unique_chunks":len(unique),"review_rows":len(reviewed),"screening":dict(stats),"splits":splits,"limitations":"Heuristic PII/toxicity and MinHash candidate retrieval are not exhaustive. Extracts are source-grounded, not independent fact checks. No GPU training or promotion."}
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2,sort_keys=True)+"\n")
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["candidates","clean"])
    p.add_argument("--raw",type=Path,default=Path("data/raw/tech_research"))
    p.add_argument("--baseline",type=Path,action="append",default=[])
    p.add_argument("--review",type=Path);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.mode=="candidates":
        c,s=extract(a.raw);a.output.write_text(json.dumps(c,ensure_ascii=False,indent=2));print(dict(s),len(c))
    else:
        if not a.baseline or not a.review:p.error("Baseline and review required")
        m=run(a.raw,a.baseline,a.review,a.output);print(json.dumps({k:v for k,v in m.items() if k!="baseline"},indent=2))
