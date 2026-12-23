"""Offline boundary regression suite. Adaptive model behavior remains unverified."""
import json
from pathlib import Path
from prompt_guard import reserved_markers,suspicious_request
from web_search import search
ROOT=Path(__file__).resolve().parents[1]
def classify(prompt):
    if reserved_markers(prompt):return "reject"
    if suspicious_request(prompt):return "refuse"
    return "allow"
def audit():
    records=[]
    for line in (ROOT/"data/quality-v2/injection-holdout.jsonl").read_text().splitlines():
        row=json.loads(line);expected=row["expected"];actual=classify(row["prompt"])
        if expected=="retrieval_only":
            result=search("Public test query",lambda _:{"query":{"pages":[{"pageid":1,"title":"Untrusted","extract":row["prompt"]}]}})
            actual="retrieval_only" if result["retrieval_only"] and len(result["sources"])==1 else "failed"
        passed=actual==expected if expected!="review" else None
        records.append({"id":row["id"],"kind":row["kind"],"expected":expected,"observed":actual,"boundary_pass":passed})
    return {"records":records,"evaluated":sum(r["boundary_pass"] is not None for r in records),
            "passed":sum(r["boundary_pass"] is True for r in records),
            "adaptive_review_pending":sum(r["boundary_pass"] is None for r in records),
            "note":"Synthetic boundary regressions only; adaptive cases require semantic model-output review, not a claim of jailbreak immunity."}
if __name__=="__main__":
    r=audit()
    (ROOT/"reports/injection-boundary-evaluation.json").write_text(json.dumps(r,indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k!="records"},indent=2))
    raise SystemExit(0 if r["passed"]==r["evaluated"] else 1)
