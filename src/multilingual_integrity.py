"""Conservative near-duplicate and language-quality diagnostics; not semantic adjudication."""
import json
import unicodedata
from pathlib import Path
from multilingual_data import DIR
from prepare import norm

def ngrams(text,n=4):
    s=unicodedata.normalize("NFKC",norm(text))
    return {s[i:i+n] for i in range(max(0,len(s)-n+1))}
def overlap(a,b):
    if not a or not b:return 0.0
    return len(a&b)/len(a|b)
def rows(split):
    return [json.loads(l) for l in (DIR/f"{split}.jsonl").read_text().splitlines()]
def audit():
    train=rows("train");held=rows("holdout")+rows("validation")
    train_grams=[ngrams(r["user"]) for r in train];findings=[]
    for item in held:
        grams=ngrams(item["user"])
        scores=[overlap(grams,q) for q in train_grams]
        if not scores:continue
        i=max(range(len(scores)),key=scores.__getitem__)
        if scores[i]>=.65:
            findings.append({"heldout_prompt":item["user"],"training_prompt":train[i]["user"],"jaccard":scores[i]})
    sha=[row.get("source_record_sha256") for row in train if "source_record_sha256" in row]
    return {"train_records":len(train),"validation_and_holdout":len(held),"near_duplicate_threshold":.65,
            "near_duplicate_flags":findings,"aya_record_digests_unique":len(sha)==len(set(sha)),
            "note":"Character n-gram proximity is only a diagnostic. Paraphrase and semantic leakage can evade it; short greetings may legitimately overlap."}
if __name__=="__main__":
    report=audit()
    (DIR.parents[1]/"reports/multilingual-integrity.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps(report,indent=2,ensure_ascii=False))
