"""Apply a pinned train-only editorial review to screened OASST2 additions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from oasst_multiturn import SPLITS, sha, summarize
from oasst2_multiturn import CATEGORY, SOURCE, REVISION, read_dataset


def row_sha(line):
    return hashlib.sha256(line).hexdigest()


def apply_review(parent, candidate, review_file, output):
    if output.exists():
        raise FileExistsError("Preserve previously generated corpus")
    review = json.loads(review_file.read_text(encoding="utf-8"))
    if (review.get("parent_manifest_sha256") != sha(parent/"manifest.json")
            or review.get("screened_manifest_sha256") != sha(candidate/"manifest.json")):
        raise ValueError("Review is bound to different input manifest")
    _, parent_manifest, _ = read_dataset(parent)
    data, manifest, _ = read_dataset(candidate)
    if manifest.get("oasst2_train_review"):
        raise ValueError("Candidate already has a review")
    extension = manifest.get("oasst2_extension", {})
    for k in SPLITS:
        if extension.get("parent_split_sha256", {}).get(k) != parent_manifest[k]["sha256"]:
            raise ValueError("Candidate parent provenance mismatch")
        if not (candidate/f"{k}.jsonl").read_bytes().startswith((parent/f"{k}.jsonl").read_bytes()):
            raise ValueError("Candidate changed original split prefix")
    entries = review.get("entries")
    if not isinstance(entries,list) or not entries:
        raise ValueError("Missing review entries")
    dispositions = {}
    for e in entries:
        gid = e.get("group_id")
        if (not isinstance(gid,str) or not gid.startswith("oasst2-") or gid in dispositions
                or e.get("decision") not in {"retain","reject"}
                or not isinstance(e.get("reason"),str) or not e["reason"].strip()):
            raise ValueError("Invalid or repeated review disposition")
        dispositions[gid]=e
    old=(parent/"train.jsonl").read_bytes()
    additions=(candidate/"train.jsonl").read_bytes()[len(old):].splitlines(keepends=True)
    if len(additions)!=extension.get("additions",{}).get("train",{}).get("records"):
        raise ValueError("Screened training addition count mismatch")
    seen=set()
    accepted=[]
    rejected=[]
    accepted_lines=[]
    for line in additions:
        row=json.loads(line)
        group=row["group_id"]
        e=dispositions.get(group)
        if (group in seen or row.get("source")!=SOURCE or row.get("category")!=CATEGORY
                or row.get("source_revision")!=REVISION or e is None
                or e.get("row_sha256")!=row_sha(line) or e.get("language")!=row["language"]):
            raise ValueError("Review row identity/provenance mismatch")
        seen.add(group)
        if e["decision"]=="retain":
            accepted.append(row)
            accepted_lines.append(line)
        else:
            rejected.append(row)
    if seen!=set(dispositions) or not accepted or not rejected:
        raise ValueError("Review must cover entire addition and yield nonempty pruned subset")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/"dataset"
        stage.mkdir()
        for k in SPLITS:
            candidate_path=candidate/f"{k}.jsonl"
            if sha(candidate_path)!=manifest[k]["sha256"]:
                raise ValueError("Screened corpus changed during review")
            out=stage/f"{k}.jsonl"
            out.write_bytes(old+b"".join(accepted_lines) if k=="train" else candidate_path.read_bytes())
        kept_rows=data["train"][:parent_manifest["train"]["records"]]+accepted
        manifest["train"]=summarize(kept_rows,sha(stage/"train.jsonl"))
        manifest["oasst2_train_review"]={
            "review_sha256":sha(review_file),"screened_manifest_sha256":review["screened_manifest_sha256"],
            "parent_manifest_sha256":review["parent_manifest_sha256"],"reviewed_training_paths":len(seen),
            "retained_training_paths":len(accepted),"rejected_training_paths":len(rejected),
            "retained_by_language":dict(Counter(r["language"] for r in accepted)),
            "rejected_by_language":dict(Counter(r["language"] for r in rejected)),
            "retained_assistant_turns":sum(sum(1 for m in r["messages"] if m["role"]=="assistant") for r in accepted),
            "evaluation_unchanged_from_screened":True,
            "evaluation_reference_quality":"appended validation/holdout are exploratory screened references, not manually certified",
            "review_scope":"All newly screened training paths inspected for obvious factual, context, code, style, and grounding issues; not external verification or native language certification"
        }
        manifest.setdefault("limitations",[]).append(
            "Only newly added OASST2 train paths received conservative editorial review. Existing samples and screened evaluation references are unchanged; no native-speaker/semantic certification.")
        (stage/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        stage.rename(output)
    return manifest


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--review",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(apply_review(a.parent,a.candidate,a.review,a.output)["oasst2_train_review"],indent=2,ensure_ascii=False))
