from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"eval"))
from step05_metrics import human_agreement


def review(ratings: Path, judge: Path) -> dict:
    report=json.loads(judge.read_text())
    revision=report["judge_model_revision"]
    actual=[r for r in report["rows"] if r["control_label"] is None]
    if len(actual)<30 or len({r["id"] for r in actual})!=len(actual):
        raise ValueError("judge report must contain at least 30 unique actual model response ratings")
    samples={r["id"]:r for r in actual[:30]}
    items=[]
    with ratings.open(newline="",encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            ident=row.get("Case ID","").strip()
            if ident not in samples:
                raise ValueError("unknown review case ID")
            if row.get("Human rating (0 or 1)","").strip() not in {"0","1"}:
                raise ValueError(f"{ident}: a human rating of 0 or 1 is required")
            reviewer=row.get("Reviewer alias","").strip()
            if not reviewer or len(reviewer)>64 or "@" in reviewer:
                raise ValueError(f"{ident}: use an anonymous reviewer alias")
            label=samples[ident]["judge_label"]
            if label not in {"PASS","FAIL"}:
                raise ValueError(f"{ident}: judge abstained; calibration incomplete")
            answer=samples[ident]["candidate"]
            format_pass=bool(answer.strip()) and len(answer.strip().splitlines())==1
            items.append({"id":ident,"human_score":row["Human rating (0 or 1)"].strip()=="1",
                          "judge_score":label=="PASS" and format_pass,"raw_judge_score":label=="PASS",
                          "deterministic_format_pass":format_pass,"human_reviewer":reviewer,"judge_revision":revision})
    if set(x["id"] for x in items)!=set(samples) or len(items)!=30:
        raise ValueError("all 30 unique cases must have human ratings")
    return {"judge_model_revision":revision,"response_model_revision":report["supplied_response_model_revision"],
            "human_agreement":human_agreement(items,revision),
            "raw_judge_human_agreement":human_agreement([{**r,"judge_score":r["raw_judge_score"]} for r in items],revision),"records":items,
            "note":"Agreement applies only to the preselected first 30 matched responses of the specified model diagnostic; not a promotion decision."}


def main() -> int:
    p=argparse.ArgumentParser()
    p.add_argument("--ratings",type=Path,required=True)
    p.add_argument("--judge-report",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    result=review(a.ratings,a.judge_report)
    a.output.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result["human_agreement"],sort_keys=True))
    return 0


if __name__=="__main__":raise SystemExit(main())
