"""Prefer a verified revision, but never replace a passing draft with failing code."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

def select(draft, revised, repaired=None):
    if revised == "pass":
        return "revised"
    if repaired == "pass":
        return "repair"
    if draft == "pass":
        return "draft"
    return None

def summarize(functional, repair):
    index = {(r["id"], r["variant"], r["stage"]): r["verdict"]["status"]
             for r in functional["records"]}
    repair_index = {r["id"]: r["verdict"]["status"] for r in repair["records"]}
    rows = []
    for task, variant, stage in index:
        if stage != "draft":
            continue
        draft = index[(task, variant, "draft")]
        revised = index.get((task, variant, "revised"))
        repaired = repair_index.get(task) if variant == "tuned" else None
        choice = select(draft, revised, repaired)
        rows.append({"id": task, "variant": variant, "draft": draft, "revised": revised,
                     "repair": repaired, "accepted_stage": choice,
                     "verified": choice is not None})
    return {"records": rows, "note": "Selection is limited to recorded Python sandbox verdicts; not a production code approval."}

if __name__ == "__main__":
    folder = ROOT / "reports"
    report = summarize(json.loads((folder/"coder-functional.json").read_text()),
                       json.loads((folder/"coder-repair-verification.json").read_text()))
    (folder/"coder-verified-selection.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
