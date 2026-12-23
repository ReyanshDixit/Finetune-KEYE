"""Run Python functional checks in independent containers; never on the host."""
import argparse
import json
from pathlib import Path
from code_sandbox import execute
from coding_data import readfile
ROOT=Path(__file__).resolve().parents[1]
def verification(repair=False):
    scenarios={r["id"]:r for r in readfile(ROOT/"data/coding/scenarios.jsonl") if r["split"]=="test" and r["language"]=="python"}
    out=[]
    if repair:
        report=json.loads((ROOT/"reports/coder-test-guided-repair.json").read_text())
        for row in report["records"]:
            result=execute(row["repair"]["content"],scenarios[row["id"]]["tests"])
            out.append({"id":row["id"],"previous_verdict":row["previous_verdict"],"verdict":result})
        target="coder-repair-verification.json"
    else:
        report=json.loads((ROOT/"reports/coder-generations.json").read_text())
        for row in report["records"]:
            if row["id"] not in scenarios: continue
            s=scenarios[row["id"]]
            if execute(s["solution"],s["tests"])["status"]!="pass":
                raise RuntimeError(f"Reference fixture failed for {row['id']}")
            for variant in ("base","tuned"):
                for stage in ("draft","revised"):
                    verdict=execute(row[variant][stage]["content"],s["tests"])
                    if verdict["status"]=="infrastructure_error":
                        raise RuntimeError("Sandbox infrastructure failure")
                    item={"id":row["id"],"variant":variant,"stage":stage,"verdict":verdict}
                    out.append(item);print(json.dumps(item),flush=True)
        target="coder-functional.json"
    (ROOT/"reports"/target).write_text(json.dumps({"records":out,"python_test_groups":len(scenarios),
        "note":"Only Python execution verified. Other languages require language-specific test harnesses."},indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repair",action="store_true")
    verification(p.parse_args().repair)
