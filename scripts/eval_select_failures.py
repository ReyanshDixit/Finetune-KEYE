"""Pick the hardest eval failures, add at most 200 curated examples, and record the cycle delta."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "datasets"), str(ROOT / "eval")]
import check_leakage
import curate
import select_failures

DATASET = ROOT / "datasets" / "multilingual-v1"
REPORTS = ROOT / "reports"

def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(curate.canonical_jsonl(rows))

def rerun_eval(output_dir, mode="smoke"):
    completed = subprocess.run(
        [sys.executable, str(ROOT / "eval" / "run_eval.py"), "--mode", mode, "--output-dir", str(output_dir)],
        cwd=ROOT, check=False, capture_output=True, text=True,
    )
    return completed

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS)
    parser.add_argument("--cycle", type=int)
    parser.add_argument("--cap", type=int, default=select_failures.MAX_NEW_EXAMPLES)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--skip-rerun", action="store_true")
    args = parser.parse_args()
    if args.cap > select_failures.MAX_NEW_EXAMPLES:
        print(f"FAIL cap {args.cap} exceeds {select_failures.MAX_NEW_EXAMPLES}")
        return 1
    reports_dir = Path(args.reports_dir)
    report_path = Path(args.report) if args.report else select_failures.latest_report(reports_dir)
    before = select_failures.load_json(report_path)
    judge_path = report_path.with_name(report_path.name.replace("eval-report", "judge-records"))
    judge_records = select_failures.load_json(judge_path) if judge_path.is_file() else {}
    train = check_leakage.load_split(DATASET / "train.jsonl")
    holdout = check_leakage.load_split(DATASET / "holdout.jsonl")
    ranked = select_failures.rank_failures(before, judge_records, holdout)
    pool = select_failures.candidate_pool(train, holdout)
    selected = select_failures.select_examples(ranked, pool, train, holdout, cap=args.cap)
    cycle = args.cycle or select_failures.next_cycle_number(reports_dir)
    cycle_dir = ROOT / "datasets" / "cycles"
    write_jsonl(cycle_dir / f"cycle-{cycle}.jsonl", selected)
    after = before
    rerun = None
    if not args.skip_rerun:
        rerun = rerun_eval(reports_dir, mode=args.mode)
        after_path = reports_dir / f"phase1-{args.mode}-eval-report.json"
        if after_path.is_file():
            after = select_failures.load_json(after_path)
        if rerun.returncode != 0:
            print(rerun.stdout)
            print(rerun.stderr)
    cycle_report = select_failures.build_cycle_report(
        cycle, report_path, before, after, selected, ranked, cap=args.cap,
    )
    cycle_report["rerun_exit_code"] = None if rerun is None else rerun.returncode
    cycle_report["selected_path"] = f"datasets/cycles/cycle-{cycle}.jsonl"
    cycle_report["source_report"] = str(Path(report_path).resolve().relative_to(ROOT))
    out = reports_dir / f"cycle-{cycle}.json"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cycle_report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"cycle": cycle, "selected": len(selected), "path": str(out)}, sort_keys=True))
    return 0 if (rerun is None or rerun.returncode == 0) else rerun.returncode

if __name__ == "__main__":
    raise SystemExit(main())
