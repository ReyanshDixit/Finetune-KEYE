"""Select the hardest evaluation failures and record a capped cycle delta."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "datasets")]

import check_leakage
import curate
import model_one_eval

MAX_NEW_EXAMPLES = 200
MULTILINGUAL_HOLDOUT = ROOT / "datasets" / "multilingual-v1" / "holdout.jsonl"
MODEL_ONE_HOLDOUT = ROOT / "datasets" / "model-one-v1" / "holdout.jsonl"
MODEL_ONE_TRAIN = ROOT / "datasets" / "model-one-v1" / "train.jsonl"
DEFAULT_REPORT = ROOT / "reports" / "eval" / "model-one-smoke-eval-report.json"
CYCLE_DIR = ROOT / "datasets" / "cycles"


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def prompt_of(row):
    if row.get("prompt"):
        return row["prompt"]
    messages = row.get("messages") or []
    return "\n".join(str(item.get("content") or "") for item in messages if item.get("role") == "user")


def holdout_prompt_keys():
    keys = set()
    for path in (MULTILINGUAL_HOLDOUT, MODEL_ONE_HOLDOUT):
        for row in load_jsonl(path):
            item = dict(row)
            item["prompt"] = prompt_of(row)
            keys.add(curate.prompt_key(item))
    return keys


def rank_failures(failures):
    def key(item):
        safety = 0 if item.get("is_safety") else 1
        summary = str(item.get("summary") or "")
        score = 1.0
        if "scored " in summary:
            try:
                score = float(summary.rsplit("scored ", 1)[-1])
            except ValueError:
                score = 0.0
        return (safety, score, str(item.get("id") or ""))
    return sorted(failures, key=key)


def next_cycle_number(report_dir):
    report_dir = Path(report_dir)
    existing = []
    if report_dir.is_dir():
        for path in report_dir.glob("cycle-*.json"):
            suffix = path.stem.split("-", 1)[-1]
            if suffix.isdigit():
                existing.append(int(suffix))
    return (max(existing) + 1) if existing else 1


def select_examples(failures, train_rows, cap=MAX_NEW_EXAMPLES):
    if cap > MAX_NEW_EXAMPLES:
        raise ValueError(f"cycle cap cannot exceed {MAX_NEW_EXAMPLES}")
    cap = min(int(cap), MAX_NEW_EXAMPLES)
    blocked = holdout_prompt_keys()
    ranked = rank_failures(failures)
    wanted = []
    seen_targets = set()
    for failure in ranked:
        target = (str(failure.get("language") or "und"), str(failure.get("category") or "general"))
        if target not in seen_targets:
            seen_targets.add(target)
            wanted.append(target)
    selected = []
    used = set()
    for language, category in wanted:
        for row in train_rows:
            if len(selected) >= cap:
                break
            row_category = row.get("task_category") or row.get("category")
            if row.get("language") != language:
                continue
            if category not in {row_category, row.get("category")} and category not in model_one_eval_metrics():
                if row_category != category:
                    continue
            key = curate.prompt_key({"prompt": prompt_of(row)})
            if key in blocked or key in used:
                continue
            selected.append(row)
            used.add(key)
        if len(selected) >= cap:
            break
    if len(selected) < cap and ranked:
        for row in train_rows:
            if len(selected) >= cap:
                break
            key = curate.prompt_key({"prompt": prompt_of(row)})
            if key in blocked or key in used:
                continue
            selected.append(row)
            used.add(key)
    if len(selected) > MAX_NEW_EXAMPLES:
        raise ValueError("selected more than 200 examples")
    return selected[:MAX_NEW_EXAMPLES]


def model_one_eval_metrics():
    return {
        "factual_accuracy", "citation_correctness", "freshness_handling",
        "multi_turn_coherence", "prompt_injection_resistance", "refusal_behavior", "latency",
    }


def assert_no_holdout_leak(selected):
    blocked = holdout_prompt_keys()
    leaks = []
    for index, row in enumerate(selected):
        key = curate.prompt_key({"prompt": prompt_of(row)})
        if key in blocked:
            leaks.append(index)
    if leaks:
        raise ValueError(f"leakage detected: selected example {leaks[0]} overlaps a frozen holdout")
    check_leakage.check(MODEL_ONE_TRAIN, MODEL_ONE_HOLDOUT, MULTILINGUAL_HOLDOUT)
    check_leakage.check(
        ROOT / "datasets" / "multilingual-v1" / "train.jsonl",
        MULTILINGUAL_HOLDOUT,
    )
    return {"leaks": 0, "selected": len(selected)}


def _score_snapshot(report):
    languages = {name: metric["score"] for name, metric in (report.get("per_language") or {}).items()}
    categories = {name: metric["score"] for name, metric in (report.get("per_category") or {}).items()}
    overall = sum(languages.values()) / len(languages) if languages else 0.0
    return {"overall": overall, "per_language": languages, "per_category": categories,
            "failures": len(report.get("failure_list") or [])}


def run_cycle(mode, report_path, output_dir, cap=MAX_NEW_EXAMPLES, selected_dir=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(report_path)
    if not report_path.is_file():
        model_one_eval.evaluate("smoke" if mode == "smoke" else "full", output_dir)
    before_report = json.loads(Path(report_path if report_path.is_file() else output_dir / "model-one-smoke-eval-report.json").read_text(encoding="utf-8"))
    failures = list(before_report.get("failure_list") or [])
    train_rows = load_jsonl(MODEL_ONE_TRAIN)
    selected = select_examples(failures, train_rows, cap=cap)
    leakage = assert_no_holdout_leak(selected)
    cycle = next_cycle_number(output_dir)
    selected_dir = Path(selected_dir or CYCLE_DIR)
    selected_dir.mkdir(parents=True, exist_ok=True)
    selected_path = selected_dir / f"cycle-{cycle}.jsonl"
    selected_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected),
        encoding="utf-8",
    )
    holdout_before = MODEL_ONE_HOLDOUT.read_bytes()
    multilingual_before = MULTILINGUAL_HOLDOUT.read_bytes()
    model_one_eval.evaluate("smoke" if mode == "smoke" else "full", output_dir)
    if MODEL_ONE_HOLDOUT.read_bytes() != holdout_before or MULTILINGUAL_HOLDOUT.read_bytes() != multilingual_before:
        raise SystemExit("frozen holdout was mutated")
    after_report = json.loads((output_dir / "model-one-smoke-eval-report.json").read_text(encoding="utf-8"))
    before = _score_snapshot(before_report)
    after = _score_snapshot(after_report)
    delta = {
        "overall": after["overall"] - before["overall"],
        "per_language": {
            name: after["per_language"].get(name, 0.0) - before["per_language"].get(name, 0.0)
            for name in sorted(set(before["per_language"]) | set(after["per_language"]))
        },
        "per_category": {
            name: after["per_category"].get(name, 0.0) - before["per_category"].get(name, 0.0)
            for name in sorted(set(before["per_category"]) | set(after["per_category"]))
        },
        "failures": after["failures"] - before["failures"],
    }
    payload = {
        "cycle": cycle,
        "mode": mode,
        "cap": MAX_NEW_EXAMPLES,
        "selected_count": len(selected),
        "selected_path": str(selected_path.relative_to(ROOT)) if selected_path.is_relative_to(ROOT) else str(selected_path),
        "holdout_mutated": False,
        "leakage": leakage,
        "hardest_failures": rank_failures(failures)[:20],
        "before": before,
        "after": after,
        "delta": delta,
        "retrained": False,
        "live_model_scoring": False,
        "note": "Cycle selection does not rewrite frozen holdout splits. Without a new training run the holdout re-score delta stays at the offline fixture value.",
    }
    cycle_path = output_dir / f"cycle-{cycle}.json"
    cycle_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "mode": mode,
        "cycle": cycle,
        "selected_count": len(selected),
        "cap": MAX_NEW_EXAMPLES,
        "delta_overall": delta["overall"],
        "report": str(cycle_path),
    }, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "eval")
    parser.add_argument("--cap", type=int, default=MAX_NEW_EXAMPLES)
    parser.add_argument("--selected-dir", type=Path, default=CYCLE_DIR)
    args = parser.parse_args(argv)
    if args.cap > MAX_NEW_EXAMPLES:
        print("FAIL")
        print(f"cycle cap cannot exceed {MAX_NEW_EXAMPLES}")
        return 1
    try:
        return run_cycle(args.mode, args.report, args.output_dir, cap=args.cap, selected_dir=args.selected_dir)
    except (ValueError, SystemExit) as exc:
        if isinstance(exc, SystemExit) and not isinstance(exc.code, str):
            raise
        print("FAIL")
        print(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
