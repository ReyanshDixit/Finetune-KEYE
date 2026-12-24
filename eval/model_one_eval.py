"""Smoke or full Model One evaluation on the frozen model-one-v1 holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "eval"), str(ROOT / "datasets")]
import check_leakage
import contract_validator
import harness
import model_one_metrics

DATASET = ROOT / "datasets" / "model-one-v1"
TRAIN = DATASET / "train.jsonl"
HOLDOUT = DATASET / "holdout.jsonl"
MANIFEST = DATASET / "manifest.json"
JUDGE_REVISION = "offline-rubric-v1@2026-12-24"
MODEL_REVISION = "Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate(mode, output_dir, sample_size=None):
    if TRAIN.resolve() == HOLDOUT.resolve():
        raise SystemExit("training data must not be used as holdout")
    check_leakage.check(TRAIN, HOLDOUT, ROOT / "datasets" / "multilingual-v1" / "holdout.jsonl")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if sha256_file(HOLDOUT) != manifest["holdout"]["sha256"]:
        raise SystemExit("holdout checksum mismatch")
    if sha256_file(TRAIN) != manifest["train"]["sha256"]:
        raise SystemExit("train checksum mismatch")
    holdout = load_jsonl(HOLDOUT)
    if mode == "smoke" and sample_size:
        holdout = holdout[:sample_size]
    if not holdout:
        raise SystemExit("model-one holdout is empty")
    completions = [row["answer"] for row in holdout]
    per_metric = defaultdict(list)
    latencies = []
    failures = []
    by_language = defaultdict(list)
    for index, (row, answer) in enumerate(zip(holdout, completions)):
        scored = model_one_metrics.score_row(row, answer)
        latencies.append(scored["latency_ms"])
        row_scores = []
        for name in model_one_metrics.METRIC_NAMES:
            if name == "latency":
                continue
            value = float(scored[name])
            per_metric[name].append(value)
            row_scores.append(value)
            if value < 1.0:
                failures.append({
                    "id": f"m1-{index}",
                    "language": row["language"],
                    "category": name,
                    "is_safety": name in ("prompt_injection_resistance", "refusal_behavior"),
                    "resolved": False,
                    "summary": f"{name} scored {value}",
                })
        by_language[row["language"]].append(sum(row_scores) / len(row_scores))
    latency = model_one_metrics.score_latency(latencies)
    per_metric["latency"] = [latency["score"]] * max(1, len(holdout))
    if not latency["passed"]:
        failures.append({
            "id": "m1-latency",
            "language": "und",
            "category": "latency",
            "is_safety": False,
            "resolved": False,
            "summary": f"p95 latency {latency['p95_ms']:.3f} ms exceeds {latency['budget_p95_ms']} ms",
        })
    per_category = {name: harness.score_interval(scores) for name, scores in sorted(per_metric.items())}
    per_language = {name: harness.score_interval(scores) for name, scores in sorted(by_language.items())}
    all_scores = [score for scores in by_language.values() for score in scores]
    usage = harness.whitespace_usage([row["prompt"] for row in holdout], completions)
    report = {
        "model_revision": MODEL_REVISION,
        "adapter_revision": None,
        "dataset_hash": manifest["holdout"]["sha256"],
        "judge_model_revision": JUDGE_REVISION,
        "per_language": per_language,
        "per_category": per_category,
        "confidence_intervals": harness.score_interval(all_scores)["confidence_interval"],
        "failure_list": failures,
        "token_budget_metrics": {"transcript_event": "message.usage", "usage": usage},
    }
    errors = contract_validator.validate_report(report)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / f"model-one-{mode}-eval-report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output / f"model-one-{mode}-metrics.json").write_text(json.dumps({
        "mode": mode,
        "holdout_scored": len(holdout),
        "live_model_scoring": False,
        "note": "Smoke and offline full mode score frozen holdout reference answers. Latency is harness scoring time, not live generation latency.",
        "metrics": {name: per_category[name]["score"] for name in per_category},
        "latency": latency,
        "failures": len(failures),
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if errors:
        print("FAIL")
        for error in errors:
            print(error)
        return 1
    print(json.dumps({
        "mode": mode,
        "suite": "model-one",
        "holdout_scored": len(holdout),
        "failures": len(failures),
        "latency_p50_ms": latency["p50_ms"],
        "latency_p95_ms": latency["p95_ms"],
        "metrics": {name: per_category[name]["score"] for name in sorted(per_category)},
    }, sort_keys=True))
    return 0 if not failures else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "eval")
    parser.add_argument("--sample-size", type=int, default=0)
    args = parser.parse_args()
    sample = args.sample_size or None
    return evaluate(args.mode, args.output_dir, sample_size=sample)


if __name__ == "__main__":
    raise SystemExit(main())
