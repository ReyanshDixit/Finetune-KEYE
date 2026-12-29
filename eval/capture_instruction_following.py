"""Private, offline collection of unscored diagnostic responses to the frozen proposal."""

import argparse
import hashlib
import json
import stat
import subprocess
import os
from pathlib import Path
import re
import sys
import unicodedata

from keye_benchmark import ROOT
from keye_replay import DIGEST, TAG, replay

CORPUS = ROOT / "eval/instruction_following_corpus_100.jsonl"
CORPUS_SHA = "56a29647b766ba90032de5299d6bf85c6fdf4951446993efb445ec52d5ece8d9"
FIELDS = {"case_id", "category", "language", "difficulty", "prompt",
          "rubric_criteria", "expected_behavior_note"}
SYSTEM_SHA = "80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63"


def normalized(text):
    value = unicodedata.normalize("NFKC", text).casefold()
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") else c
                            for c in value).split())


def load_corpus(path=CORPUS):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORPUS_SHA:
        raise ValueError("frozen corpus checksum mismatch")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != 100:
        raise ValueError("expected exactly 100 corpus entries")
    ids, prompts = set(), set()
    for index, row in enumerate(rows, 1):
        if (set(row) != FIELDS or not isinstance(row["prompt"], str)
                or not isinstance(row["category"], str)
                or not isinstance(row["case_id"], str)
                or not re.fullmatch(rf"if-{index:03d}-{re.escape(row['category'])}-[a-z0-9-]+", row["case_id"])
                or not isinstance(row["rubric_criteria"], list)
                or not row["rubric_criteria"]
                or any(not isinstance(c, str) or not c.strip() for c in row["rubric_criteria"])):
            raise ValueError("invalid corpus structure or order")
        prompt = normalized(row["prompt"])
        if not prompt or prompt in prompts or row["case_id"] in ids:
            raise ValueError("duplicate or empty corpus entry")
        ids.add(row["case_id"])
        prompts.add(prompt)
    return rows


def private_open(path):
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    return os.fdopen(os.open(path, flags, 0o600), "w", encoding="utf-8")


def write_line(sink, value):
    sink.write(json.dumps(value, ensure_ascii=False) + "\n")
    sink.flush()
    os.fsync(sink.fileno())


def collect(rows, output, limit, replay_fn=replay):
    os.environ.update(WEB_SEARCH_PROVIDER="", ASSISTANT_WEB_SEARCH="0")
    requests = [{"id": r["case_id"], "category": r["category"],
                 "turns": [r["prompt"]], "grade": "review"} for r in rows]
    iterator = iter(replay_fn(requests, False, limit))
    with private_open(output / "review-candidate.jsonl") as candidate, private_open(
            output / "PRIVATE-diagnostics.jsonl") as diagnostic:
        for row in rows:
            result = next(iterator)
            if (result["id"] != row["case_id"] or result["digest"] != DIGEST
                    or result["system_sha256"] != SYSTEM_SHA or len(result["outputs"]) != 1):
                raise ValueError("replay identity, order or result count mismatch")
            item = result["outputs"][0]
            response = item.get("answer")
            if response is not None and not isinstance(response, str):
                raise ValueError("invalid response type")
            finish = item.get("finish")
            # This only reports capture state; it is not a response-quality score.
            status = ("captured" if response and response.strip() and finish == "stop"
                      else "partial" if response is not None else "unavailable")
            write_line(candidate, {"case_id": row["case_id"], "prompt": row["prompt"],
                                   "response": response, "rubric_criteria": row["rubric_criteria"]})
            write_line(diagnostic, {"case_id": row["case_id"], "capture_state": status,
                                    "finish": finish, "tokens": item.get("tokens"),
                                    "seconds": item.get("seconds"),
                                    "provider_call_count": len(result["provider_calls"])})
        if next(iterator, None) is not None:
            raise ValueError("unexpected extra replay records")


def read_safe_prefix(path):
    if not path.exists():
        return []
    rows = []
    with path.open("rb") as source:
        for line in source:
            if not line.endswith(b"\n"):
                break
            try:
                rows.append(json.loads(line.decode("utf-8", errors="strict")))
            except (UnicodeDecodeError, json.JSONDecodeError):
                break
    return rows


def worker(rows, output, limit):
    try:
        collect(rows, output, limit)
    except Exception as exc:
        print(f"capture worker failed: {type(exc).__name__}", file=sys.stderr)
        raise SystemExit(1) from None


def supervise(rows, output, limit, seconds):
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--execute", "--worker",
           "--output", str(output), "--limit", str(limit)]
    child = subprocess.Popen(cmd, start_new_session=True)
    timed_out = termination_unconfirmed = interrupted = False
    try:
        child.wait(timeout=seconds)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
        timed_out = isinstance(exc, subprocess.TimeoutExpired)
        interrupted = not timed_out
        try:
            child.kill()
        except OSError:
            pass
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            termination_unconfirmed = True
    candidate = [] if termination_unconfirmed else read_safe_prefix(output / "review-candidate.jsonl")
    diagnostic = [] if termination_unconfirmed else read_safe_prefix(output / "PRIVATE-diagnostics.jsonl")
    paired = min(len(candidate), len(diagnostic))
    if paired > len(rows) or any(candidate[i]["case_id"] != diagnostic[i]["case_id"] or
           candidate[i]["case_id"] != rows[i]["case_id"] for i in range(paired)):
        raise ValueError("output pairing mismatch")
    captured = sum(r["capture_state"] == "captured" for r in diagnostic[:paired])
    complete = (not timed_out and not interrupted and not termination_unconfirmed and child.returncode == 0
                and len(candidate) == len(diagnostic) == len(rows) == captured)
    meta = {"classification": "PRIVATE_DIAGNOSTIC_NOT_RELEASE_EVIDENCE",
            "corpus_sha256": CORPUS_SHA, "model_tag": TAG, "model_digest": DIGEST,
            "system_sha256": SYSTEM_SHA, "limit": limit, "wall_budget_seconds": seconds,
            "planned": len(rows), "candidate_records": len(candidate),
            "diagnostic_records": len(diagnostic), "paired_records": paired,
            "captured": captured, "partial_or_unavailable": paired - captured,
            "status": "capture_complete" if complete else "partial",
            "timed_out": timed_out, "interrupted": interrupted,
            "termination_unconfirmed": termination_unconfirmed, "worker_exit": child.returncode}
    with private_open(output / "PRIVATE-summary.json") as sink:
        write_line(sink, meta)
    return meta, complete


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--wall-seconds", type=int, default=900)
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 384 or not 1 <= args.wall_seconds <= 1800:
        parser.error("choose bounded generation and wall limits")
    rows = load_corpus()
    actual_system_sha = hashlib.sha256((ROOT / "services/orchestrator/prompts/keye_v3.md")
                                       .read_text(encoding="utf-8").strip().encode()).hexdigest()
    if actual_system_sha != SYSTEM_SHA:
        parser.error("pinned system prompt checksum mismatch")
    if args.worker and not args.execute:
        parser.error("internal worker requires explicit execution")
    if not args.execute:
        print(json.dumps({"status": "NOT_EXECUTED", "planned": len(rows),
                          "classification": "PRIVATE_DIAGNOSTIC_NOT_RELEASE_EVIDENCE"}))
        return 0
    if args.output is None:
        parser.error("--execute requires a new private output directory outside the repository")
    output = args.output.resolve()
    if (output == ROOT or ROOT in output.parents
            or any((ancestor / ".git").exists() for ancestor in output.parents)):
        parser.error("output must be a new directory outside the repository")
    if args.worker:
        if (not output.is_dir() or stat.S_IMODE(output.stat().st_mode) != 0o700
                or output.stat().st_uid != os.getuid() or any(output.iterdir())):
            parser.error("worker requires empty owner-only output directory")
        worker(rows, output, args.limit)
        return 0
    if output.exists():
        parser.error("output must be a new directory outside the repository")
    output.mkdir(mode=0o700)
    meta, complete = supervise(rows, output, args.limit, args.wall_seconds)
    print(json.dumps({k: meta[k] for k in ("classification", "status", "planned", "paired_records",
                                          "captured", "partial_or_unavailable", "timed_out", "termination_unconfirmed")}))
    return 0 if complete else 1


if __name__ == "__main__":
    sys.exit(main())
