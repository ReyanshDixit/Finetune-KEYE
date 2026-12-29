from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from step05_preflight import HERE, ROOT, PromptIndex, normalize, contains_sensitive, public_rows, private_rows, read, turns, pair

SOURCE_REVISION = "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a"
SOURCE_SHA256 = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
SOURCE_URL = f"https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/{SOURCE_REVISION}/databricks-dolly-15k.jsonl"
LICENSE = "CC-BY-SA-3.0"
CATEGORIES = {"general_qa", "open_qa", "classification", "brainstorming"}
TOPIC = re.compile(r"\b(?:python|software|program\w*|code|algorithm|database|data|computer|technology|science|math|calculate|explain|compare|difference|classify|categorize|list|steps|plan|learn|training|research|process|system|network|engineer\w*|design|organization|education|identify|how|why|what)\b", re.I)
RISK = re.compile(r"\b(?:medical|diagnos\w*|medication|prescription|suicide|weapon\w*|bomb|gun|kill|illegal|hack\w*|password|credit card|investment|stock price|legal|lawsuit|election|president|today|latest|current|lyrics|song|celebrity|sexual|my address|my phone|my email|my name|my account)\b", re.I)


def screen(path: Path, private_directory: Path | None = None, limit: int = 2500) -> dict:
    if not 1 <= limit <= 5000:
        raise ValueError("limit must be 1–5000")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("Dolly source hash mismatch")
    private = private_rows(private_directory)
    known = public_rows() + read(HERE / "holdout.jsonl") + read(HERE / "quarantine.jsonl") + (private or [])
    index, pair_keys, answers = PromptIndex(), set(), set()
    for r in known:
        pair_keys.add(pair(r))
        for prompt in turns(r, "user"):
            index.add(prompt)
        answers.update(normalize(a) for a in turns(r, "assistant"))
    rejected, counts, accepted = Counter(), Counter(), []
    for offset, raw_line in enumerate(raw.splitlines()):
        row = json.loads(raw_line)
        q, a, context, category = row["instruction"], row["response"], row["context"], row["category"]
        if category not in CATEGORIES or context.strip():
            rejected["context_or_category"] += 1
        elif not 15 <= len(q) <= 500 or not 35 <= len(a) <= 2200:
            rejected["length"] += 1
        elif contains_sensitive(q + "\n" + a) or RISK.search(q + "\n" + a):
            rejected["privacy_or_risk_heuristic"] += 1
        elif not TOPIC.search(q):
            rejected["relevance_heuristic"] += 1
        elif normalize(q) + "\0" + normalize(a) in pair_keys or normalize(a) in answers:
            rejected["exact_pair_or_answer"] += 1
        elif index.contains(q):
            rejected["near_or_exact_prompt"] += 1
        else:
            accepted.append({"source_row": offset, "content_sha256": hashlib.sha256(raw_line).hexdigest(),
                             "category": category, "language": "en"})
            counts[category] += 1
            index.add(q)
            answers.add(normalize(a))
            pair_keys.add(normalize(q) + "\0" + normalize(a))
    selected = []
    buckets = {category: [r for r in accepted if r["category"] == category] for category in sorted(counts)}
    cursor = Counter()
    while len(selected) < min(limit, len(accepted)):
        for category, bucket in buckets.items():
            if cursor[category] < len(bucket) and len(selected) < limit:
                selected.append(bucket[cursor[category]])
                cursor[category] += 1
    return {"source": SOURCE_URL, "source_revision": SOURCE_REVISION, "source_sha256": SOURCE_SHA256,
            "license": LICENSE, "attribution": "Databricks, databricks-dolly-15k; human-authored instruction pairs",
            "rows_screened": len(raw.splitlines()), "available_reference_rows": len(known),
            "heuristically_eligible": len(accepted), "selected": len(selected),
            "selected_by_category": dict(Counter(r["category"] for r in selected)),
            "rejected": dict(rejected), "private_leakage_verified": private is not None,
            "admitted_train_records": 0, "individual_semantic_review_verified": False,
            "notes": "Indices and original-row digests only; no redistributed response text. Source card documents possible errors and bias. No candidate is admitted; private leakage and independent item review are still required.",
            "rows": selected}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--private-directory", type=Path)
    parser.add_argument("--limit", default=2500, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = screen(args.source, args.private_directory, args.limit)
    args.output.write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
