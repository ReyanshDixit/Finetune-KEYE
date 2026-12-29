from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from step05_public_pool import SOURCE_SHA256

SPOT_EXCLUSIONS = {
    8: "low_information",
    13: "incorrect_geometry",
    2: "questionable_hydration_claim",
    30: "time_sensitive_comparison",
}


def triage(source: Path, index: Path, expected_index_sha256: str, family_cap: int = 5) -> dict:
    if not 1 <= family_cap <= 10:
        raise ValueError("family cap must be between 1 and 10")
    raw, indexed = source.read_bytes(), index.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("source digest mismatch")
    if hashlib.sha256(indexed).hexdigest() != expected_index_sha256:
        raise ValueError("candidate index digest mismatch")
    lines = raw.splitlines()
    seen, counts, rejected, survivors = set(), Counter(), [], []
    for line in indexed.splitlines():
        entry = json.loads(line)
        offset = entry["source_row"]
        if type(offset) is not int or offset in seen or not 0 <= offset < len(lines):
            raise ValueError("invalid or repeated source offset")
        seen.add(offset)
        if hashlib.sha256(lines[offset]).hexdigest() != entry["content_sha256"]:
            raise ValueError("candidate row digest mismatch")
        q = json.loads(lines[offset])["instruction"]
        family = q.split(":", 1)[0].casefold().strip() if ":" in q else None
        cause = SPOT_EXCLUSIONS.get(offset)
        if not cause and family and counts[family] >= family_cap:
            cause = "template_family_cap"
        if cause:
            rejected.append({"source_row": offset, "reason": cause})
        else:
            survivors.append(offset)
            if family:
                counts[family] += 1
    return {"source_sha256": SOURCE_SHA256, "index_sha256": expected_index_sha256,
            "screened": len(seen), "family_cap": family_cap,
            "excluded": len(rejected), "excluded_by_reason": dict(Counter(r["reason"] for r in rejected)),
            "remaining_review_candidates": len(survivors), "remaining_source_rows": survivors,
            "excluded_rows": rejected, "admitted_train_records": 0,
            "individual_semantic_review_verified": False,
            "note": "Spot exclusions and lexical template families only; the remaining candidates are not individually reviewed or approved for training."}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = triage(args.source, args.index, args.index_sha256)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in {"remaining_source_rows", "excluded_rows"}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
