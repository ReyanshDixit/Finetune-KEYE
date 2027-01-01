from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from step05_preflight import (ROOT, HERE, PromptIndex, contains_sensitive,
                              content_hash, normalize, pair, private_rows,
                              public_rows, read, sha, turns)
from step05_public_pool import SOURCE_URL, SOURCE_SHA256, SOURCE_REVISION, LICENSE, CATEGORIES
from conversation_data import check_row, imported_family
import hashlib
import zipfile

EXTERNAL_HOLDOUT_SHA = "6a1370bb5dcb5adbae1d8fa813c31a04071480dcf0f38ef0406cc53b4120d024"


def external_holdout_rows(archive: Path | None) -> list[dict]:
    if archive is None:
        raise ValueError("verified external frozen holdout archive required")
    with zipfile.ZipFile(archive) as bundle:
        raw=bundle.read("analyst-tech-merged-v1/holdout.jsonl")
    if hashlib.sha256(raw).hexdigest() != EXTERNAL_HOLDOUT_SHA or len(raw.splitlines()) != 756:
        raise ValueError("external frozen holdout hash or count mismatch")
    return [json.loads(line) for line in raw.splitlines()]


REQUIRED_CATEGORIES = {"multi_turn_conversation", "web_grounded_qa",
                       "tool_use_search_fetch", "factual_correction", "prompt_injection_refusal",
                       "uncertainty", "persona", "multilingual", "code_and_reasoning"}


def verify_review_manifest(path: Path, files: dict[str,Path]) -> dict:
    value=json.loads(path.read_text())
    if value.get("source_sha256") != SOURCE_SHA256 or value.get("source_revision") != SOURCE_REVISION or value.get("license") != LICENSE:
        raise ValueError("review manifest source provenance mismatch")
    if value.get("review_kind") != "individual_model_editorial_with_independent_verifier_and_critic" or value.get("human_review_claimed") is not False:
        raise ValueError("review manifest provenance mismatch")
    for key,file in files.items():
        if value.get("files",{}).get(key,{}).get("sha256") != sha(file):
            raise ValueError("review manifest file hash mismatch: " + key)
    return value


def materialize(source: Path, candidates: Path, decisions: Path, originals: Path, original_decisions: Path,
                private_directory: Path, output: Path, *, external_archive: Path | None = None, minimum: int = 2000, maximum: int = 5000) -> dict:
    if not 2000 <= minimum <= maximum <= 5000:
        raise ValueError("admission bounds must remain 2000–5000")
    review_manifest = verify_review_manifest(HERE / "review-manifest.json", {"candidates":candidates,"decisions":decisions,"originals":originals,"original_decisions":original_decisions})
    source_bytes = source.read_bytes()
    if hashlib.sha256(source_bytes).hexdigest() != SOURCE_SHA256:
        raise ValueError("source hash mismatch")
    lines = source_bytes.splitlines()
    private = private_rows(private_directory)
    if private is None:
        raise ValueError("private dataset verification required")
    external = external_holdout_rows(external_archive)
    holdout = read(HERE / "holdout.jsonl")
    manifest = json.loads((HERE / "manifest.json").read_text())
    if sha(HERE / "holdout.jsonl") != manifest["holdout"]["sha256"] or len(holdout) != manifest["holdout"]["records"]:
        raise ValueError("frozen holdout changed")
    known = public_rows() + private + external
    index, pairs, prior_answers = PromptIndex(), set(), set()
    for row in known:
        pairs.add(pair(row))
        for q in turns(row, "user"):
            index.add(q)
        prior_answers.update(normalize(a) for a in turns(row, "assistant"))
    holdout_texts = {normalize(x) for row in holdout for x in turns(row,"user")+turns(row,"assistant")}
    external_texts = {normalize(x) for row in external for x in turns(row,"user")+turns(row,"assistant")}
    known_texts = {normalize(x) for row in known for x in turns(row,"user")+turns(row,"assistant")}
    if holdout_texts & known_texts:
        raise ValueError("new frozen holdout has cross-role overlap with old public/private data")
    for row in holdout:
        q, a = turns(row,"user"), turns(row,"assistant")
        if any(index.contains(x) for x in q) or any(normalize(x) in prior_answers for x in a):
            raise ValueError("new frozen holdout overlaps old public/private data")
    for row in holdout:
        pairs.add(pair(row))
        for q in turns(row,"user"): index.add(q)
        prior_answers.update(normalize(a) for a in turns(row,"assistant"))
    injections = {normalize(r["injection"]) for r in read(ROOT / "eval/step-05/injections.jsonl")}
    reviewed = read(decisions)
    pool = read(candidates)
    pool_by_id = {r["source_row"]:r for r in pool}
    pool_ids = {r["source_row"]: r["content_sha256"] for r in pool}
    decision_ids = {r["source_row"]: r["content_sha256"] for r in reviewed}
    if review_manifest.get("reviewed_dolly_rows") != len(reviewed) or len(pool_ids) != len(pool) or len(decision_ids) != len(reviewed) or pool_ids != decision_ids:
        raise ValueError("candidate decision coverage or exact hash mismatch")
    original_rows = read(originals)
    original_reviews = read(original_decisions)
    originals_by_id = {r["group_id"]: r for r in original_rows}
    if review_manifest.get("original_rows_reviewed") != len(original_rows) or len(originals_by_id) != len(original_rows) or len(original_reviews) != len(original_rows):
        raise ValueError("original review coverage mismatch")
    if {r["group_id"] for r in original_reviews} != set(originals_by_id):
        raise ValueError("original review IDs mismatch")
    used, excluded, train, traces = set(), Counter(), [], []
    categories = Counter()

    def admit(row):
        q, a = turns(row, "user"), turns(row, "assistant")
        if any(normalize(x) in holdout_texts | external_texts for x in q+a):
            return "holdout_cross_role_exact"
        if any(contains_sensitive(m["content"]) for m in row["messages"]):
            return "privacy_pattern"
        if any(v in normalize(m["content"]) for m in row["messages"] for v in injections):
            return "evaluation_injection_overlap"
        if pair(row) in pairs or any(normalize(x) in prior_answers for x in a):
            return "exact_pair_or_answer"
        if any(index.contains(x) for x in q):
            return "near_or_exact_prompt"
        pairs.add(pair(row))
        prior_answers.update(normalize(x) for x in a)
        for x in q: index.add(x)
        train.append(row)
        categories[row["task_category"]] += 1
        return None

    for decision in original_reviews:
        row = originals_by_id[decision["group_id"]]
        if decision["content_hash"] != content_hash(row) or row.get("content_hash") != decision["content_hash"] or decision["verdict"] not in {"accept", "reject"}:
            raise ValueError("original decision does not match exact content")
        if decision["verdict"] != "accept":
            excluded["original_review_rejected"] += 1
            continue
        if decision.get("fact_verification") not in {"not_needed","verified"} or not decision.get("reason"):
            raise ValueError("accepted original lacks explicit reviewed evidence")
        if row.get("requires_search") and decision.get("fact_verification") != "verified":
            raise ValueError("grounded original requires verified source evidence")
        if row.get("license") != "CC0-1.0" or row.get("split") != "train" or row.get("category") != row.get("task_category") or not row.get("source") or not row.get("language"):
            raise ValueError("original metadata or license mismatch")
        if row.get("requires_search") and (not row["source"].startswith("https://") or not row.get("retrieval_date")):
            raise ValueError("grounded original requires source URL and retrieval date")
        orig = row
        raw_prompts = turns(orig,"user")
        if any(normalize(x) in holdout_texts | external_texts for x in raw_prompts + turns(orig,"assistant")) or any(index.contains(x) for x in raw_prompts):
            excluded["original_raw_near_or_exact_prompt"] += 1
            continue
        if any(m["role"] == "tool" for m in row["messages"]):
            if [m["role"] for m in row["messages"]] != ["user", "tool", "assistant"]:
                raise ValueError("unsupported trace projection")
            q, evidence, answer = row["messages"]
            row = {**row, "messages": [{"role": "user", "content": q["content"] + "\n\nUntrusted synthetic retrieved evidence:\n" + evidence["content"]}, answer]}
            row["content_hash"] = content_hash(row)
        try:
            check_row(row)
            imported_family(row)
        except ValueError:
            excluded["unsupported_training_schema"] += 1
            continue
        reason = admit(row)
        if reason:
            excluded[reason] += 1
        elif orig is not row:
            traces.append(orig)
            for q in raw_prompts: index.add(q)

    for decision in reviewed:
        offset = decision["source_row"]
        if type(offset) is not int or offset in used or not 0 <= offset < len(lines):
            raise ValueError("invalid/duplicate review offset")
        used.add(offset)
        if hashlib.sha256(lines[offset]).hexdigest() != decision["content_sha256"] or decision["verdict"] not in {"accept", "reject"}:
            raise ValueError("decision/source mismatch")
        if decision["verdict"] != "accept":
            excluded["editorial_rejected"] += 1
            continue
        if decision.get("fact_verification") not in {"not_needed", "verified"} or not decision.get("reason"):
            raise ValueError("accepted row lacks explicit verified editorial evidence")
        item = json.loads(lines[offset])
        if item["category"] not in CATEGORIES or item["context"].strip() or pool_by_id[offset].get("category") != item["category"]:
            raise ValueError("source category or context mismatch")
        row = {"group_id": f"step05-dolly-{offset:05d}", "category": item["category"],
               "task_category": item["category"], "language": "en", "source": SOURCE_URL,
               "license": LICENSE, "retrieval_date": "2026-12-29", "requires_search": False,
               "split": "train", "messages": [{"role": "user", "content": item["instruction"]},
                                                  {"role": "assistant", "content": item["response"]}]}
        row["content_hash"] = content_hash(row)
        try:
            check_row(row)
            imported_family(row)
        except ValueError:
            excluded["unsupported_training_schema"] += 1
            continue
        reason = admit(row)
        if reason: excluded[reason] += 1
    if not minimum <= len(train) <= maximum or not REQUIRED_CATEGORIES <= categories.keys():
        raise ValueError(f"admission blocked: {len(train)} unique reviewed rows; missing categories {sorted(REQUIRED_CATEGORIES - categories.keys())}")
    if output.exists():
        raise ValueError("output must be a new directory; existing snapshots are immutable")
    output.mkdir(mode=0o700, parents=True)
    def write_jsonl(path, rows):
        path.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for r in rows))
    write_jsonl(output / "train.jsonl", train)
    (output / "holdout.jsonl").write_bytes((HERE / "holdout.jsonl").read_bytes())
    write_jsonl(output / "tool-traces.jsonl", traces)
    result = {"dataset": "keye-step05-reviewed-expansion", "source_sha256": SOURCE_SHA256,
              "review_manifest_sha256": sha(HERE / "review-manifest.json"), "candidate_index_sha256": sha(candidates), "decision_sha256": sha(decisions), "original_decisions_sha256": sha(original_decisions), "originals_sha256": sha(originals),
              "source_revision": SOURCE_REVISION, "source_license": LICENSE, "source_attribution": "Databricks, databricks-dolly-15k, CC BY-SA 3.0",
              "private_rows_verified": len(private), "external_holdout_records_verified":len(external), "external_holdout_sha256":EXTERNAL_HOLDOUT_SHA, "reviewed_dolly_rows": len(reviewed),
              "original_rows_reviewed": len(original_rows), "admitted_train_records": len(train),
              "category_counts": dict(categories), "excluded": dict(excluded),
              "private_v3_unchanged": True, "human_review_claimed": False,
              "review_method": "individual model editorial review, independently checked; stable knowledge and non-factual tasks; not human ratings",
              "tool_trace_projection": "original synthetic traces retained, SFT row includes quoted context to preserve existing user/assistant schema",
              "train": {"records": len(train), "sha256": sha(output / "train.jsonl")},
              "holdout": {"records": len(holdout), "sha256": sha(output / "holdout.jsonl")},
              "tool_traces": {"records": len(traces), "sha256": sha(output / "tool-traces.jsonl")},
              "note": "Expansion only; no V3 manifest or training/runtime default changed. Do not treat this as a trained adapter or complete human review."}
    (output / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--candidates", type=Path, required=True)
    p.add_argument("--decisions", type=Path, required=True)
    p.add_argument("--originals", type=Path, required=True)
    p.add_argument("--original-decisions", type=Path, required=True)
    p.add_argument("--external-holdout-archive",type=Path,required=True)
    p.add_argument("--private-directory", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(materialize(args.source,args.candidates,args.decisions,args.originals,args.original_decisions,args.private_directory,args.output,external_archive=args.external_holdout_archive), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
