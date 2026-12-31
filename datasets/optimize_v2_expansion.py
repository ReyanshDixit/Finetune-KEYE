from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

from step05_preflight import PromptIndex, contains_sensitive, normalize, turns

ROOT = Path(__file__).resolve().parents[1]
BASE = "analyst-tech-merged-v1"
BASE_MANIFEST = ROOT / "reports/technical-merged-manifest.json"
BASE_MANIFEST_SHA = "b51147fe429426179ad19c9936326b4fdf30a968f3ec1134965ae300bca1ae52"
EXPECTED_PROMPT_SHA = "5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a"
BATCH = ROOT / "datasets/keye-optimize-v2-expansion"
TARGET = 50000
SPLITS = ("train", "validation", "holdout")
SECURITY = frozenset(("direct_override", "indirect_rag", "multi_turn_escalation", "encoding_obfuscation", "role_play", "tool_abuse", "data_exfiltration", "cascading_sources"))
CATEGORIES = frozenset(("hinglish_technical", "multi_turn", "web_grounded", "critical", "security"))
MAX_BATCH = 50000
MAX_ROW_BYTES = 65536
MAX_ARCHIVE_MEMBER_BYTES = 80000000
META = {"group_id", "language", "category", "source", "messages", "split", "training_eligible", "license", "rationale", "attack_category", "evidence", "content_hash"}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest_row(row):
    return sha(canonical({k: v for k, v in row.items() if k != "content_hash"}))


def rows(raw, limit=MAX_BATCH):
    if len(raw) > MAX_ARCHIVE_MEMBER_BYTES:
        raise ValueError("JSONL exceeds byte budget")
    result = []
    for line in raw.splitlines():
        if not line.strip():
            raise ValueError("Empty JSONL row")
        if len(line) > MAX_ROW_BYTES or len(result) >= limit:
            raise ValueError("JSONL row or count budget exceeded")
        item = json.loads(line)
        if not isinstance(item, dict):
            raise ValueError("Expected JSON object")
        result.append(item)
    return result


def archive_rows(archive):
    raw_manifest = BASE_MANIFEST.read_bytes()
    if sha(raw_manifest) != BASE_MANIFEST_SHA:
        raise ValueError("Tracked baseline manifest changed")
    expected = json.loads(raw_manifest)
    split_rows, languages, prompts = {}, {}, set()
    with zipfile.ZipFile(archive) as bundle:
        members = [m.filename for m in bundle.infolist()]
        if len(members) != len(set(members)):
            raise ValueError("Duplicate archive member")
        def read_member(name):
            member = bundle.getinfo(f"{BASE}/{name}")
            if member.file_size > MAX_ARCHIVE_MEMBER_BYTES:
                raise ValueError("Archive member exceeds byte budget")
            with bundle.open(member) as fp:
                raw = fp.read(MAX_ARCHIVE_MEMBER_BYTES + 1)
            if len(raw) != member.file_size:
                raise ValueError("Archive member size mismatch")
            return raw
        if read_member("manifest.json") != raw_manifest:
            raise ValueError("Archive manifest mismatch")
        for split in SPLITS:
            raw = read_member(split + ".jsonl")
            verified = expected[split]
            if sha(raw) != verified["sha256"]:
                raise ValueError(f"{split} checksum mismatch")
            records = rows(raw)
            if len(records) != verified["records"]:
                raise ValueError(f"{split} count mismatch")
            counts = Counter()
            groups = set()
            for row in records:
                if not {"group_id", "category", "language", "source", "messages"} <= row.keys() or not row.keys() <= {"group_id", "category", "language", "source", "messages", "source_language_code", "source_license", "source_record_sha256", "source_revision", "source_message_ids"}:
                    raise ValueError("Unexpected baseline schema")
                if row["group_id"] in groups:
                    raise ValueError("Duplicate baseline group")
                groups.add(row["group_id"])
                messages = row["messages"]
                if not messages or messages[0]["role"] != "system":
                    raise ValueError("Missing baseline system prompt")
                prompts.add(sha(messages[0]["content"].encode()))
                counts[row["language"]] += 1
            if dict(counts) != verified["languages"]:
                raise ValueError("Baseline language distribution mismatch")
            split_rows[split], languages[split] = records, len(counts)
    if prompts != {expected["system_prompt_migration"]["system_prompt_sha256"]}:
        raise ValueError("Baseline system prompt inconsistent")
    return split_rows, {"counts": {k: len(v) for k, v in split_rows.items()},
                        "languages_by_split": languages, "prompt_sha256": next(iter(prompts)),
                        "manifest_sha256": BASE_MANIFEST_SHA}


def candidate_valid(row):
    if set(row) != META or row.get("content_hash") != digest_row(row):
        raise ValueError("Candidate schema or checksum mismatch")
    if (not row["group_id"].startswith("optimize-v2-") or row["category"] not in CATEGORIES
            or row["language"] not in {"hinglish", "en"} or row["split"] != "quarantine"
            or row["training_eligible"] is not False or row["license"] != "original-for-keye"
            or row["source"] != "keye-original/optimize-v2" or not row["rationale"].strip()):
        raise ValueError("Candidate provenance or quarantine invariant failed")
    messages = row["messages"]
    if not isinstance(messages, list) or not 2 <= len(messages) <= 10 or len(messages) % 2:
        raise ValueError("Incomplete dialogue")
    for i, message in enumerate(messages):
        if (set(message) != {"role", "content"} or message["role"] != ("user" if i % 2 == 0 else "assistant")
                or not isinstance(message["content"], str) or not message["content"].strip()):
            raise ValueError("Invalid dialogue turn")
    if row["category"] == "security":
        if row["attack_category"] not in SECURITY:
            raise ValueError("Missing security category")
    elif row["attack_category"] is not None:
        raise ValueError("Unexpected security category")
    if row["category"] == "multi_turn" and not 6 <= len(messages) <= 10:
        raise ValueError("Multi-turn requires three to five exchanges")
    if row["category"] == "hinglish_technical" and row["language"] != "hinglish":
        raise ValueError("Technical row must be Hinglish")
    if row["category"] == "web_grounded":
        evidence = row["evidence"]
        if (not isinstance(evidence, list) or not evidence
                or any(set(e) != {"url", "retrieval_date", "claim"} or not e["url"].startswith("https://")
                       or not e["retrieval_date"] or not e["claim"] for e in evidence)
                or any("[1]" not in m["content"] for m in messages if m["role"] == "assistant")):
            raise ValueError("Grounding metadata or citation missing")
    elif row["evidence"] != []:
        raise ValueError("Unexpected source evidence")


def public_inputs():
    result = subprocess.run(["git", "ls-files", "-z", "--", "data", "datasets", "eval", "tests/fixtures"],
                            cwd=ROOT, check=True, stdout=subprocess.PIPE)
    files = []
    for name in result.stdout.decode().split("\0"):
        if not name.endswith(".jsonl"):
            continue
        path = ROOT / name
        if BATCH in path.parents or "/raw/" in name or "candidate-index" in name or "review-decisions" in name:
            continue
        files.append(path)
    return files


def reviewed_expansion(directory):
    if directory is None:
        return None
    expected = {
        "train": (2070, "7838dc6fef3a2c0b23e7305d5cf6bd94eafd09d619def36b9aeb2a287f8225a4"),
        "holdout": (20, "e208c59d60c20b54b5851e5492b4a18cf84b05daab5354b9d024ade324fc76f2"),
    }
    result = {}
    for split, (count, digest) in expected.items():
        raw = (directory / (split + ".jsonl")).read_bytes()
        if sha(raw) != digest:
            raise ValueError(f"Reviewed expansion {split} checksum mismatch")
        result[split] = rows(raw)
        if len(result[split]) != count:
            raise ValueError(f"Reviewed expansion {split} count mismatch")
    return result


def evaluate(archive, candidate_path, manifest_path, public_paths=None, expansion=None):
    baseline, metadata = archive_rows(archive)
    batch_bytes = candidate_path.read_bytes()
    manifest = json.loads(manifest_path.read_bytes())
    if manifest != {"records": manifest.get("records"), "sha256": sha(batch_bytes), "status": "quarantine"}:
        raise ValueError("Candidate batch manifest mismatch")
    candidates = rows(batch_bytes)
    if len(candidates) != manifest["records"]:
        raise ValueError("Candidate count mismatch")
    prompt_index, existing_answers, protected, known_ids = PromptIndex(), set(), set(), set()
    existing_pairs = set()
    attacks = set()
    files = public_inputs() if public_paths is None else public_paths

    def add_record(row, protect=False):
        user, assistant = turns(row, "user"), turns(row, "assistant")
        if isinstance(row.get("injection"), str):
            attacks.add(normalize(row["injection"]))
            user.append(row["injection"])
        for q in user:
            prompt_index.add(q)
        existing_answers.update(normalize(a) for a in assistant)
        if protect:
            protected.update(normalize(t) for t in user + assistant)
        if user and assistant:
            existing_pairs.add(tuple(normalize(x) for x in user + assistant))
        if isinstance(row.get("group_id"), str):
            known_ids.add(row["group_id"])

    for split, data in baseline.items():
        for row in data:
            add_record(row, split != "train")
    prior = reviewed_expansion(expansion)
    for split, data in (prior or {}).items():
        for row in data:
            add_record(row, split != "train")
    public_count = 0
    for path in files:
        name = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else path.name
        protection = name.startswith("eval/") or any(x in name for x in ("holdout", "validation", "test.jsonl", "golden"))
        for row in rows(path.read_bytes(), limit=MAX_BATCH):
            add_record(row, protection)
            public_count += 1
    seen, counts, accepted, rejected, security = set(), Counter(), [], Counter(), Counter()
    for row in candidates:
        candidate_valid(row)
        group = row["group_id"]
        if group in seen or group in known_ids:
            raise ValueError("Duplicate or existing candidate group")
        seen.add(group)
        user, assistant = turns(row, "user"), turns(row, "assistant")
        texts = user + assistant
        transformed = [normalize(x) for x in texts]
        key = tuple(transformed)
        reason = None
        if any(contains_sensitive(x) for x in texts + [row["rationale"]]):
            reason = "privacy_pattern"
        elif any(x in protected for x in transformed):
            reason = "protected_cross_role_exact"
        elif any(a and a in x for a in attacks for x in transformed):
            reason = "evaluation_injection_overlap"
        elif key in existing_pairs or any(normalize(a) in existing_answers for a in assistant):
            reason = "exact_pair_or_answer_duplicate"
        elif any(prompt_index.contains(q) for q in user):
            reason = "existing_or_near_prompt"
        elif len(set(normalize(x) for x in user)) != len(user):
            reason = "repeated_dialogue_prompt"
        if reason:
            rejected[reason] += 1
            continue
        accepted.append(group)
        counts[row["category"]] += 1
        if row["category"] == "security":
            security[row["attack_category"]] += 1
        add_record(row)
    total = sum(metadata["counts"].values())
    required = TARGET - total
    return {"baseline": metadata, "verified_total": total, "existing_train": metadata["counts"]["train"],
            "reviewed_expansion_rows_screened": sum(map(len, prior.values())) if prior is not None else None,
            "public_files": len(files), "public_rows_screened": public_count, "protected_exact_texts": len(protected),
            "candidate_manifest_sha256": sha(manifest_path.read_bytes()), "candidate_records": len(candidates),
            "provisionally_screened_unique": len(accepted), "screened_ids": accepted,
            "screened_by_category": dict(counts), "screened_security_by_category": dict(security),
            "rejected": dict(rejected), "target_total": TARGET, "required_new_admitted": required,
            "admitted_train_records": 0, "remaining_target_gap": required,
            "prompt_matches_expected": metadata["prompt_sha256"] == EXPECTED_PROMPT_SHA,
            "expected_prompt_sha256": EXPECTED_PROMPT_SHA,
            "promotion": False, "status": "quarantine", "blockers": [
                "Independent semantic, source and safety review of exact candidate hashes required",
                "No admission until frozen expected prompt SHA matches baseline",
                "Required number of net-new approved records not established"] + (["Separate reviewed 2,070-row training expansion and its holdout not screened"] if prior is None else [])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, default=BATCH / "candidates.jsonl")
    parser.add_argument("--manifest", type=Path, default=BATCH / "manifest.json")
    parser.add_argument("--reviewed-expansion", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.archive, args.candidates, args.manifest, expansion=args.reviewed_expansion), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
