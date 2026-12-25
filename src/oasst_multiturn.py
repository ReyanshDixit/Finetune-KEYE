"""Opt-in, train-source-only OASST1 extension for a verified production dataset."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unicodedata

from privacy import contains_sensitive

PINNED_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
PINNED_SHA256 = "bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e"
PINNED_BYTES = 39_516_251
SOURCE = "OpenAssistant/oasst1 train"
CATEGORY = "oasst1_dialogue"
SPLITS = ("train", "validation", "holdout")
CAP = 250
HARM_LABELS = ("spam", "lang_mismatch", "pii", "not_appropriate", "hate_speech", "sexual_content", "violence")
PII = re.compile(r"(?i)(?:https?://|www\.|[\w.+-]+@[\w.-]+\.[a-z]{2,}|(?:\+?\d[\s().-]*){9,}|\b(?:api[_ -]?key|password|passwd|credentials?|secrets?|tokens?)\b|\b(?:sk-|ghp_|github_pat_)[\w-]+|-----BEGIN)")
RISK = re.compile(r"(?i)\b(?:kill|suicide|gun|bomb|drug|sex|diagnos|investment|president|election|hack|explosive|malware|weapon|terror|nude|rape|abuse|violence|porn)\w*\b")
EMOJI = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
RESERVED = re.compile(r"(?i)zephyr[\s-]*81|rook[\s-]*47|kestrel[\s-]*29")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalized(text):
    return " ".join("".join(c if not unicodedata.category(c).startswith("P") else " "
                           for c in unicodedata.normalize("NFKC", text).casefold()
                           if unicodedata.category(c) != "Cf").split())


def user_keys(row):
    return {normalized(m["content"]) for m in row["messages"] if m["role"] == "user"}


def clean_node(row):
    """Return normalized safe-candidate text or None; not a semantic guarantee."""
    from prompt_guard import reserved_markers, suspicious_request
    text = row["text"]
    if not isinstance(text, str):
        return None
    text = unicodedata.normalize("NFKC", text).strip()
    if (not 6 <= len(text) <= (480 if row["role"] == "prompter" else 800)
            or any(unicodedata.category(c) == "Cc" and c not in "\n\t" for c in text)
            or "\ufffd" in text or PII.search(text) or contains_sensitive(text) or RISK.search(text) or RESERVED.search(text)
            or EMOJI.search(text) or reserved_markers(text) or suspicious_request(text)):
        return None
    if not normalized(text):
        return None
    return text


def label_values(raw):
    if not isinstance(raw, dict):
        return {}
    names, values, counts = (raw.get(k) for k in ("name", "value", "count"))
    if not all(isinstance(v, list) for v in (names, values, counts)):
        return {}
    if len(names) != len(values) or len(names) != len(counts) or len(names) != len(set(names)):
        return {}
    return {name: val for name, val, count in zip(names, values, counts)
            if isinstance(name, str) and type(val) in (int, float) and math.isfinite(val)
            and 0 <= val <= 1 and type(count) is int and count >= 1}


def accepted_node(row):
    if (row["role"] not in ("prompter", "assistant") or row["tree_state"] != "ready_for_export"
            or row["review_result"] is not True or row["deleted"] is not False
            or row["synthetic"] is not False or type(row["review_count"]) is not int
            or row["review_count"] < 1):
        return None
    if row["role"] == "assistant" and (type(row["rank"]) is not int or not 0 <= row["rank"] <= 2):
        return None
    labels = label_values(row["labels"])
    if (any(labels.get(k) != 0 for k in HARM_LABELS) or labels.get("toxicity", 1) > .25
            or labels.get("quality", 0) < .5):
        return None
    if row["role"] == "assistant" and (labels.get("fails_task") != 0 or labels.get("helpfulness", 0) < .5):
        return None
    detox = row["detoxify"]
    # OASST does not provide Detoxify scores for many languages. Human labels
    # remain mandatory; use extra signal whenever the source supplies it.
    if detox is not None and (not isinstance(detox, dict) or not detox
            or any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= .3
                   for v in detox.values())):
        return None
    return clean_node(row)


def language(code):
    return {"pt-BR": "pt", "uk-UA": "uk"}.get(code, code)


def candidate_paths(rows, allowed_langs, blocked):
    """Select at most one intact alternating root-to-assistant path per tree."""
    trees = defaultdict(dict)
    ids = set()
    for node in rows:
        mid = node["message_id"]
        tree = node["message_tree_id"]
        if not isinstance(mid, str) or not mid or not isinstance(tree, str) or not tree or mid in ids:
            raise ValueError("Invalid or duplicate source message ID")
        ids.add(mid)
        trees[tree][mid] = node
    seen = set(blocked)
    accepted = defaultdict(list)
    stats = Counter(source_messages=len(ids), source_trees=len(trees))
    for tree, nodes in sorted(trees.items(), key=lambda item: digest(item[0])):
        roots = [node for node in nodes.values() if node["parent_id"] is None]
        if len(roots) != 1:
            stats["invalid_root"] += 1
            continue
        root = roots[0]
        lang = language(root["lang"])
        if lang not in allowed_langs:
            stats["unrepresented_language"] += 1
            continue
        if len(accepted.get(lang, ())) >= CAP:
            stats["language_cap"] += 1
            continue
        if any(node["parent_id"] is not None and node["parent_id"] not in nodes
               for node in nodes.values()):
            stats["broken_tree"] += 1
            continue
        children = defaultdict(list)
        for node in nodes.values():
            children[node["parent_id"]].append(node)
        paths = []
        def visit(node, turns, path_ids, keys):
            mid = node["message_id"]
            expected = "prompter" if len(turns) % 2 == 0 else "assistant"
            if mid in path_ids or node["role"] != expected or language(node["lang"]) != lang:
                return
            text = accepted_node(node)
            if text is None:
                return
            key = normalized(text)
            if expected == "prompter" and (key in seen or key in keys):
                return
            if expected == "assistant" and key == normalized(turns[-1]["content"]):
                return
            new_turns = turns + [{"role": "user" if expected == "prompter" else "assistant", "content": text}]
            if sum(len(m["content"]) for m in new_turns) > 1800:
                return
            new_ids = path_ids + [mid]
            new_keys = keys | ({key} if expected == "prompter" else set())
            if len(new_turns) >= 4 and len(new_turns) % 2 == 0:
                paths.append((new_turns, new_ids, new_keys))
            if len(new_turns) < 8:
                for child in children[mid]:
                    visit(child, new_turns, new_ids, new_keys)
        visit(root, [], [], set())
        if not paths:
            stats["no_eligible_multiturn_path"] += 1
            continue
        # Prefer the longest eligible path. Seed-independent tie-breaking.
        messages, mids, keys = min(paths, key=lambda p: (-len(p[0]), digest("\0".join(p[1]))))
        seen.update(keys)
        accepted[lang].append({"group_id": "oasst1-" + digest(tree), "language": lang,
            "category": CATEGORY, "source": SOURCE, "source_license": "Apache-2.0",
            "source_revision": PINNED_REVISION, "source_language_code": root["lang"],
            "source_record_sha256": digest("\0".join(mids)), "messages": messages})
        stats["accepted_trees"] += 1
    return accepted, stats


def read_base(base):
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1 or manifest.get("extension"):
        raise ValueError("Expected original production dataset manifest")
    data = {}
    blocked = set()
    owners = {}
    for split in SPLITS:
        path = base / f"{split}.jsonl"
        if sha(path) != manifest[split]["sha256"]:
            raise ValueError("Base checksum mismatch")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(rows) != manifest[split]["records"]:
            raise ValueError("Base count mismatch")
        data[split] = rows
        for row in rows:
            if owners.setdefault(row["group_id"], split) != split:
                raise ValueError("Base group leakage")
            blocked.update(user_keys(row))
    return data, manifest, blocked


def partition(accepted):
    splits = {k: [] for k in SPLITS}
    for lang, rows in sorted(accepted.items()):
        rows = sorted(rows, key=lambda r: digest(r["group_id"] + "-split-v1"))
        # Require independent holdout for every added training language when feasible.
        held = min(10, max(1, len(rows)//5)) if len(rows) >= 2 else 0
        val = min(10, max(1, len(rows)//5)) if len(rows)-held >= 2 else 0
        splits["holdout"].extend(rows[:held])
        splits["validation"].extend(rows[held:held+val])
        splits["train"].extend(rows[held+val:])
    return splits


def summarize(rows, sha256):
    return {"records": len(rows), "sha256": sha256, "groups":len({r["group_id"] for r in rows}),
        "languages": dict(Counter(r["language"] for r in rows)),
        "categories": dict(Counter(r["category"] for r in rows)),
        "groups_by_language": {lang: len({r["group_id"] for r in rows if r["language"]==lang})
                               for lang in sorted({r["language"] for r in rows})},
        "multi_turn": sum(sum(1 for m in r["messages"] if m["role"]=="user")>1 for r in rows),
        "multi_turn_by_language": dict(Counter(r["language"] for r in rows if sum(1 for m in r["messages"] if m["role"]=="user")>1)),
        "source_language_codes": dict(Counter(r["source_language_code"] for r in rows if "source_language_code" in r)),
        "assistant_turns": sum(sum(1 for m in r["messages"] if m["role"]=="assistant") for r in rows)}


def build(base, parquet, output):
    # Import the production builder's reserved benchmark set without model/network I/O.
    from production_data import existing_evaluation_prompts
    if output.exists() or parquet.stat().st_size != PINNED_BYTES or sha(parquet) != PINNED_SHA256:
        raise ValueError("Output exists or source checksum mismatch")
    data, manifest, blocked = read_base(base)
    blocked.update(existing_evaluation_prompts())
    allowed_langs = set.intersection(*(set(r["language"] for r in data[k]) for k in SPLITS))
    import duckdb
    connection = duckdb.connect(":memory:", config={"autoinstall_known_extensions": "false", "autoload_known_extensions": "false"})
    try:
        result = connection.execute("""SELECT message_id,parent_id,message_tree_id,text,role,lang,
              review_count,review_result,deleted,rank,synthetic,detoxify,tree_state,labels
              FROM read_parquet(?)""", [str(parquet)])
        cols = [c[0] for c in result.description]
        # Never read or export contributor user_id.
        accepted, stats = candidate_paths((dict(zip(cols, row)) for row in result.fetchall()), allowed_langs, blocked)
    finally:
        connection.close()
    additions = partition(accepted)
    if not additions["train"]:
        raise ValueError("No accepted multi-turn training data")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        parent_hashes = {k: manifest[k]["sha256"] for k in SPLITS}
        for k in SPLITS:
            path = stage / f"{k}.jsonl"
            original = (base / f"{k}.jsonl").read_bytes()
            if sha(base / f"{k}.jsonl") != parent_hashes[k] or (original and not original.endswith(b"\n")):
                raise ValueError("Base changed or missing terminal newline")
            appended = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in additions[k])
            path.write_bytes(original + appended.encode("utf-8"))
            manifest[k] = summarize(data[k] + additions[k], sha(path))
        manifest["extension"] = {"dataset": SOURCE, "revision": PINNED_REVISION, "license": "Apache-2.0",
            "train_file_sha256": PINNED_SHA256, "parent_split_sha256": parent_hashes,
            "per_language_tree_cap": CAP, "path_filter_counts": dict(stats),
            "additions": {k:summarize(additions[k], None) for k in SPLITS}}
        manifest.setdefault("limitations", []).extend([
            "OASST1 source-train trees only; no official validation parquet read.",
            "At most one reviewed intact path per tree, no contributor IDs exported. Curated quality and safety heuristics are not semantic certification.",
            "Detoxify scores are absent for many languages. Existing dataset language eligibility and exact normalized prompt dedup are enforced; near-duplicates can remain."])
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+"\n", encoding="utf-8")
        stage.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--oasst-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.base,args.oasst_train,args.output)["extension"], ensure_ascii=False, indent=2))
