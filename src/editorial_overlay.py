"""Append reviewed editorial dialogues to an existing OASST1-expanded dataset."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from oasst_multiturn import (PINNED_BYTES, PINNED_REVISION, PINNED_SHA256, SOURCE,
                            SPLITS, digest, sha, summarize, user_keys)
from production_data import (CURATED, ORIGINAL_SOURCE, OASST_SOURCE, curated_splits,
                             dialogue_turns, existing_evaluation_prompts, normalized_row)


def read_verified(directory):
    manifest_path = directory / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1:
        raise ValueError("Unexpected dataset manifest schema")
    rows, contents, groups, keys = {}, {}, set(), {}
    for split in SPLITS:
        raw = (directory / f"{split}.jsonl").read_bytes()
        if not raw.endswith(b"\n") or hashlib.sha256(raw).hexdigest() != manifest[split]["sha256"]:
            raise ValueError("Input split checksum mismatch or missing newline")
        data = [json.loads(line) for line in raw.splitlines()]
        stats = summarize(data, manifest[split]["sha256"])
        for name, value in stats.items():
            if manifest[split].get(name) != value:
                raise ValueError(f"Input manifest metric mismatch: {split}/{name}")
        prompts = set()
        for row in data:
            group = row["group_id"]
            if group in groups:
                raise ValueError("Input duplicate group")
            groups.add(group)
            prompts.update(user_keys(row))
        if not all(prompts) or any(prompts & prior for prior in keys.values()):
            raise ValueError("Input cross-split prompt leakage")
        rows[split], contents[split], keys[split] = data, raw, prompts
    return manifest, rows, contents, groups, keys, hashlib.sha256(manifest_bytes).hexdigest()


def validate_reviewed_path(row, source_rows, expanded_groups):
    """Verify exact source text, root/tree linkage and alternating roles."""
    ids = row["source_message_ids"]
    if len(source_rows) != len(ids) or len({node["message_id"] for node in source_rows}) != len(ids):
        raise ValueError("Reviewed source IDs missing or duplicated")
    by_id = {node["message_id"]: node for node in source_rows}
    if set(by_id) != set(ids):
        raise ValueError("Reviewed source IDs mismatch")
    tree = by_id[ids[0]]["message_tree_id"]
    if not isinstance(tree, str) or not tree:
        raise ValueError("Invalid reviewed source tree")
    canonical_group = "oasst1-" + digest(tree)
    if canonical_group in expanded_groups:
        raise ValueError("Reviewed source tree overlaps expanded dataset")
    turns = dialogue_turns(row["messages"])
    if len(turns) != len(ids):
        raise ValueError("Reviewed source IDs missing or duplicated")
    for index, (mid, message) in enumerate(zip(ids, turns)):
        node = by_id[mid]
        expected_parent = ids[index-1] if index else None
        expected_role = "prompter" if index % 2 == 0 else "assistant"
        if (node["message_tree_id"] != tree or node["parent_id"] != expected_parent
                or node["role"] != expected_role or node["lang"] != row["language"]
                or node["text"] != message["content"]):
            raise ValueError("Reviewed path differs from intact source conversation")
    return {"group_id":row["group_id"], "canonical_tree_group":canonical_group,
            "declared_revision":row["source_revision"], "verified_against_revision":PINNED_REVISION,
            "source_train_sha256":PINNED_SHA256, "source_message_ids_sha256":digest("\0".join(ids)),
            "source_messages":len(ids)}


def verify_reviewed_source(row, parquet, expanded_groups):
    if parquet.stat().st_size != PINNED_BYTES or sha(parquet) != PINNED_SHA256:
        raise ValueError("Pinned OASST1 source train file integrity failure")
    import duckdb
    conn = duckdb.connect(":memory:", config={"autoinstall_known_extensions":"false", "autoload_known_extensions":"false"})
    try:
        ids = row["source_message_ids"]
        placeholders = ",".join("?" for _ in ids)
        result = conn.execute(
            "SELECT message_id,parent_id,message_tree_id,text,role,lang "
            f"FROM read_parquet(?) WHERE message_id IN ({placeholders})", [str(parquet), *ids])
        columns = [col[0] for col in result.description]
        source_rows = [dict(zip(columns, values)) for values in result.fetchall()]
    finally:
        conn.close()
    return validate_reviewed_path(row, source_rows, expanded_groups)


def overlay_rows(original, expanded, revised, reserved, curated):
    """Return additions only, enforcing complete original-row preservation."""
    old_m, old_rows, old_bytes, old_groups, _, _ = original
    ext_m, ext_rows, ext_bytes, ext_groups, ext_keys, _ = expanded
    rev_m, rev_rows, rev_bytes, _, _, _ = revised
    extension = ext_m.get("extension", {})
    if (old_m.get("extension") or rev_m.get("extension") or extension.get("dataset") != SOURCE
            or extension.get("revision") != PINNED_REVISION or extension.get("train_file_sha256") != PINNED_SHA256
            or extension.get("parent_split_sha256") != {split: old_m[split]["sha256"] for split in SPLITS}
            or extension.get("license") != "Apache-2.0"):
        raise ValueError("Expanded dataset lineage or source provenance mismatch")
    for split in SPLITS:
        if not ext_bytes[split].startswith(old_bytes[split]):
            raise ValueError("Expanded dataset does not preserve original split bytes")
    for split in ("validation", "holdout"):
        if rev_bytes[split] != old_bytes[split]:
            raise ValueError("Reviewed base changed fixed evaluation bytes")
    old_by_group = {r["group_id"]:r for r in old_rows["train"]}
    revised_originals = [r for r in rev_rows["train"] if r["group_id"] in old_groups]
    if revised_originals != old_rows["train"]:
        raise ValueError("Reviewed base removed, changed, reordered or moved original records")
    additions = [r for r in rev_rows["train"] if r["group_id"] not in old_by_group]
    if not additions:
        raise ValueError("No editorial additions")
    curated_by_id = {r["group_id"]:r for r in curated["train"]}
    occupied = set(ext_groups)
    blocked = set(reserved).union(*ext_keys.values())
    for row in additions:
        if (normalized_row(row) != row or row.get("source") not in {ORIGINAL_SOURCE,OASST_SOURCE}
                or sum(1 for message in dialogue_turns(row["messages"]) if message["role"]=="user") < 2
                or curated_by_id.get(row["group_id"]) != row):
            raise ValueError("Addition must match tracked curated multi-turn training row")
        if row["group_id"] in occupied or user_keys(row) & blocked:
            raise ValueError("Editorial group or prompt collision")
        occupied.add(row["group_id"])
        blocked.update(user_keys(row))
    return additions


def build(original_dir, expanded_dir, revised_dir, parquet, output):
    if output.exists():
        raise ValueError("Output already exists")
    original = read_verified(original_dir)
    expanded = read_verified(expanded_dir)
    revised = read_verified(revised_dir)
    if revised[0]["source"]["curated_sha256"] != sha(CURATED):
        raise ValueError("Reviewed manifest does not match tracked curated source")
    additions = overlay_rows(original, expanded, revised, existing_evaluation_prompts(), curated_splits())
    reviewed = [verify_reviewed_source(r, parquet, expanded[3]) for r in additions if r["source"] == OASST_SOURCE]
    if len({r["canonical_tree_group"] for r in reviewed}) != len(reviewed):
        raise ValueError("Reviewed additions share source tree")
    manifest, rows, old_bytes, _, _, _ = expanded
    original_hashes = {s:manifest[s]["sha256"] for s in SPLITS}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split in SPLITS:
            path = stage / f"{split}.jsonl"
            prefix = old_bytes[split]
            if split == "train":
                suffix = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True)+"\n" for row in additions)
                path.write_bytes(prefix + suffix.encode("utf-8"))
                manifest[split] = summarize(rows[split]+additions, sha(path))
            else:
                path.write_bytes(prefix)
                if sha(path) != original_hashes[split]:
                    raise ValueError("Evaluation bytes changed")
        manifest["editorial_overlay"] = {
            "original_manifest_sha256":original[5], "expanded_manifest_sha256":expanded[5],
            "reviewed_manifest_sha256":revised[5], "parent_split_sha256":original_hashes,
            "original_split_sha256":{s:original[0][s]["sha256"] for s in SPLITS},
            "reviewed_split_sha256":{s:revised[0][s]["sha256"] for s in SPLITS},
            "additions":summarize(additions, None), "reviewed_oasst1_source":reviewed,
            "original_train_records_preserved":len(rows["train"]),
            "evaluation_byte_identical":True,
            "curated_source_sha256":revised[0]["source"]["curated_sha256"],
            "collision_policy":"Exact normalized user prompts and group IDs, including prior evaluations; reviewed OASST1 tree hash must not overlap parent."}
        manifest.setdefault("limitations", []).extend([
            "Editorial overlay is append-only training data; fixed expanded evaluation is unchanged.",
            "Reviewed dialogue declares a separate source revision; intact text and source IDs independently matched the pinned prior OASST1 train file, not an independently downloaded copy of the declared revision."])
        (stage/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
        if output.exists():
            raise ValueError("Output created during build")
        stage.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--oasst-train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.original,args.expanded,args.reviewed,args.oasst_train,args.output)
    print(json.dumps(result["editorial_overlay"],ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
