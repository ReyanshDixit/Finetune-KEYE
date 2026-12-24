"""Independent OASST2 train-only dialogue expansion, excluding release1 overlap."""
import argparse
import ast
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from oasst_multiturn import (CAP, PINNED_BYTES as OASST1_BYTES,
                            PINNED_SHA256 as OASST1_SHA, SPLITS, candidate_paths,
                            normalized, partition, sha, summarize, user_keys)

REVISION = "179dd21fc55192153d94adb0e0ce8f69e222bf75"
SOURCE = "OpenAssistant/oasst2 train"
CATEGORY = "oasst2_dialogue"
SOURCE_BYTES = 63_494_018
SOURCE_SHA = "9638227b41b0a4fb69afa5d5c4b52e3fb6abfd56c9870d81bae32c9981e769b1"
# The published OASST1 snapshot is dated April 12, 2023. Exclude the
# entire snapshot day, not just an inferred exact time.
CUTOFF = datetime(2023, 4, 13, tzinfo=timezone.utc)
OASST1_HELDOUT_BYTES = 2_080_179
OASST1_HELDOUT_SHA = "24002597bb13a7edd42d92f773762f25e285f72c31a70449393d0ded1dc7b416"
ROOT = Path(__file__).resolve().parents[1]


def verify_file(path, size, checksum):
    if path.stat().st_size != size or sha(path) != checksum:
        raise ValueError("Pinned source size or checksum mismatch")


def new_timestamp(value):
    if not isinstance(value, str):
        return False
    try:
        timestamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return timestamp.tzinfo is not None and timestamp >= CUTOFF
    except (ValueError, OverflowError):
        return False


def release1_inventory(rows):
    """Index only prior release's train message IDs, tree IDs and user prompts."""
    mids, trees, prompts = set(), set(), set()
    for mid, tree, prompt in rows:
        if not isinstance(mid, str) or not mid or not isinstance(tree, str) or not tree or mid in mids:
            raise ValueError("Invalid OASST1 inventory")
        mids.add(mid)
        trees.add(tree)
        if isinstance(prompt, str) and normalized(prompt):
            prompts.add(normalized(prompt))
    if not mids or not trees:
        raise ValueError("Empty prior-source inventory")
    return mids, trees, prompts


def distinct_trees(rows, old_mids, old_trees, *, conservative_dates=True):
    """Exclude whole tree on ANY shared ID, parent link, or old/unknown timestamp.

    A new root with a shared reply cannot be salvaged by dropping that reply.
    When heldout identities are unavailable, the date cutoff separately rejects
    pre-snapshot trees. With complete release1 IDs, dates are diagnostic only.
    """
    rows = list(rows)
    mids, trees = set(), set()
    shared_tree, shared_message, old_date = set(), set(), set()
    for row in rows:
        mid, tree = row["message_id"], row["message_tree_id"]
        if not isinstance(mid, str) or not mid or mid in mids or not isinstance(tree, str) or not tree:
            raise ValueError("Invalid or duplicate OASST2 source ID")
        mids.add(mid)
        trees.add(tree)
        if tree in old_trees:
            shared_tree.add(tree)
        if mid in old_mids or row["parent_id"] in old_mids:
            shared_message.add(tree)
        if not new_timestamp(row["created_date"]):
            old_date.add(tree)
    blocked = shared_tree | shared_message | (old_date if conservative_dates else set())
    eligible = [row for row in rows if row["message_tree_id"] not in blocked]
    stats = {"raw_messages":len(mids), "raw_trees":len(trees),
             "shared_message_ids":len(mids & old_mids), "shared_tree_ids":len(trees & old_trees),
             "trees_with_shared_tree_id":len(shared_tree), "trees_with_shared_message_or_parent":len(shared_message),
             "trees_with_pre_snapshot_or_invalid_date":len(old_date), "excluded_overlap_or_date_trees":len(blocked),
             "remaining_messages":len(eligible), "remaining_trees":len(trees-blocked)}
    return eligible, stats


def read_dataset(base):
    manifest = json.loads((base/"manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Expected version 1 verified corpus manifest")
    data, owners, blocked = {}, {}, set()
    prompts_by_split = {}
    for split in SPLITS:
        path = base / f"{split}.jsonl"
        if sha(path) != manifest[split]["sha256"]:
            raise ValueError("Corrupt parent or prior split checksum")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if len(rows) != manifest[split]["records"] or not rows:
            raise ValueError("Parent or prior record count mismatch")
        data[split] = rows
        keys = set()
        for row in rows:
            group = row["group_id"]
            if owners.setdefault(group, split) != split:
                raise ValueError("Parent group leakage")
            keys.update(user_keys(row))
        prompts_by_split[split] = keys
        blocked.update(keys)
    for i, split in enumerate(SPLITS):
        if any(prompts_by_split[split] & prompts_by_split[other] for other in SPLITS[i+1:]):
            raise ValueError("Parent prompt leakage across splits")
    return data, manifest, blocked


def historical_prompts(root=ROOT):
    """Reserve user prompts in tracked data and reports, plus literal probes.

    Some evaluation schemas vary (question, prompt, user, task); conservative
    overblocking of unrelated text is safe for extraction. Never run probe code.
    """
    from production_data import existing_evaluation_prompts
    blocked = set(existing_evaluation_prompts(root))
    def visit(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if isinstance(value, str) and (key in {"prompt","question","user","task","instruction","input"}
                        or (key == "content" and obj.get("role") == "user")):
                    blocked.add(normalized(value))
                elif isinstance(value, (list, dict)):
                    visit(value)
        elif isinstance(obj, list):
            for item in obj:
                visit(item)
    for folder in ("data", "reports"):
        for path in sorted((root/folder).rglob("*")):
            if path.suffix == ".json":
                visit(json.loads(path.read_text(encoding="utf-8")))
            elif path.suffix == ".jsonl":
                for line in path.read_text(encoding="utf-8").splitlines():
                    visit(json.loads(line))
    # Newer read-only conversational probe cases were not included in the
    # original production builder's exact-prompt inventory.
    path = root/"src/conversation_style_probe.py"
    if path.is_file():
        for statement in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(statement, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "CASES" for t in statement.targets):
                if not isinstance(statement.value, (ast.List, ast.Tuple)):
                    raise ValueError("Unexpected conversational probe structure")
                for case in statement.value.elts:
                    if not isinstance(case, (ast.Tuple, ast.List)) or len(case.elts) < 2:
                        raise ValueError("Unexpected conversational probe case")
                    question = ast.literal_eval(case.elts[1])
                    if not isinstance(question, str):
                        raise ValueError("Unexpected conversational probe prompt")
                    blocked.add(normalized(question))
    return blocked - {""}


def build(base, old_parquet, new_parquet, output, prior_data=(), old_heldout=None):
    if output.exists():
        raise FileExistsError("Refusing to overwrite previous corpus")
    verify_file(old_parquet, OASST1_BYTES, OASST1_SHA)
    verify_file(new_parquet, SOURCE_BYTES, SOURCE_SHA)
    if old_heldout is not None:
        verify_file(old_heldout, OASST1_HELDOUT_BYTES, OASST1_HELDOUT_SHA)
    data, manifest, blocked = read_dataset(base)
    if manifest.get("oasst2_extension"):
        raise ValueError("Parent already contains OASST2 extension")
    for prior in prior_data:
        _, _, prompts = read_dataset(prior)
        blocked.update(prompts)
    blocked.update(historical_prompts())
    allowed_langs = set.intersection(*(set(r["language"] for r in data[k]) for k in SPLITS))
    import duckdb
    connection = duckdb.connect(":memory:", config={"autoinstall_known_extensions":"false","autoload_known_extensions":"false"})
    try:
        old_rows = connection.execute("""SELECT message_id,message_tree_id,
            CASE WHEN role='prompter' THEN text END FROM read_parquet(?)""", [str(old_parquet)]).fetchall()
        old_mids, old_trees, old_prompts = release1_inventory(old_rows)
        blocked.update(old_prompts)
        old_rows = None
        prior_train_messages, prior_train_trees = len(old_mids), len(old_trees)
        heldout_messages, heldout_trees = 0, 0
        if old_heldout is not None:
            # Explicit exclusion-only projection from the old heldout parquet.
            # Never select text, labels, contributor IDs, or any other column.
            heldout_rows = connection.execute(
                "SELECT message_id,message_tree_id FROM read_parquet(?)",
                [str(old_heldout)]).fetchall()
            excluded_mids, excluded_trees, _ = release1_inventory((m,t,None) for m,t in heldout_rows)
            if old_mids & excluded_mids or old_trees & excluded_trees:
                raise ValueError("Release1 official train/validation IDs overlap")
            heldout_messages, heldout_trees = len(excluded_mids), len(excluded_trees)
            old_mids.update(excluded_mids)
            old_trees.update(excluded_trees)
        candidate = connection.execute("""SELECT message_id,parent_id,message_tree_id,created_date,
            text,role,lang,review_count,review_result,deleted,rank,synthetic,detoxify,tree_state,labels
            FROM read_parquet(?)""", [str(new_parquet)])
        cols = [c[0] for c in candidate.description]
        rows, overlap = distinct_trees((dict(zip(cols,row)) for row in candidate.fetchall()), old_mids, old_trees, conservative_dates=old_heldout is None)
        # Same reviewed-path policy and deterministic cap as OASST1; no
        # source-label or content-safety threshold relaxed for yield.
        accepted, stats = candidate_paths(rows, allowed_langs, blocked)
    finally:
        connection.close()
    for lang_rows in accepted.values():
        for row in lang_rows:
            # candidate_paths hashes tree/path IDs. Rebind the source identity
            # before partitioning; never retain the wrong release metadata.
            row.update(group_id="oasst2-"+row["group_id"].removeprefix("oasst1-"),
                       source=SOURCE, category=CATEGORY, source_revision=REVISION)
    additions = partition(accepted)
    if not additions["train"]:
        raise ValueError("No accepted distinct multi-turn training paths")
    # Parent prefixes and previous extension metadata remain untouched.
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"dataset"
        stage.mkdir()
        parent_hashes = {k:manifest[k]["sha256"] for k in SPLITS}
        for k in SPLITS:
            path = stage/f"{k}.jsonl"
            original = (base/f"{k}.jsonl").read_bytes()
            if sha(base/f"{k}.jsonl") != parent_hashes[k] or (original and not original.endswith(b"\n")):
                raise ValueError("Parent changed or missing terminal newline")
            appended = "".join(json.dumps(r,ensure_ascii=False,sort_keys=True)+"\n" for r in additions[k])
            path.write_bytes(original+appended.encode("utf-8"))
            manifest[k] = summarize(data[k]+additions[k],sha(path))
        manifest["oasst2_extension"] = {
            "dataset":SOURCE,"revision":REVISION,"license":"Apache-2.0","train_file_sha256":SOURCE_SHA,
            "prior_train_sha256":OASST1_SHA,"prior_train_messages":prior_train_messages,"prior_train_trees":prior_train_trees,
            "prior_validation_exclusion_sha256":OASST1_HELDOUT_SHA if old_heldout is not None else None,
            "prior_validation_exclusion_messages":heldout_messages,
            "prior_validation_exclusion_trees":heldout_trees,
            "prior_validation_columns_read":["message_id","message_tree_id"] if old_heldout is not None else [],
            "overlap_policy":"all_release1_ids" if old_heldout is not None else "train_ids_and_conservative_date",
            "minimum_tree_timestamp_utc":None if old_heldout is not None else CUTOFF.isoformat(),
            "parent_split_sha256":parent_hashes,
            "prior_dataset_manifests":[sha(path/"manifest.json") for path in prior_data],
            "blocked_prompt_keys":len(blocked),"overlap_filter_counts":overlap,
            "path_filter_counts":dict(stats),"per_language_tree_cap":CAP,
            "additions":{k:summarize(additions[k],None) for k in SPLITS}}
        manifest.setdefault("limitations", []).extend([
            ("OASST2 train only. All OASST1 train and official validation tree/message/parent IDs excluded; "
             "OASST1 validation consulted solely for the two identity columns, never text/labels/contributor IDs.")
             if old_heldout is not None else
             ("OASST2 train only. OASST1 train shared tree/message/parent IDs and pre-snapshot "
              "or unknown timestamps excluded. No official validation parquet accessed."),
            "Exact normalized prompt dedup against OASST1 train prompts, all supplied prior corpus splits and versioned project prompts; no semantic dedup guarantee.",
            "Reconstructed reviewed paths are candidate examples, not human-gold tests. Safety and correctness require independent review."])
        (stage/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
        stage.rename(output)
    return manifest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--oasst1-train",type=Path,required=True)
    parser.add_argument("--oasst2-train",type=Path,required=True)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--oasst1-validation-ids",type=Path,
                      help="Previous-release validation identity-only exclusion file (preferred)")
    mode.add_argument("--conservative-date-only",action="store_true",
                      help="Explicitly run old-date diagnostic without previous validation file")
    parser.add_argument("--prior-data",type=Path,action="append",default=[])
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.base,args.oasst1_train,args.oasst2_train,args.output,args.prior_data,args.oasst1_validation_ids)["oasst2_extension"],
                     ensure_ascii=False,indent=2))
