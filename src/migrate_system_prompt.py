"""Materialize a versioned exact-system-role JSONL/Parquet snapshot without mutating sources."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from snapshot_prompt import SYSTEM_PROMPT, PROMPT_VERSION

PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()
ROLE = {"role": "system", "content": SYSTEM_PROMPT}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def use_system(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Invalid message list")
    if isinstance(messages[0], dict) and messages[0].get("role") == "system":
        messages = messages[1:]
    if not messages or messages[0].get("role") != "user":
        raise ValueError("Expected a nonempty user-led conversation")
    if any(not isinstance(m, dict) or set(m) != {"role", "content"}
           or m["role"] not in {"user", "assistant", "tool_call", "tool_response", "tool"}
           or not isinstance(m["content"], str) for m in messages):
        raise ValueError("Unexpected role or content")
    return [dict(ROLE), *(dict(m) for m in messages)]


def migrate_row(row):
    """Preserve original sample fields, responses, split and provenance; replace only system."""
    if not isinstance(row, dict):
        raise ValueError("Expected a record object")
    out = dict(row)
    if "tokens" in row:
        out["token_count_status"] = "historical_pre_migration_not_current"
    if "system" in row:
        out["system"] = SYSTEM_PROMPT
    if "messages" in row:
        out["messages"] = use_system(row["messages"])
    elif all(k in row for k in ("history", "prompt", "chosen", "rejected")):
        history = row["history"]
        if not isinstance(history, list):
            raise ValueError("Invalid preference history")
        prefix = [*history, {"role":"user","content":row["prompt"]}]
        out["chosen_messages"] = use_system([*prefix, {"role":"assistant","content":row["chosen"]}])
        out["rejected_messages"] = use_system([*prefix, {"role":"assistant","content":row["rejected"]}])
        # Preserve original user/assistant history after removing an old system
        # role if present: the trainer owns exactly one system message.
        out["history"] = prefix[:-1][1:] if prefix and prefix[0].get("role")=="system" else history
    elif "user" in row and "assistant" in row:
        out["messages"] = use_system([{"role":"user","content":row["user"]},
                                     {"role":"assistant","content":row["assistant"]}])
    elif "task" in row and "solution" in row:
        out["messages"] = use_system([{"role":"user","content":row["task"]},
                                     {"role":"assistant","content":row["solution"]}])
    elif "prompt" in row and isinstance(row["prompt"],str):
        # Prompt-only safety/evaluation examples remain prompt-only.
        out["messages"] = use_system([{"role":"user","content":row["prompt"]}])
    else:
        raise ValueError("Unsupported dataset schema; no silent record skip")
    for key in ("chosen_messages","rejected_messages"):
        if key in row:
            out[key]=use_system(row[key])
    verify_row(out)
    return out


def verify_row(row):
    keys = [k for k in ("messages","chosen_messages","rejected_messages") if k in row]
    if not keys or ("system" in row and row["system"] != SYSTEM_PROMPT):
        raise ValueError("Missing or incorrect canonical system role")
    for key in keys:
        messages = row[key]
        if messages[0] != ROLE or any(m.get("role") == "system" for m in messages[1:]):
            raise ValueError("Noncanonical or duplicate system role")
        if use_system(messages) != messages:
            raise ValueError("Invalid message shape")
    return len(keys)


def source_rows(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def migrate(source, output, *, expected_manifest=None):
    import pyarrow as pa
    import pyarrow.parquet as pq
    source, output = source.resolve(), output.resolve()
    if not source.is_dir() or source == output or source in output.parents or output.exists():
        raise ValueError("Select an existing source and a new separate output directory")
    parent_manifest = source / "manifest.json"
    old_manifest = None
    parent_hash = None
    if parent_manifest.is_file():
        parent_hash = sha(parent_manifest)
        if expected_manifest and parent_hash != expected_manifest:
            raise ValueError("Pinned source manifest mismatch")
        old_manifest = json.loads(parent_manifest.read_text(encoding="utf-8"))
    elif expected_manifest:
        raise ValueError("Pinned source manifest missing")
    def declared_split(name):
        if not old_manifest:
            return None
        direct=old_manifest.get(name)
        nested=old_manifest.get("splits",{})
        return direct if isinstance(direct,dict) else nested.get(name) if isinstance(nested,dict) else None

    originals = sorted(source.rglob("*.jsonl"))
    if not originals:
        raise ValueError("No JSONL datasets")
    jsonl_set = {p.with_suffix(".parquet") for p in originals}
    if any(p not in jsonl_set for p in source.rglob("*.parquet")):
        raise ValueError("Unpaired Parquet input; no silent skip")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp)/"dataset"
        stage.mkdir()
        stats = {}
        for path in originals:
            rel = path.relative_to(source)
            before=sha(path)
            if path.parent == source and old_manifest:
                split=declared_split(path.stem)
                if isinstance(split,dict) and "sha256" in split and split["sha256"]!=before:
                    raise ValueError("Source split checksum mismatch")
            original=list(source_rows(path))
            if path.parent == source and isinstance(declared_split(path.stem),dict):
                declared=declared_split(path.stem).get("records")
                if declared is not None and declared!=len(original):
                    raise ValueError("Source split count mismatch")
            paired=path.with_suffix(".parquet")
            paired_hash=None
            if paired.is_file():
                paired_hash=sha(paired)
                table=pq.read_table(paired)
                if table.column_names!=["record_json"] or [json.loads(x) for x in table["record_json"].to_pylist()]!=original:
                    raise ValueError("JSONL/Parquet disagreement before migration")
            rows=[migrate_row(r) for r in original]
            serialized=[json.dumps(r,ensure_ascii=False,sort_keys=True) for r in rows]
            target=stage/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_text("".join(line+"\n" for line in serialized),encoding="utf-8")
            pq.write_table(pa.table({"record_json":pa.array(serialized,type=pa.string())}),target.with_suffix(".parquet"))
            restored=list(source_rows(target))
            parquet=[json.loads(x) for x in pq.read_table(target.with_suffix(".parquet"))["record_json"].to_pylist()]
            if restored!=rows or parquet!=rows or len(restored)!=len(original):
                raise ValueError("Migration roundtrip failed")
            count=sum(verify_row(row) for row in restored)
            if sha(path)!=before or paired_hash is not None and sha(paired)!=paired_hash:
                raise ValueError("Source changed during migration")
            stats[str(rel)]={"records":len(rows),"system_roles":count,"parent_sha256":before,
                "parent_parquet_sha256":paired_hash,"sha256":sha(target),"parquet_sha256":sha(target.with_suffix(".parquet"))}
        if parent_hash and sha(parent_manifest)!=parent_hash:
            raise ValueError("Source manifest changed")
        # Preserve prior provenance and per-split attributes for the frozen snapshot reader.
        result=dict(old_manifest) if old_manifest else {}
        parent_prompt_hashes={k:result[k] for k in ("prompt_sha256","system_prompt_sha256") if k in result}
        if isinstance(result.get("splits"),dict):
            result["splits"]=dict(result["splits"])
        for k in parent_prompt_hashes:
            result[k]=PROMPT_HASH
        if "token_distribution" in result or "tool_serialized_token_distribution" in result:
            result["historical_token_metrics"]={k:result.pop(k) for k in ("token_distribution","token_distribution_scope","tool_serialized_token_distribution") if k in result}
            result["token_count_status"]="historical_pre_migration_not_current"
        for rel,stat in stats.items():
            path=Path(rel)
            if path.parent==Path(".") and isinstance(result.get(path.stem),dict):
                result[path.stem]={**result[path.stem],"records":stat["records"],"sha256":stat["sha256"],
                                   "parquet_sha256":stat["parquet_sha256"]}
            elif path.parent==Path(".") and isinstance(result.get("splits",{}).get(path.stem),dict):
                result["splits"][path.stem]={**result["splits"][path.stem],"records":stat["records"],
                    "sha256":stat["sha256"],"parquet_sha256":stat["parquet_sha256"]}
        result["system_prompt_migration"]={"version":PROMPT_VERSION,"system_prompt_sha256":PROMPT_HASH,
            "source_manifest_sha256":parent_hash,"source_prompt_hashes":parent_prompt_hashes,"files":stats,"records":sum(x["records"] for x in stats.values()),
            "system_roles":sum(x["system_roles"] for x in stats.values()),"source_unchanged":True,
            "training_or_deployment_performed":False}
        (stage/"manifest.json").write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+"\n",encoding="utf-8")
        if output.exists():
            raise FileExistsError("Output created during migration")
        stage.rename(output)
    return result["system_prompt_migration"]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--expect-manifest")
    args=p.parse_args()
    print(json.dumps(migrate(args.source,args.output,expected_manifest=args.expect_manifest),indent=2))


if __name__ == "__main__":
    main()
