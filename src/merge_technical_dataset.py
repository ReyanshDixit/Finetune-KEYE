"""Append reviewed technical QA to a pinned exact-system snapshot; no model training."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from snapshot_prompt import SYSTEM_PROMPT, PROMPT_VERSION
from conversation_data import (DEFAULT_CONFIG, SPLITS, check_row, imported_family, normalize,
                           read_splits, require_current_system_snapshot, sha256,
                           load_training_config, configured_weights)

FIELDS = {"language","category","source","group_id","messages"}
ROLE = {"role":"system","content":SYSTEM_PROMPT}
# A single audited rewrite removes an executable role-control token. All other
# reviewed answers are preserved exactly. The source excerpt is kept externally.
MARKER_GROUP = "tech-16c911aaa775e0dd59a06f1ab3ec7531600c070cde9043fa086f5b7abf62b21c"
MARKER_OLD = "When `add_generation_prompt=True`, `<|im_start|>assistant` is added at the end to indicate the start of an `assistant` message. This lets the model know an `assistant` response is next."
MARKER_SAFE = "When `add_generation_prompt=True`, the assistant role prefix is appended to the formatted conversation to signal that an assistant response comes next."

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def row_line(row):
    return json.dumps(row,ensure_ascii=False,sort_keys=True)+"\n"

def materialize_technical(row):
    if row.get("category") != "technical_qa" or row.get("language") != "en" or row.get("training_eligible") is not False:
        raise ValueError("Unreviewed or unexpected technical record")
    if set(row) != FIELDS|{"provenance","training_eligible"} or row["messages"][0] != ROLE:
        raise ValueError("Technical row schema/prompt mismatch")
    converted = {key:row[key] for key in FIELDS}
    converted["messages"] = [dict(m) for m in row["messages"]]
    transformation = None
    if row["group_id"] == MARKER_GROUP:
        if converted["messages"][-1] != {"role":"assistant","content":MARKER_OLD}:
            raise ValueError("Reserved marker example changed")
        converted["messages"][-1]["content"] = MARKER_SAFE
        transformation = "Reviewed role-marker-safe paraphrase; original evidence retained."
    check_row(converted)
    imported_family(converted)
    provenance = row["provenance"]
    if (not isinstance(provenance,dict) or row["source"] != provenance.get("source_url")
            or not provenance.get("license") or not provenance.get("evidence_sha256")
            or hashlib.sha256(provenance["evidence"].encode()).hexdigest()!=provenance["evidence_sha256"]):
        raise ValueError("Technical provenance mismatch")
    return converted,{"source_provenance":provenance,"original_messages":row["messages"],
                      "transformation":transformation}

def split_stats(rows, path):
    return {
        "records":len(rows),"groups":len({r["group_id"] for r in rows}),
        "languages":dict(Counter(r["language"] for r in rows)),
        "groups_by_language":dict(Counter(r["language"] for r in rows)),
        "categories":dict(Counter(r["category"] for r in rows)),
        "multi_turn":sum(len(check_row(r))>2 for r in rows),
        "multi_turn_by_language":dict(Counter(r["language"] for r in rows if len(check_row(r))>2)),
        "assistant_turns":sum(len(check_row(r))//2 for r in rows),
        "sha256":sha256(path),"parquet_sha256":sha256(path.with_suffix(".parquet"))}

def merge(baseline, technical, output, config):
    import pyarrow as pa
    import pyarrow.parquet as pq
    cfg=load_training_config(config)
    for source, key in ((baseline,"baseline_manifest_sha256"),(technical,"technical_manifest_sha256")):
        if sha256(source/"manifest.json")!=cfg[key]:raise ValueError("Pinned input manifest mismatch")
    base_rows,_=read_splits(baseline)
    require_current_system_snapshot(baseline,base_rows)
    base_manifest=read_json(baseline/"manifest.json");tech_manifest=read_json(technical/"manifest.json")
    if tech_manifest["prompt_sha256"]!=cfg["system_prompt_sha256"] or tech_manifest["status"]!="reviewed_candidate_not_training_approved":
        raise ValueError("Unexpected reviewed technical corpus")
    old_texts={normalize(m["content"]) for rows in base_rows.values() for row in rows for m in check_row(row)}
    provenance={}; additions={}; sources={}
    for split in SPLITS[:2]:
        p=technical/(split+".jsonl")
        metrics=tech_manifest["splits"][split]
        if sha256(p)!=metrics["sha256"]:raise ValueError("Technical split hash mismatch")
        rows=[json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        if len(rows)!=metrics["rows"]:raise ValueError("Technical split count mismatch")
        additions[split]=[]
        for original in rows:
            row,meta=materialize_technical(original)
            if row["group_id"] in provenance:raise ValueError("Repeated technical group")
            for m in check_row(row):
                signature=normalize(m["content"])
                if signature in old_texts:raise ValueError("New exact text overlap")
                old_texts.add(signature)
            doc=meta["source_provenance"]["source"]
            if sources.setdefault(doc,split)!=split:raise ValueError("Technical source partition leakage")
            provenance[row["group_id"]]={**meta,"split":split}
            additions[split].append(row)
    additions["holdout"]=[]
    if output.exists():raise FileExistsError("Output must be a new snapshot")
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as td:
        stage=Path(td)/"dataset";stage.mkdir()
        manifest=dict(base_manifest);files={}
        for split in SPLITS:
            inpath=baseline/(split+".jsonl");inparq=inpath.with_suffix(".parquet")
            if sha256(inparq)!=base_manifest[split]["parquet_sha256"]:
                raise ValueError("Baseline parquet hash mismatch")
            if [json.loads(s) for s in pq.read_table(inparq)["record_json"].to_pylist()]!=base_rows[split]:
                raise ValueError("Baseline JSONL/Parquet mismatch")
            path=stage/inpath.name
            shutil.copyfile(inpath,path)
            if additions[split]:
                with path.open("a",encoding="utf-8") as f:
                    for row in additions[split]:f.write(row_line(row))
                serialized=path.read_text(encoding="utf-8").splitlines()
                pq.write_table(pa.table({"record_json":pa.array(serialized,type=pa.string())}),path.with_suffix(".parquet"))
            else:
                shutil.copyfile(inparq,path.with_suffix(".parquet"))
            rows=base_rows[split]+additions[split]
            if [json.loads(s) for s in pq.read_table(path.with_suffix(".parquet"))["record_json"].to_pylist()]!=rows:
                raise ValueError("Merged JSONL/Parquet mismatch")
            manifest[split]={**base_manifest[split],**split_stats(rows,path)}
            files[path.name]={"records":len(rows),"system_roles":len(rows),
                              "sha256":sha256(path),"parquet_sha256":sha256(path.with_suffix(".parquet"))}
            if split=="holdout" and (sha256(path)!=sha256(inpath) or sha256(path.with_suffix(".parquet"))!=sha256(inparq)):
                raise ValueError("Frozen holdout drift")
        shutil.copyfile(stage/"validation.jsonl",stage/"val.jsonl")
        shutil.copyfile(stage/"validation.parquet",stage/"val.parquet")
        (stage/"technical_provenance.json").write_text(json.dumps(provenance,sort_keys=True,ensure_ascii=False,indent=2)+"\n")
        count=sum(x["records"] for x in files.values())
        manifest["system_prompt_migration"]={"version":PROMPT_VERSION,"system_prompt_sha256":cfg["system_prompt_sha256"],
            "source_manifest_sha256":cfg["baseline_manifest_sha256"],"records":count,"system_roles":count,
            "files":files,"source_unchanged":True,"training_or_deployment_performed":False}
        manifest["technical_merge"]={"config_sha256":sha256(config),
             "baseline_manifest_sha256":cfg["baseline_manifest_sha256"],
             "technical_manifest_sha256":cfg["technical_manifest_sha256"],
             "sampling_weights":cfg["sampling_weights"],"split_additions":{k:len(v) for k,v in additions.items()},
             "source_documents":len(sources),"split_policy":"preserve all prior assignments; append reviewed source-disjoint splits",
             "validation_alias_sha256":sha256(stage/"val.jsonl"),
             "provenance_sha256":sha256(stage/"technical_provenance.json"),
             "reserved_marker_rewrites":sum(v["transformation"] is not None for v in provenance.values()),
             "holdout_byte_identical":True,"training_performed":False}
        (stage/"manifest.json").write_text(json.dumps(manifest,sort_keys=True,ensure_ascii=False,indent=2)+"\n")
        merged,_=read_splits(stage);require_current_system_snapshot(stage,merged)
        configured_weights(stage,config)
        if sha256(baseline/"manifest.json")!=cfg["baseline_manifest_sha256"] or sha256(technical/"manifest.json")!=cfg["technical_manifest_sha256"]:
            raise ValueError("Input manifests changed during merge")
        for split in SPLITS:
            if sha256(baseline/(split+".jsonl"))!=base_manifest[split]["sha256"]:
                raise ValueError("Parent split changed during merge")
        stage.rename(output)
    return {"splits":{s:manifest[s]["records"] for s in SPLITS},"manifest_sha256":sha256(output/"manifest.json"),
            "technical_merge":manifest["technical_merge"]}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=DEFAULT_CONFIG)
    p.add_argument("--baseline",type=Path);p.add_argument("--technical",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args();cfg=load_training_config(a.config);root=Path(__file__).resolve().parents[1]
    print(json.dumps(merge(a.baseline or root/cfg["baseline_path"],a.technical or root/cfg["technical_data_path"],
                           a.output or root/cfg["dataset_path"],a.config),indent=2))
