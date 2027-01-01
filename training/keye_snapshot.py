"""Build the public KEYE seed or an isolated private experiment from reviewed inputs."""
import argparse
import hashlib
import json
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from privacy import contains_sensitive
from snapshot_prompt import PROMPT_VERSION, SYSTEM_PROMPT
from conversation_data import SPLITS, check_row, imported_family, normalize

HERE = ROOT / "datasets/keye-conversations-v2"
SYSTEM = {"role": "system", "content": SYSTEM_PROMPT}
ARCHIVE_MANIFEST = "b51147fe429426179ad19c9936326b4fdf30a968f3ec1134965ae300bca1ae52"
OLD_SYSTEM = "d7714b5faca8e2e58a41cfcfb900ad011b8f42e6aca414a4c46f234159c7aca6"
FROZEN = "6a1370bb5dcb5adbae1d8fa813c31a04071480dcf0f38ef0406cc53b4120d024"
WRAPPER = re.compile(r"</?(?:assistant_content|assistant_response|user_content|response_content)>", re.I)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packed(rows):
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                   for row in rows).encode()


def reviewed(archive):
    with zipfile.ZipFile(archive) as source:
        def read(name, expected):
            info = source.getinfo("analyst-tech-merged-v1/" + name)
            if info.file_size > 256 * 1024**2:
                raise ValueError("Unexpected source size")
            raw = source.read(info)
            if digest(raw) != expected:
                raise ValueError(f"Unverified pilot input {name}")
            return raw

        manifest = json.loads(read("manifest.json", ARCHIVE_MANIFEST))
        read("technical_provenance.json", manifest["technical_merge"]["provenance_sha256"])
        if manifest["holdout"]["sha256"] != FROZEN:
            raise ValueError("Unexpected holdout")
        for split in SPLITS:
            raw = read(split + ".jsonl", manifest[split]["sha256"])
            for line in raw.splitlines():
                row = json.loads(line)
                role = row["messages"][0]
                if role["role"] != "system" or digest(role["content"].encode()) != OLD_SYSTEM:
                    raise ValueError("Unexpected pilot role")
                row["messages"] = row["messages"][1:]
                check_row(row)
                imported_family(row)
                yield split, row


def benchmark_prompts():
    suite = ROOT / "eval/keye-v1"
    manifest = json.loads((suite / "manifest.json").read_bytes())
    prompts = set()
    for split in ("regression", "generalization"):
        raw = (suite / f"{split}.jsonl").read_bytes()
        if digest(raw) != manifest[split]["sha256"]:
            raise ValueError("Unverified evaluation set")
        for line in raw.splitlines():
            prompts.update(normalize(turn) for turn in json.loads(line)["turns"])
    return prompts


def build(archive=None):
    refs = (ROOT / "config/keye-references.json").read_bytes()
    sources = {"keye-reference/" + name for name in json.loads(refs)}
    seed = (HERE / "seed.jsonl").read_bytes()
    sets = {name: [] for name in SPLITS}
    groups, blocked = set(), benchmark_prompts()
    quarantined = []

    def admit(split, row, original):
        messages = check_row(row)
        if row["group_id"] in groups:
            raise ValueError("Duplicate group")
        groups.add(row["group_id"])
        for msg in messages:
            content = msg["content"]
            if WRAPPER.search(content) or (original and contains_sensitive(content)):
                raise ValueError("Sensitive data or wrapper in " + row["group_id"])
            if msg["role"] == "user":
                key = normalize(content)
                if key in blocked:
                    raise ValueError("Duplicate or evaluation prompt in " + row["group_id"])
                blocked.add(key)
        if not original and split != "holdout" and any(contains_sensitive(m["content"]) for m in messages):
            quarantined.append(digest(row["group_id"].encode()))
            return
        if split != "holdout" or original:
            sets[split].append({**row, "messages": [SYSTEM, *messages]})

    if archive:
        for split, row in reviewed(archive):
            admit(split, row, False)
    for line in seed.splitlines():
        row = json.loads(line)
        split = row.pop("split")
        if row["messages"][0]["role"] != "user" or row["source"] not in sources | {"keye-original/v2"}:
            raise ValueError("Unrecognized seed provenance")
        if (row["source"] in sources) != (row["category"] == "technical_qa"):
            raise ValueError("Technical reference mismatch")
        admit(split, row, True)
    files = {name: packed(rows) for name, rows in sets.items()}
    meta = {
        "dataset": "keye-conversations-v2-" + ("private" if archive else "seed"),
        "quarantined_group_sha256": quarantined,
        "seed_sha256": digest(seed),
        "references_sha256": digest(refs),
        "pilot_manifest_sha256": ARCHIVE_MANIFEST if archive else None,
        "external_frozen_holdout_sha256": FROZEN,
        "system_prompt_migration": {"version": PROMPT_VERSION, "system_prompt_sha256": digest(SYSTEM_PROMPT.encode()),
                                    "records": sum(map(len, sets.values()))},
    }
    for name, rows in sets.items():
        meta[name] = {"records": len(rows), "sha256": digest(files[name]),
                      "languages": dict(Counter(row["language"] for row in rows)),
                      "categories": dict(Counter(row["category"] for row in rows))}
    return meta, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    meta, files = build(args.archive)
    expected = json.loads((HERE / "manifest.json").read_bytes())
    if meta != expected["private" if args.archive else "seed"]:
        raise ValueError("Snapshot differs from reviewed manifest")
    args.output.mkdir(exist_ok=False, parents=True, mode=0o700)
    for name, raw in files.items():
        (args.output / f"{name}.jsonl").write_bytes(raw)
    (args.output / "manifest.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")
    print(json.dumps({s: meta[s]["records"] for s in SPLITS}))


if __name__ == "__main__":
    main()
