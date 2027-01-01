"""Deterministically materialize a sealed long-context corpus; no network calls."""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

from training import gemma4_candidate as candidate

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "training/experiments/gemma4_e2b_long_context.json"
RECIPES = ROOT / "datasets/keye-gemma-long-context-v1/cases.jsonl"
SYSTEM = ROOT / "src/prompts/keye_system_v1.md"
RECIPE_KEYS = {"case_id", "split", "task", "position", "seed"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def config():
    return json.loads(CONFIG.read_text())


def system_prompt():
    if digest(SYSTEM) != config()["system_prompt_sha256"]:
        raise ValueError("pinned system prompt changed")
    return SYSTEM.read_text()


def read_jsonl(path, maximum=30000):
    rows = []
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if len(rows) >= maximum or len(line) > 4_000_000:
                raise ValueError("corpus exceeds row or line bound")
            if not line.strip():
                raise ValueError("blank JSONL row")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("invalid JSONL row")
            rows.append(row)
    return rows


def recipes():
    rows = read_jsonl(RECIPES, maximum=24)
    ids = set()
    coverage = set()
    for row in rows:
        if (set(row) != RECIPE_KEYS or row["split"] not in ("train", "holdout")
                or row["task"] not in ("needle", "multi_document")
                or row["position"] not in ("early", "middle", "late")
                or type(row["seed"]) is not int or not isinstance(row["case_id"], str)
                or row["case_id"] in ids):
            raise ValueError("invalid or duplicate long-context recipe")
        ids.add(row["case_id"])
        coverage.add((row["split"], row["task"], row["position"]))
    if len(rows) != 24 or sum(row["split"] == "train" for row in rows) != 12 or len(coverage) != 12:
        raise ValueError("incomplete long-context recipe coverage")
    return rows


def code(case, kind):
    return hashlib.sha256(f"{case['case_id']}:{case['seed']}:{kind}".encode()).hexdigest()[:16].upper()


def example(case, distractors):
    if type(distractors) is not int or not 0 <= distractors <= 32768:
        raise ValueError("invalid distractor count")
    case_id = case["case_id"]
    words = ("cedar", "harbor", "marble", "cobalt", "oasis", "tulip", "quartz", "river")
    filler = [f"Document D{i:05d}: archive category {words[(case['seed'] + i) % len(words)]}; "
              f"inventory reference {code(case, str(i))}; archived entry {i}, unrelated to target."
              for i in range(distractors)]
    position = {"early": 0.05, "middle": 0.5, "late": 0.95}[case["position"]]
    target = code(case, "target")
    if case["task"] == "needle":
        filler.insert(int(distractors * position), f"Document TARGET-{case_id}: validation code {target}.")
        answer = target
        question = f"What is the exact validation code in document TARGET-{case_id}? Return only the code."
    else:
        other = code(case, "other")
        first, second = sorted((int(distractors * position), int(distractors * (1 - position))))
        filler.insert(first, f"Document A-{case_id}: transfer code {target}.")
        filler.insert(second + 1, f"Document B-{case_id}: receipt code {other}.")
        answer = f"{target} | {other}"
        question = (f"Combine the transfer code in A-{case_id} and receipt code in B-{case_id}, "
                    "in that order, separated by ' | '. Return only those codes.")
    prompt = "Read the following fictional archive. Use only the two named records when required.\n\n" + "\n".join(filler) + "\n\n" + question
    return {"case_id": case_id, "split": case["split"], "task": case["task"],
            "position": case["position"], "distractors": distractors,
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]}


def measure(processor, row, system):
    messages = [{"role": "system", "content": system}] + candidate.dialogue(row)
    native = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False, enable_thinking=False)
    rendered, _ = candidate.render(messages, processor.tokenizer.bos_token)
    if native != rendered:
        raise ValueError("Gemma chat template changed")
    return len(processor.tokenizer(native, add_special_tokens=False).input_ids)


def materialize(processor, case, system, context):
    if type(context) is not int or not 512 <= context <= 131072:
        raise ValueError("unsupported context target")
    target = int(context * .95) - 128
    minimum = int(context * .80) - 128
    low, high = 0, 1
    if measure(processor, example(case, 0), system) > target:
        raise ValueError("base case exceeds token budget")
    while high < 32768 and measure(processor, example(case, high), system) <= target:
        high = min(32768, high * 2)
    while low < high:
        mid = (low + high + 1) // 2
        if measure(processor, example(case, mid), system) <= target:
            low = mid
        else:
            high = mid - 1
    row = example(case, low)
    ids, labels = candidate.encode(processor, row, system, context - 128)
    if not minimum <= len(ids) <= target:
        raise ValueError("could not materialize measured long-context length")
    if not 1 < sum(label != -100 for label in labels) < len(ids) // 2:
        raise ValueError("unexpected assistant supervision")
    row["token_count"] = len(ids)
    row["content_hash"] = content_hash(row)
    return row


def content_hash(row):
    return hashlib.sha256(canonical(candidate.dialogue(row)).encode()).hexdigest()


def parent_data(directory, manifest_path):
    """Verify screened input files against operator-retained immutable evidence."""
    cfg = config()
    data = json.loads(Path(manifest_path).read_text())
    if data.get("checkpoint_sha256") != cfg["parent_checkpoint_sha256"] or set(data.get("files", {})) != {"train.jsonl", "validation.jsonl"}:
        raise ValueError("screened parent manifest missing exact checkpoint/files")
    groups = []
    pinned_system = system_prompt().strip()
    for split in ("train", "validation"):
        meta = data["files"][split + ".jsonl"]
        path = Path(directory) / (split + ".jsonl")
        if path.is_symlink() or meta.get("sha256") != digest(path) or meta.get("records") != cfg["parent_records"][split]:
            raise ValueError("parent screened data checksum/count mismatch")
        rows = read_jsonl(path)
        if len(rows) != cfg["parent_records"][split]:
            raise ValueError("unexpected parent data row count")
        converted = []
        for row in rows:
            messages = row.get("messages")
            if isinstance(messages, list) and messages and isinstance(messages[0], dict) and messages[0].get("role") == "system":
                if not isinstance(messages[0].get("content"), str) or messages[0]["content"].strip() != pinned_system:
                    raise ValueError("parent system prompt mismatch")
                messages = messages[1:]
            if row.get("split") not in (None, split, "val" if split == "validation" else "train"):
                raise ValueError("parent split label mismatch")
            normalized = {"messages": messages}
            candidate.dialogue(normalized)
            converted.append(normalized)
        groups.append(converted)
    train, validation = groups
    a, b = {content_hash(row) for row in train}, {content_hash(row) for row in validation}
    if len(a) != len(train) or len(b) != len(validation) or a & b:
        raise ValueError("parent duplicate/overlap")
    return train, validation


def turn_keys(rows):
    return {candidate.normalized(message["content"]) for row in rows for message in candidate.dialogue(row)}


def assert_disjoint(train, holdout, parent_train, parent_validation):
    a = {content_hash(row) for row in train}
    b = {content_hash(row) for row in holdout}
    c = {content_hash(row) for row in parent_train}
    d = {content_hash(row) for row in parent_validation}
    new_train = {content_hash(row) for row in train if row.get("task") != "replay"}
    replay = a - new_train
    long_rows = [row for row in train if row.get("task") != "replay"]
    if (len(a) != len(train) or len(b) != len(holdout) or a & b or a & d
            or b & (c | d) or new_train & c or not replay <= c
            or turn_keys(train) & turn_keys(holdout) or turn_keys(train) & turn_keys(parent_validation)
            or turn_keys(holdout) & turn_keys(parent_train + parent_validation)
            or turn_keys(long_rows) & turn_keys(parent_train)):
        raise ValueError("train/holdout/replay leakage")


def prepare(processor, context, parent_train, parent_validation):
    cfg = config()
    if str(context) not in cfg["stages"]:
        raise ValueError("context must be a reviewed native stage")
    system = system_prompt()
    groups = {"train": [], "holdout": []}
    for case in recipes():
        row = materialize(processor, case, system, context)
        groups[row["split"]].append(row)
    held_turns = turn_keys(parent_validation)
    admitted = [row for row in parent_train if not turn_keys([row]) & held_turns]
    if len(admitted) < cfg["replay_records"]:
        raise ValueError("insufficient leak-free replay examples")
    selected = random.Random(cfg["seed"]).sample(admitted, cfg["replay_records"])
    for i, replay in enumerate(selected):
        row = {"case_id": f"lc-v1-replay-{i}", "split": "train", "task": "replay",
               "messages": candidate.dialogue(replay)}
        ids, _ = candidate.encode(processor, row, system, 1024)
        row["token_count"] = len(ids)
        row["content_hash"] = content_hash(row)
        groups["train"].append(row)
    assert_disjoint(groups["train"], groups["holdout"], parent_train, parent_validation)
    return groups


def verify_rows(rows, split, context, processor):
    system = system_prompt()
    for row in rows:
        if row.get("split") != split or row.get("content_hash") != content_hash(row):
            raise ValueError("row identity/split changed")
        limit = 1024 if row.get("task") == "replay" else context - 128
        ids, labels = candidate.encode(processor, row, system, limit)
        if len(ids) != row.get("token_count"):
            raise ValueError("stored token count differs from native encoding")
        if row.get("task") != "replay" and not int(context * .8) - 128 <= len(ids) <= int(context * .95) - 128:
            raise ValueError("long-context length not qualified")
        yield ids, labels
