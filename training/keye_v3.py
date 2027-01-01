"""Reproduce the versioned conversation experiment without exporting private input."""
import argparse
import ast
import json
import operator
import re
import shutil
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import keye_snapshot as old
from keye_snapshot import ROOT, SPLITS, digest, packed, normalize, check_row, contains_sensitive
from conversation_data import DEFAULT_CONFIG, GSM, V3_VERSION, v3_prompt, published_manifest

HERE = ROOT / "datasets/keye-conversations-v3"
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
CALC = re.compile(r"<<([^<>]+)>>")
UNSAFE = re.compile(r"(?i)<\|[^>]*\|>|</?(?:assistant|user|system|tool)>|https?://|(?:^|\n)(?:assistant|system|user):")
GENERIC = re.compile(r"(?i)^(?:as an ai (?:language )?model|i am an ai language model|i cannot assist with that)")


def calculate(expr):
    if not re.fullmatch(r"[-+*/(). 0-9]{1,96}", expr):
        raise ValueError("unsupported expression")

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            literal = ast.get_source_segment(expr, node)
            if re.fullmatch(r"(?:[0-9]{1,14}(?:\.[0-9]{0,10})?|\.[0-9]{1,10})", literal):
                return Fraction(literal)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -visit(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError("unsupported operation")

    return visit(ast.parse(expr, mode="eval").body)


def arithmetic(item):
    question = " ".join(item["question"].replace("\u200b", "").split())
    body, final = item["answer"].split("####")
    final = final.strip().replace(",", "")
    steps = CALC.findall(body)
    if len(steps) < 2 or len(steps) > 12 or not re.fullmatch(r"-?\d{1,12}", final):
        raise ValueError("step_count_or_final")
    lines = []
    for step in steps:
        expr, result = [v.strip() for v in re.sub(r"(?<=\d),(?=\d{3}\b)", "", step).split("=")]
        if not re.fullmatch(r"-?\d{1,14}(?:\.\d{1,10})?", result) or calculate(expr) != Fraction(result):
            raise ValueError("unchecked_equation")
        lines.append(f"{expr} = {result}")
    if Fraction(result) != int(final):
        raise ValueError("final_disagreement")
    return {"group_id": "gsm-" + digest(normalize(question).encode()), "language": "en", "category": "arithmetic",
            "source": GSM, "messages": [{"role": "user", "content": question},
                                         {"role": "assistant", "content": "\n".join(lines)}]}


class PromptIndex:
    def __init__(self):
        self.signatures = set()
        self.postings = defaultdict(list)
        self.shingles = []

    def keys(self, text):
        words = re.findall(r"\w+|[^\x00-\x7f]", re.sub(r"\d+", "0", normalize(text)))
        features = frozenset(zip(words, words[1:])) if len(words) >= 6 else frozenset()
        return (normalize(text), " ".join(words) if len(words) >= 6 else normalize(text)), features

    def contains(self, text):
        keys, features = self.keys(text)
        if self.signatures.intersection(keys):
            return True
        if not features:
            return False
        k = int(.2 * len(features)) + 1
        for feature in sorted(features, key=lambda f: len(self.postings.get(f, ())))[:k]:
            for i in self.postings.get(feature, ()):
                other = self.shingles[i]
                if min(len(other), len(features)) >= .8 * max(len(other), len(features)):
                    if len(features & other) >= .8 * len(features | other):
                        return True
        return False

    def add(self, text):
        keys, features = self.keys(text)
        self.signatures.update(keys)
        for feature in features:
            self.postings[feature].append(len(self.shingles))
        self.shingles.append(features)


def reserve(index, archive):
    for text in old.benchmark_prompts():
        index.add(text)
    suite = ROOT / "eval/keye-v3"
    raw = (suite / "blind.jsonl").read_bytes()
    if digest(raw) != json.loads((suite / "manifest.json").read_bytes())["blind"]["sha256"]:
        raise ValueError("Blind split changed")
    for line in raw.splitlines():
        for text in json.loads(line)["turns"]:
            index.add(text)
    if archive:
        for name, row in old.reviewed(archive):
            if name == "holdout":
                for msg in check_row(row)[::2]:
                    index.add(msg["content"])


def statistics(rows):
    result = {}
    for key in ("category", "source", "language"):
        result[key] = dict(Counter(r[key] for r in rows))
    result["turns"] = dict(Counter(str(len(check_row(r)) // 2) for r in rows))
    return result


def build(gsm, archive=None):
    sources = (HERE / "sources.json").read_bytes()
    inventory = json.loads(sources)
    if digest(gsm) != inventory[GSM]["source_sha256"] or digest(
            (HERE / "GSM8K-LICENSE.txt").read_bytes()) != inventory[GSM]["notice_sha256"]:
        raise ValueError("Unverified GSM8K input")
    meta, previous = old.build(archive)
    if meta != json.loads((old.HERE / "manifest.json").read_bytes())["private" if archive else "seed"]:
        raise ValueError("Parent snapshot mismatch")
    seed = (HERE / "seed.jsonl").read_bytes()
    references = json.loads((ROOT / "config/keye-references.json").read_bytes())
    inputs = {name: [] for name in SPLITS}
    for line in seed.splitlines():
        row = json.loads(line)
        source = row["source"]
        if source != "keye-original/v3" and source not in {"keye-v3/" + k for k in inventory.keys() | references.keys()}:
            raise ValueError("Unknown reference")
        inputs[row.pop("split")].append(row)
    groups, index, rejected, answers = set(), PromptIndex(), Counter(), Counter()
    reserve(index, archive)
    sets = {name: [] for name in SPLITS}

    def admit(split, row, origin):
        messages = check_row(row)
        questions = [m["content"] for m in messages[::2]]
        replies = [normalize(m["content"]) for m in messages[1::2]]
        if row["group_id"] in groups:
            raise ValueError("Repeated group")
        groups.add(row["group_id"])
        if any(contains_sensitive(m["content"]) or old.WRAPPER.search(m["content"]) or UNSAFE.search(m["content"]) for m in messages):
            reason = "privacy_or_markup"
        elif any(index.contains(text) for text in questions):
            reason = "reserved_or_near_duplicate"
        elif any(GENERIC.match(text) or answers[text] >= 3 for text in replies):
            reason = "generic_or_repeated"
        else:
            for text in questions:
                index.add(text)
            answers.update(replies)
            sets[split].append({**row, "prompt_version": V3_VERSION,
                                "messages": [{"role": "system", "content": v3_prompt()}, *messages]})
            return
        if origin == "seed":
            raise ValueError(f"Rejected authored group {row['group_id']} ({reason})")
        rejected[f"{origin}/{split}/{reason}"] += 1

    for name in ("holdout", "validation", "train"):
        for row in inputs[name]:
            admit(name, row, "seed")
        for line in previous[name].splitlines():
            admit(name, json.loads(line), "parent")
    for line in gsm.splitlines():
        try:
            row = arithmetic(json.loads(line))
        except (ValueError, SyntaxError, ArithmeticError) as exc:
            label = str(exc) if str(exc) in ("step_count_or_final", "final_disagreement", "unchecked_equation") else "unsupported"
            rejected["gsm/train/" + label] += 1
            continue
        admit("train", row, "gsm")
    files = {name: packed(rows) for name, rows in sets.items()}
    result = {"dataset": "keye-conversations-v3-" + ("private" if archive else "public"),
              "parent_dataset": meta["dataset"], "parent_train": meta["train"]["sha256"],
              "external_frozen_holdout_sha256": old.FROZEN, "seed_sha256": digest(seed),
              "sources_sha256": digest(sources), "rejected": dict(rejected),
              "sampling_weights": json.loads(DEFAULT_CONFIG.read_bytes())["sampling_weights"],
              "system_prompt_migration": {"version": V3_VERSION, "system_prompt_sha256": digest(v3_prompt().encode()),
                                          "records": sum(map(len, sets.values()))}}
    for name, rows in sets.items():
        result[name] = {"sha256": digest(files[name]), "records": len(rows), **statistics(rows)}
    return result, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--gsm", type=Path, required=True)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--output", type=Path)
    target.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    meta, files = build(args.gsm.read_bytes(), args.archive)
    if args.inspect:
        print(json.dumps(meta, indent=2, sort_keys=True))
        return
    if published_manifest(meta) != json.loads((HERE / "manifest.json").read_bytes()).get("private" if args.archive else "public"):
        raise ValueError("Snapshot differs from reviewed manifest")
    args.output.mkdir(exist_ok=False, parents=True, mode=0o700)
    for name, raw in files.items():
        (args.output / f"{name}.jsonl").write_bytes(raw)
    shutil.copyfile(HERE / "GSM8K-LICENSE.txt", args.output / "GSM8K-LICENSE.txt")
    (args.output / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print({name: meta[name]["records"] for name in SPLITS})


if __name__ == "__main__":
    main()
