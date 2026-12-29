"""Construct a pinned, local-only multilingual dialogue dataset for candidate SFT."""
import argparse
import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch import hashfile
from fetch_multilingual import AYA_REVISION, AYA_SHA, AYA_PATH
from multilingual_data import CODES, SCRIPTS, RISK
from prepare import clean
from prompt_guard import reserved_markers, suspicious_request
from snapshot_prompt import SYSTEM_PROMPT
from prompt_system import with_system_messages

ROOT = Path(__file__).resolve().parents[1]
CURATED = ROOT / "data/production/dialogues.jsonl"
DEFAULT_OUTPUT = ROOT / ".cache/datasets/production-multilingual"
SPLITS = ("train", "validation", "holdout")
# Limit dominant languages instead of simply training on the largest groups.
# Lower-resource languages retain all eligible examples up to the limit.
CAP = 600
CODES = {**CODES, "mar":"mr", "pan":"pa", "mal":"ml", "kan":"kn", "urd":"ur",
         "npi":"ne", "deu":"de", "kor":"ko", "rus":"ru", "ita":"it", "vie":"vi",
         "tur":"tr", "ind":"id", "nld":"nl", "pol":"pl", "tha":"th",
         "acq":"acq", "ajp":"ajp", "als":"als", "amh":"am", "ars":"ars", "ary":"ary",
         "arz":"arz", "ceb":"ceb", "ckb":"ckb", "dan":"da", "ell":"el", "eus":"eu",
         "fil":"fil", "fin":"fi", "gle":"ga", "hat":"ht", "hau":"ha", "hun":"hu",
         "ibo":"ig", "jav":"jv", "kir":"ky", "lit":"lt", "mya":"my", "nso":"nso",
         "nya":"ny", "pbt":"pbt", "pes":"fa", "plt":"plt", "sin":"si", "sna":"sn",
         "snd":"sd", "som":"so", "srp":"sr", "sun":"su", "swe":"sv", "swh":"sw",
         "ukr":"uk", "wol":"wo", "xho":"xh", "yor":"yo", "zsm":"zsm", "zul":"zu"}
SCRIPTS = {**SCRIPTS, "mr":r"[\u0900-\u097f]", "ne":r"[\u0900-\u097f]",
           "pa":r"[\u0a00-\u0a7f]", "ml":r"[\u0d00-\u0d7f]", "kn":r"[\u0c80-\u0cff]",
           "ur":r"[\u0600-\u06ff]", "ko":r"[\uac00-\ud7af]", "ru":r"[\u0400-\u04ff]",
           "th":r"[\u0e00-\u0e7f]", "bn":r"[\u0980-\u09ff]", "am":r"[\u1200-\u137f]",
           "el":r"[\u0370-\u03ff\u1f00-\u1fff]", "my":r"[\u1000-\u109f]",
           "si":r"[\u0d80-\u0dff]", "ky":r"[\u0400-\u04ff]",
           "uk":r"[\u0400-\u04ff]", "sr":r"[\u0400-\u04ffA-Za-z]",
           "pa":r"[\u0a00-\u0a7f\u0600-\u06ff]",
           **{lang:r"[\u0600-\u06ff]" for lang in ("acq","ajp","ars","ary","arz","ckb","pbt","fa","sd")}}
EMOJI = re.compile(r"[\U0001f300-\U0001faff]")
CONTACT = re.compile(r"(?i)https?://|www\.|(?:\+?\d[\s().-]*){9,}|\b(?:api[_ -]?key|access[_ -]?token|bearer)\b")
# Evaluation identifiers reserved before model training. Protect against
# accidental copying across languages as well as whole-prompt matches.
RESERVED = re.compile(r"(?i)zephyr[\s-]*81|rook[\s-]*47|kestrel[\s-]*29")
LANGUAGES = frozenset(CODES.values()) | {"hinglish"}
AYA_SOURCE = "CohereLabs/aya_dataset train"
ORIGINAL_SOURCE = "original synthetic dialogues v1"
OASST_SOURCE = "OpenAssistant/oasst1 train"
OASST_REVISION = "ce64ff01fbdce79f3e2113de946700d16c591d32"


def canonical(value):
    """Normalize whitespace, case, and compatibility/punctuation for dedup."""
    return " ".join("".join(
        c if not unicodedata.category(c).startswith("P") else " "
        for c in unicodedata.normalize("NFKC", value).casefold()
        if unicodedata.category(c) != "Cf"
    ).split())


def digest_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def checked_text(value):
    value = clean(value)
    if reserved_markers(value) or RESERVED.search(value) or "\ufffd" in value:
        raise ValueError("Reserved marker, holdout identifier or invalid Unicode")
    return value


def eligible_aya(user, answer, language):
    """Heuristic eligibility, not semantic/factual/safety certification."""
    try:
        u, a = checked_text(user), checked_text(answer)
    except (ValueError, TypeError):
        return False
    # Do not extract contact details or suspicious request examples from a
    # third-party corpus; deliberately crafted safety examples are separate.
    if not 8 <= len(u) <= 400 or not 8 <= len(a) <= 600:
        return False
    if (RISK.search(u+" "+a) or CONTACT.search(u+" "+a) or EMOJI.search(a)
            or suspicious_request(u+" "+a) or canonical(u) == canonical(a)):
        return False
    pattern = SCRIPTS.get(language, r"[A-Za-z]")
    return bool(re.search(pattern, u) and re.search(pattern, a))


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def existing_evaluation_prompts(root=ROOT):
    """Collect known earlier benchmark prompts from versioned data/reports."""
    def visit(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in {"user", "prompt", "task"} and isinstance(value, str):
                    yield canonical(value)
                elif key == "content" and obj.get("role") == "user" and isinstance(value, str):
                    yield canonical(value)
                else:
                    yield from visit(value)
        elif isinstance(obj, list):
            for item in obj:
                yield from visit(item)
    paths = [root / "data/test.jsonl", root / "data/golden.jsonl",
             root / "data/coding/test.jsonl", root / "data/quality-v2/injection-holdout.jsonl",
             root / "data/multilingual/live-chat-regression.json"]
    paths += sorted((root / "data").glob("**/*holdout.json*"))
    paths += sorted((root / "data").glob("**/validation.jsonl"))
    for name in ("evaluation", "golden-evaluation", "multilingual-evaluation",
                 "multilingual-chat-regression", "multilingual-dpo-dialogues",
                 "multilingual-dpo-v2-dialogues", "multilingual-root-cause",
                 "multilingual-generation-sweep", "qwen3-capacity", "qwen3-concise",
                 "quality-v2-evaluation", "adaptive-injection-model-evaluation"):
        paths.append(root / f"reports/{name}.json")
    result = set()
    for path in sorted(set(paths)):
        if path.is_file():
            obj = list(load_jsonl(path)) if path.suffix == ".jsonl" else json.loads(path.read_text(encoding="utf-8"))
            result.update(visit(obj))
    # Coding scenarios contain mixed splits: only reserve nontraining tasks.
    path = root / "data/coding/scenarios.jsonl"
    if path.is_file():
        result.update(visit([r for r in load_jsonl(path) if r["split"] != "train"]))
    # New confirmatory cases live in a Python literal; parse without import
    # or model/network side effects. Handle dict/list/tuple case definitions.
    path = root / "src/production_dialogue_eval.py"
    if path.is_file():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for statement in tree.body:
            if isinstance(statement, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "CASES" for target in statement.targets):
                literals = ast.literal_eval(statement.value)
                for language, category, turns in literals:
                    for question, guidance in turns:
                        result.add(canonical(question))
    return result - {""}


def dialogue_turns(messages):
    if not isinstance(messages, list) or not messages:
        raise ValueError("Messages must be complete user/assistant pairs")
    if isinstance(messages[0], dict) and messages[0].get("role") == "system":
        if messages[0] != {"role": "system", "content": SYSTEM_PROMPT}:
            raise ValueError("Noncanonical system role")
        messages = messages[1:]
    if not 2 <= len(messages) <= 16 or len(messages) % 2:
        raise ValueError("Messages must be complete user/assistant pairs")
    return messages


def normalized_row(row):
    required = {"group_id", "language", "category", "source", "messages"}
    if not required <= row.keys() or row["language"] not in LANGUAGES:
        raise ValueError("Missing fields or unsupported language")
    turns = dialogue_turns(row["messages"])
    for field in ("group_id", "category", "language", "source"):
        checked_text(row[field])
    if row["source"] == AYA_SOURCE:
        if set(row) != required | {"source_license","source_revision","source_language_code","source_record_sha256"}:
            raise ValueError("Unexpected Aya metadata")
        if (row.get("source_revision") != AYA_REVISION or row.get("source_license") != "Apache-2.0"
                or row.get("source_language_code") not in CODES
                or CODES[row["source_language_code"]] != row["language"]
                or not re.fullmatch(r"[0-9a-f]{64}", row.get("source_record_sha256", ""))):
            raise ValueError("Missing or invalid Aya provenance")
    elif row["source"] == OASST_SOURCE:
        ids = row.get("source_message_ids")
        if set(row) != required | {"source_license", "source_revision", "source_message_ids"}:
            raise ValueError("Unexpected OpenAssistant metadata")
        if (row.get("source_license") != "Apache-2.0" or row.get("source_revision") != OASST_REVISION
            or row["language"] != "en" or not isinstance(ids, list)
            or len(ids) != len(turns)
            or not all(isinstance(i, str) and re.fullmatch(r"[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}", i) for i in ids)
            or len(set(ids)) != len(ids)):
            raise ValueError("Invalid OpenAssistant provenance")
    elif row["source"] != ORIGINAL_SOURCE or set(row) != required:
        raise ValueError("Unknown source or unexpected curated metadata")
    messages = []
    for i, message in enumerate(turns):
        role = "assistant" if i % 2 else "user"
        if set(message) != {"role", "content"} or message["role"] != role:
            raise ValueError("Unexpected conversation role or shape")
        value = checked_text(message["content"])
        if role == "assistant" and EMOJI.search(value):
            raise ValueError("Emoji in assistant response")
        messages.append({"role":role, "content":value})
    if row["source"] == AYA_SOURCE:
        if len(messages) != 2 or not eligible_aya(messages[0]["content"], messages[1]["content"], row["language"]):
            raise ValueError("Ineligible Aya record")
    return {**row, "messages": with_system_messages(messages, snapshot=True)}


def user_keys(row):
    return {canonical(x["content"]) for x in row["messages"] if x["role"] == "user"}


def conversation_key(row):
    return digest_text(json.dumps([canonical(m["content"]) for m in row["messages"]],
                                 ensure_ascii=False, separators=(",", ":")))


def validate_splits(splits, reserved):
    """Reject exact dialogue, group, prompt and reserved eval leakage."""
    seen_dialogues, seen_groups, prompts_by_split = set(), {}, {}
    for split in SPLITS:
        prompts = set()
        for row in splits[split]:
            row = normalized_row(row)
            key = conversation_key(row)
            if key in seen_dialogues:
                raise ValueError("Duplicate normalized conversation")
            seen_dialogues.add(key)
            previous = seen_groups.setdefault(row["group_id"], split)
            if previous != split:
                raise ValueError("Group leaked across splits")
            keys = user_keys(row)
            if not all(keys) or keys & reserved:
                raise ValueError("Empty or previously held-out evaluation prompt")
            prompts.update(keys)
        prompts_by_split[split] = prompts
    for index, split in enumerate(SPLITS):
        for other in SPLITS[index+1:]:
            if prompts_by_split[split] & prompts_by_split[other]:
                raise ValueError("User prompt leaked across splits")


def curated_splits(path=CURATED):
    splits = {split: [] for split in SPLITS}
    for record in load_jsonl(path):
        row = dict(record)
        split = row.pop("split")
        if split not in splits or row.get("source") not in {ORIGINAL_SOURCE, OASST_SOURCE} or (row.get("source") == OASST_SOURCE and split != "train"):
            raise ValueError("Invalid curated split or source")
        row = normalized_row(row)
        if sum(1 for message in row["messages"] if message["role"] == "user") < 2:
            raise ValueError("Curated dialogues must contain at least two turns")
        splits[split].append(row)
    return splits


def sample_aya(path, blocked, cap=CAP):
    """Use only original-annotation rows in verified train parquet."""
    if hashfile(path, "sha256") != AYA_SHA:
        raise ValueError("Aya training file digest mismatch")
    import duckdb
    conn = duckdb.connect(":memory:", config={"autoinstall_known_extensions":"false", "autoload_known_extensions":"false"})
    selected, seen = [], set(blocked)
    try:
        rows = conn.execute("""SELECT inputs, targets, language_code FROM read_parquet(?)
              WHERE annotation_type='original-annotations'
              AND length(inputs) BETWEEN 8 AND 400 AND length(targets) BETWEEN 8 AND 600
              ORDER BY language_code, sha256(inputs || chr(0) || targets), inputs, targets""",
              [str(path)]).fetchall()
        counts = Counter()
        encountered = {code for _, _, code in rows}
        if not encountered <= CODES.keys():
            raise ValueError("Unexpected original-annotation language code")
        for u, a, code in rows:
            lang = CODES[code]
            if counts[lang] >= cap or not eligible_aya(u, a, lang) or canonical(u) in seen:
                continue
            seen.add(canonical(u))
            sha = digest_text(u+"\0"+a)
            selected.append({"group_id":"aya-"+digest_text(canonical(u)),
                "language":lang, "category":"aya_instruction", "source":AYA_SOURCE,
                "source_license":"Apache-2.0", "source_revision":AYA_REVISION,
                "source_language_code":code, "source_record_sha256":sha,
                "messages":with_system_messages([{"role":"user","content":clean(u)}, {"role":"assistant","content":clean(a)}], snapshot=True)})
            counts[lang] += 1
    finally:
        conn.close()
    return selected


def partition_aya(rows):
    """Reserve up to 10 validation and 10 holdout items per language."""
    by_language = {}
    for row in rows:
        by_language.setdefault(row["language"], []).append(row)
    splits = {split:[] for split in SPLITS}
    for lang, items in sorted(by_language.items()):
        # Hash order is independent of text and source row ordering.
        items.sort(key=lambda row: digest_text(row["source_record_sha256"]+"production-split-v1"))
        count = len(items)
        # With scarce rows, prioritize at least one train and one holdout.
        held = min(10,max(1,count//5)) if count >= 2 else 0
        val = min(10,max(1,count//5)) if count-held >= 2 else 0
        splits["holdout"].extend(items[:held])
        splits["validation"].extend(items[held:held+val])
        splits["train"].extend(items[held+val:])
    return splits


def write_dataset(splits, output, reserved):
    validate_splits(splits, reserved)
    output = Path(output)
    if output.exists():
        raise ValueError("Output already exists; select a new empty path")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version":1, "source":{"dataset":AYA_SOURCE, "revision":AYA_REVISION,
        "training_file_sha256":AYA_SHA, "license":"Apache-2.0", "per_language_cap":CAP, "source_train_partition":"up to 10 validation and 10 holdout per language; scarce groups retain >=1 train",
        "curated_sha256":hashfile(CURATED,"sha256"), "eligible_language_codes":CODES},
        "previous_evaluation_prompt_count":len(reserved),
        "limitations":["Heuristic filters only; source responses are not semantically verified.",
                       "Aya records are single-turn only; curated conversations include synthetic data and one manually reviewed OASST1 dialogue.",
                       "Aya validation and holdout are disjoint subsets of the official train file; no official test data was accessed.",
                       "Exact normalized leakage checks cannot exclude every paraphrase or latent overlap."]}
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "dataset"
        stage.mkdir()
        for split, rows in splits.items():
            target = stage / f"{split}.jsonl"
            target.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True)+"\n" for r in rows), encoding="utf-8")
            manifest[split] = {"records":len(rows), "sha256":hashfile(target,"sha256"),
                "languages":dict(Counter(r["language"] for r in rows)),
                "categories":dict(Counter(r["category"] for r in rows)),
                "groups":len({r["group_id"] for r in rows}),
                "groups_by_language":{lang:len({r["group_id"] for r in rows if r["language"]==lang})
                    for lang in sorted({r["language"] for r in rows})},
                "multi_turn":sum(sum(1 for m in r["messages"] if m["role"]=="user")>1 for r in rows),
                "multi_turn_by_language":dict(Counter(r["language"] for r in rows if sum(1 for m in r["messages"] if m["role"]=="user")>1)),
                "source_language_codes":dict(Counter(r["source_language_code"] for r in rows if r["source"]==AYA_SOURCE)),
                "assistant_turns":sum(sum(1 for m in r["messages"] if m["role"]=="assistant") for r in rows)}
        (stage / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+"\n", encoding="utf-8")
        stage.rename(output)
    return manifest


def build(aya_path, output):
    splits = curated_splits()
    reserved = existing_evaluation_prompts()
    validate_splits(splits, reserved)
    blocked = reserved.union(*(user_keys(row) for rows in splits.values() for row in rows))
    # Deterministic source-train partition; never use the official Aya test split.
    # All selection is done before partitioning and all prompt keys are unique.
    # Source-language caps are maximums for the training subset.
    partitions = partition_aya(sample_aya(aya_path, blocked, cap=CAP+20))
    for split in SPLITS:
        splits[split].extend(partitions[split])
    return write_dataset(splits, output, reserved)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aya-file", type=Path, default=AYA_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.aya_file,args.output_dir), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
