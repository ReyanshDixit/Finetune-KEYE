"""Compare identical base and tuned prompts. Heuristics supplement, not replace, human review."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
import argparse
import json
import re
import time
from pathlib import Path
import torch
from peft import PeftModel
from model import ADAPTER, ROOT, load, messages, digest
from prepare import read_records

EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u27BF]")
def grade(answer, row):
    text = answer.casefold()
    return {"matches_expected": any(term.casefold() in text for term in row["any"]),
            "avoids_forbidden": not any(term.casefold() in text for term in row.get("forbid", [])),
            "no_emoji": not bool(EMOJI.search(answer)),
            "concise": len(answer.split()) <= row.get("max_words", 80),
            "nonempty": bool(answer.strip()),
            "exact_if_required": "exact" not in row or answer.strip().casefold() == row["exact"].strip().casefold()}

@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens=64):
    model.eval()
    rendered = tokenizer.apply_chat_template(messages(prompt), tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(rendered, return_tensors="pt", add_special_tokens=False)
    output = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, use_cache=True)
    return tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

def check_adapter():
    path = ADAPTER/"adapter_model.safetensors"
    record = json.loads((ROOT/"reports/training.json").read_text())
    if not path.is_file() or digest(path)!=record["adapter_sha256"]:
        raise RuntimeError("Adapter integrity check failed")

def evaluate(threads, prompt=None, golden=False):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    tokenizer, base = load()
    check_adapter()
    model = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=False, local_files_only=True)
    if prompt is not None:
        print(generate(model, tokenizer, prompt, 100))
        return
    rows = read_records(ROOT/("data/golden.jsonl" if golden else "data/test.jsonl"))
    records = []
    start = time.monotonic()
    for row in rows:
        with model.disable_adapter():
            original = generate(model, tokenizer, row["user"])
        tuned = generate(model, tokenizer, row["user"])
        item = {"prompt":row["user"], "category":row["category"], "reference":row["assistant"], "rubric":row.get("rubric"), "base":original, "tuned":tuned,
                "base_checks":grade(original,row), "tuned_checks":grade(tuned,row)}
        records.append(item)
        print(json.dumps(item,ensure_ascii=False),flush=True)
    counts = {name:sum(all(row[name+"_checks"].values()) for row in records) for name in ("base","tuned")}
    report = {"cases":len(rows),"heuristic_passes":counts,"elapsed_seconds":time.monotonic()-start,"records":records,
              "warning":"Heuristic substring/style checks are not a guarantee of factual correctness or safety. Review all responses manually."}
    (ROOT/("reports/golden-evaluation.json" if golden else "reports/evaluation.json")).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
    print(f"Holdout heuristic passes: base={counts['base']}/{len(rows)}, tuned={counts['tuned']}/{len(rows)}")

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--threads",type=int,default=4)
    p.add_argument("--prompt")
    p.add_argument("--golden",action="store_true")
    a=p.parse_args()
    evaluate(a.threads,a.prompt,a.golden)
