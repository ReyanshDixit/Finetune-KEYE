"""Exploratory prompt-only comparison on earlier wrong-language dialogues."""
import json
import time
from pathlib import Path
from production_dialogue_eval import CASES, SYSTEM, SETTINGS, MODEL, api, checks, digest
from prompt_system import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT/"reports/production-dialogue-baseline.json"
OUTPUT = ROOT/"reports/production-prompt-ablation.json"
SELECTED = (6, 9)  # Spanish and Chinese failures; not a fresh confirmatory suite.

def main():
    prior = json.loads(BASELINE.read_text())
    identity = prior["identity"]
    available = {m["name"]: m["digest"] for m in api("/api/tags")["models"]}
    if (identity["digest"] != available[MODEL] or identity["settings"] != SETTINGS
            or identity["system_sha256"] != digest(SYSTEM)
            or identity["dataset_sha256"] != digest(CASES) or identity["runtime"] != api("/api/version")):
        raise RuntimeError("Prior baseline identity or settings mismatch")
    if OUTPUT.exists():
        raise FileExistsError("Preserve earlier evidence")
    old = {r["id"]:r for r in prior["records"]}
    records = []
    for i in SELECTED:
        lang, category, turns = CASES[i]
        history = [{"role":"system","content":SYSTEM_PROMPT}]
        for j, (q, guidance) in enumerate(turns, 1):
            history.append({"role":"user","content":q})
            start = time.perf_counter()
            result = api("/api/chat", {"model":MODEL,"messages":history,"stream":False,"think":False,
                                            "keep_alive":"3m","options":SETTINGS})
            elapsed = time.perf_counter()-start
            if result.get("done") is not True:
                raise RuntimeError("Incomplete generation")
            answer = result["message"]["content"]
            key = f"{i:02d}-{j}"
            if old[key]["question"] != q:
                raise RuntimeError("Different prompt")
            record = {"id":key,"language":lang,"question":q,"review_guidance":guidance,
                      "baseline":old[key],
                      "runtime_prompt":{"answer":answer,"finish_reason":result.get("done_reason"),"seconds":elapsed,
                                        "new_tokens":result.get("eval_count"),
                                        "checks":checks(q,answer,result.get("done_reason"))}}
            print(json.dumps(record,ensure_ascii=False),flush=True)
            records.append(record)
            history.append({"role":"assistant","content":answer})
    if {m["name"]:m["digest"] for m in api("/api/tags")["models"]}.get(MODEL) != identity["digest"]:
        raise RuntimeError("Model digest changed")
    OUTPUT.write_text(json.dumps({"identity":identity,"runtime_prompt_sha256":digest(SYSTEM_PROMPT),
        "records":records,"note":"Exploratory selected known failures; same decoding, different system prompt. No semantic or latency causation claimed."},ensure_ascii=False,indent=2)+"\n")
if __name__ == "__main__":
    main()
