from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
try:
    from . import gemma4_candidate as candidate
except ImportError:
    import gemma4_candidate as candidate


def audit(processor, rows, system, limit):
    lengths=[]
    rejected=0
    for row in rows:
        try:
            ids,_=candidate.encode(processor,row,system,limit)
        except ValueError:
            rejected+=1
        else:
            lengths.append(len(ids))
    lengths.sort()
    return {"records":len(rows),"encoded":len(lengths),"rejected":rejected,"max_tokens":max(lengths,default=0),"p95_tokens":lengths[math.ceil(len(lengths)*.95)-1] if lengths else 0}


def main():
    parser=argparse.ArgumentParser(description="Offline native Gemma text tokenizer audit, no model weights")
    parser.add_argument("--dataset",type=Path,required=True)
    parser.add_argument("--snapshot",type=Path,required=True)
    parser.add_argument("--system",type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(candidate.CONFIG.read_text())
    if candidate.sha256_file(args.system)!="623a59cf887e6e8f8a3b71f58f2ab3034e75c27412cdac4bdad2beda0db4a51d":
        raise ValueError("pinned system prompt mismatch")
    subset={**config,"files":{k:v for k,v in config["files"].items() if k!="model.safetensors"}}
    candidate.verify_snapshot(args.snapshot,subset)
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(args.snapshot,local_files_only=True,trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ValueError("fast tokenizer required")
    processor=SimpleNamespace(tokenizer=tokenizer,apply_chat_template=tokenizer.apply_chat_template)
    train,holdout,_=candidate.validate_data(args.dataset,config)
    candidates,format_holdout,_=candidate.validate_formats(train,holdout)
    system=args.system.read_text(encoding="utf-8")
    report={"revision":candidate.PIN,"tokenizer":type(tokenizer).__name__,"turn_close_id":tokenizer.convert_tokens_to_ids(candidate.END),"limit":config["max_length"],"model_weights_loaded":False,"multimodal_processor_verified":False,"splits":{}}
    for name,rows in [("train",train),("holdout",holdout),("format_quarantine",candidates),("format_holdout",format_holdout)]:
        report["splits"][name]=audit(processor,rows,system,config["max_length"])
    print(json.dumps(report,indent=2))
    return int(any(row["rejected"] for row in report["splits"].values()))


if __name__=="__main__":
    raise SystemExit(main())
