"""CPU LoRA DPO pilot against an immutable, checksum-verified SFT reference."""
import argparse
import json
import math
import random
import time
import torch
import torch.nn.functional as F
from peft import PeftModel
from dpo_data import dataset, PREFERENCES
from multilingual import ROOT, BASE_ID, REVISION, ADAPTER, SYSTEM, load_base
from fetch import hashfile

OUTPUT = ROOT / "artifacts/multilingual-dpo-adapter"
REPORT = ROOT / "reports/multilingual-dpo-training.json"
BETA = 0.1
MAX_TOKENS = 1024

def encode(tok, record, side):
    messages = [{"role": "system", "content": SYSTEM}, *record["history"], {"role": "user", "content": record["prompt"]}]
    prefix = tok(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
    answer = tok(record[side], add_special_tokens=False).input_ids
    if not answer or tok.eos_token_id is None or any(t in tok.all_special_ids for t in answer):
        raise ValueError("Invalid completion")
    ids = prefix + answer + [tok.eos_token_id]
    if len(ids) > MAX_TOKENS:
        raise ValueError("DPO sample exceeds token budget")
    return ids, len(prefix)

def log_prob(model, sample):
    ids, prompt_len = sample
    x = torch.tensor([ids])
    logits = model(input_ids=x, use_cache=False).logits[0, prompt_len-1:-1, :]
    targets = x[0, prompt_len:]
    return F.log_softmax(logits.float(), dim=-1).gather(1, targets[:, None]).sum()

def dpo_loss(chosen, rejected, reference_chosen, reference_rejected, beta=BETA):
    return -F.logsigmoid(beta * ((chosen - rejected) - (reference_chosen - reference_rejected)))

def train(epochs, variant):
    output = OUTPUT if variant == 'v1' else ROOT/'artifacts/multilingual-dpo-v2-adapter'
    report_path = REPORT if variant == 'v1' else ROOT/'reports/multilingual-dpo-v2-training.json'
    preference_path = PREFERENCES if variant == 'v1' else ROOT/'data/dpo-v2/preferences.jsonl'
    random.seed(42); torch.manual_seed(42)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    source = json.loads((ROOT / "reports/multilingual-training.json").read_text())
    reference_sha = hashfile(ADAPTER / "adapter_model.safetensors", "sha256")
    if source["revision"] != REVISION or source["adapter_sha256"] != reference_sha:
        raise RuntimeError("SFT checkpoint integrity mismatch")
    tok, base = load_base()
    model = PeftModel.from_pretrained(base, str(ADAPTER), is_trainable=True, local_files_only=True)
    model.config.use_cache = False
    model.eval()  # Disable dropout for deterministic reference and policy scoring.
    records = dataset(variant)
    encoded = [(r, encode(tok, r, "chosen"), encode(tok, r, "rejected")) for r in records]
    references = {}
    with torch.no_grad():
        for r, chosen, rejected in encoded:
            references[r["id"]] = (log_prob(model, chosen).item(), log_prob(model, rejected).item())
    train_rows = [x for x in encoded if x[0]["split"] == "train"]
    validation = [x for x in encoded if x[0]["split"] == "validation"]
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or sum(p.numel() for p in params) >= sum(p.numel() for p in model.parameters()):
        raise RuntimeError("Expected adapter-only optimization")
    opt = torch.optim.AdamW(params, lr=2e-5, weight_decay=0.0)
    start = time.monotonic()
    history = []
    for _ in range(epochs):
        random.shuffle(train_rows)
        for r, chosen, rejected in train_rows:
            rc, rr = references[r["id"]]
            opt.zero_grad(set_to_none=True)
            loss = dpo_loss(log_prob(model, chosen), log_prob(model, rejected), rc, rr)
            if not math.isfinite(loss.item()):
                raise RuntimeError("Non-finite objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            history.append(loss.item())
            print(f"step={len(history)} loss={loss.item():.6f}", flush=True)
    validation_rows = []
    with torch.no_grad():
        for r, chosen, rejected in validation:
            rc, rr = references[r["id"]]
            pc, pr = log_prob(model, chosen).item(), log_prob(model, rejected).item()
            validation_rows.append({"id":r["id"],"reference_margin":rc-rr,"policy_margin":pc-pr,
                                    "relative_margin":(pc-pr)-(rc-rr)})
    if hashfile(ADAPTER / "adapter_model.safetensors", "sha256") != reference_sha:
        raise RuntimeError("Reference changed during training")
    output.mkdir(parents=True, exist_ok=True)
    model.peft_config["default"].base_model_name_or_path = BASE_ID
    model.peft_config["default"].revision = REVISION
    model.save_pretrained(str(output), safe_serialization=True)
    report = {"variant":variant,"base":BASE_ID,"revision":REVISION,"reference_sha256":reference_sha,
              "adapter_sha256":hashfile(output/"adapter_model.safetensors","sha256"),
              "preference_sha256":hashfile(preference_path,"sha256"),"beta":BETA,"steps":len(history),
              "train_pairs":len(train_rows),"validation_pairs":len(validation),"loss":history,
              "validation":validation_rows,"elapsed_seconds":time.monotonic()-start,
              "note":"Preference margins are diagnostic, not conversational or production quality."}
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="loss"}),flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, choices=(1,2), default=1)
    parser.add_argument("--variant",choices=("v1","v2"),default="v1")
    args = parser.parse_args()
    train(args.epochs,args.variant)
