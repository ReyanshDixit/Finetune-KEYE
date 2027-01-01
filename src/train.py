"""CPU LoRA supervised fine-tuning with assistant-only labels and held-out loss."""

if __name__ == "__main__":
    raise SystemExit('Historical non-Gemma model command is retired. Use ./run.sh start for managed Gemma or ./run.sh candidate-train for the audited candidate trainer.')
import argparse
import json
import math
import random
import time
from pathlib import Path
import torch
from peft import LoraConfig, get_peft_model
from model import ADAPTER, BASE_ID, REVISION, ROOT, load, messages, digest
from prepare import read_records

SEED = 42
MAX_TOKENS = 1024

def encode(tokenizer, row):
    # Mask the prompt so the loss trains only on assistant tokens.
    prefix = tokenizer.apply_chat_template(messages(row["user"]), tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(messages(row["user"], row["assistant"]), tokenize=False, add_generation_prompt=False)
    prompt = tokenizer(prefix, add_special_tokens=False).input_ids
    ids = tokenizer(full, add_special_tokens=False).input_ids
    if ids[:len(prompt)] != prompt or len(ids) <= len(prompt):
        raise ValueError("Chat template does not provide a clean assistant boundary")
    if len(ids) > MAX_TOKENS:
        raise ValueError("Record exceeds sequence budget; refusing to silently truncate")
    return ids, [-100] * len(prompt) + ids[len(prompt):]

def batchify(tokenizer, rows):
    size = max(len(ids) for ids, _ in rows)
    inputs, masks, labels = [], [], []
    for ids, lab in rows:
        n = size - len(ids)
        inputs.append(ids + [tokenizer.pad_token_id] * n)
        masks.append([1] * len(ids) + [0] * n)
        labels.append(lab + [-100] * n)
    return {"input_ids": torch.tensor(inputs), "attention_mask": torch.tensor(masks), "labels": torch.tensor(labels)}

@torch.inference_mode()
def loss_on(model, tokenizer, samples):
    # Weight each example's loss by its supervised token count.
    model.eval()
    weighted = tokens = 0
    for sample in samples:
        batch = batchify(tokenizer, [sample])
        count = int((batch["labels"] != -100).sum())
        weighted += model(**batch, use_cache=False).loss.item() * count
        tokens += count
    return weighted / tokens

def train(epochs, threads, variant="v1"):
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    tok, base = load()
    model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"], bias="none"))
    model.config.use_cache = False
    params = [p for p in model.parameters() if p.requires_grad]
    if not params or sum(p.numel() for p in params) >= sum(p.numel() for p in model.parameters()):
        raise RuntimeError("Expected some, but not all, model parameters to be trainable")
    optimizer = torch.optim.AdamW(params, lr=3e-4, weight_decay=0.01)
    dataset = ROOT/"data" if variant=="v1" else ROOT/"data/quality-v2"
    adapter = ADAPTER if variant=="v1" else ROOT/"artifacts/quality-v2-adapter"
    report_path = ROOT/"reports/training.json" if variant=="v1" else ROOT/"reports/quality-v2-training.json"
    train_rows = [encode(tok, row) for row in read_records(dataset/"train.jsonl")]
    val = [encode(tok, row) for row in read_records(dataset/"validation.jsonl")]
    token_stats = {name:{"examples":len(rows),"max_sequence_tokens":max(len(ids) for ids,_ in rows),
                        "prompt_tokens":sum(sum(v==-100 for v in labels) for _,labels in rows),
                        "supervised_tokens":sum(sum(v!=-100 for v in labels) for _,labels in rows)}
                   for name,rows in (("train",train_rows),("validation",val))}
    print(json.dumps({"variant":variant,"tokenization":token_stats}),flush=True)
    before = loss_on(model, tok, val)
    started = time.monotonic()
    print(f"base validation loss={before:.4f}; training examples={len(train_rows)}", flush=True)
    step = 0
    history = []
    for epoch in range(epochs):
        random.shuffle(train_rows)
        model.train()
        for idx in range(0, len(train_rows), 2):
            batch = batchify(tok, train_rows[idx:idx+2])
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch, use_cache=False).loss
            if not math.isfinite(loss.item()):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            step += 1
            history.append(loss.item())
            if step == 1 or step % 10 == 0:
                print(f"epoch={epoch+1} step={step} loss={loss.item():.4f}", flush=True)
    after = loss_on(model, tok, val)
    adapter.mkdir(parents=True, exist_ok=True)
    model.peft_config["default"].base_model_name_or_path = BASE_ID
    model.peft_config["default"].revision = REVISION
    model.save_pretrained(str(adapter), safe_serialization=True)
    weights = adapter / "adapter_model.safetensors"
    if not weights.is_file():
        raise RuntimeError("No safetensors adapter produced")
    report = {"base": BASE_ID, "revision": REVISION, "trainable_parameters": sum(p.numel() for p in params), "steps": step, "epochs": epochs, "seed": SEED, "samples": len(train_rows), "validation_samples": len(val), "validation_loss_before": before, "validation_loss_after": after, "training_loss": history, "elapsed_seconds": time.monotonic()-started, "adapter_sha256": digest(weights), "adapter_bytes": weights.stat().st_size}
    report.update({"variant":variant,"tokenization":token_stats,"train_sha256":digest(dataset/"train.jsonl"),"validation_sha256":digest(dataset/"validation.jsonl")})
    report_path.write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k != "training_loss"}, indent=2), flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2, choices=range(1,5))
    parser.add_argument("--threads", type=int, default=4, choices=range(1,7))
    parser.add_argument("--variant",choices=("v1","quality-v2"),default="v1")
    args = parser.parse_args()
    train(args.epochs, args.threads, args.variant)
