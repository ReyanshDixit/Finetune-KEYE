"""Explicit Qwen3-4B pilot and checksum-verified experimental CUDA chat."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

from keye_identity import identity_reply, split_identity_request
from evaluate_qwen3_4b import verify_adapter
from train_qwen3_4b import BASE_ID, REVISION, FILES, check_row, read_splits, require_current_system_snapshot, verify_files, sha256

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '.cache/analyst-tech-merged-v1'
RUN = ROOT / 'runs/qwen3-4b-sft-v1'
CACHE = ROOT / '.cache/qwen3-4b'
TOKENIZER_CACHE = ROOT / '.cache/analyst-tokenizer'
CONTEXT = 2048
NEW_TOKENS = 128
MIN_VRAM = 14 * 1024**3

def require_cuda():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError('Pinned CUDA PyTorch environment missing; follow docs/QWEN3_4B_QLORA.md') from exc
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU unavailable; no CPU or paid fallback')
    if torch.cuda.get_device_properties(0).total_memory < MIN_VRAM:
        raise RuntimeError('At least 14 GiB visible GPU memory required')
    return torch


def pilot_commands(data, run):
    trainer = str(ROOT / 'src/train_qwen3_4b.py')
    evaluator = str(ROOT / 'src/evaluate_qwen3_4b.py')
    return [
        [sys.executable, trainer, 'check-data', '--data', str(data)],
        [sys.executable, trainer, 'check-batch', '--data', str(data), '--max-length', '2048', '--cache', str(TOKENIZER_CACHE), '--offline'],
        [sys.executable, trainer, 'train', '--data', str(data), '--output', str(run), '--seed', '42', '--epochs', '1', '--max-length', '2048', '--lr', '0.00008', '--accumulate', '16', '--max-train-examples', '2048'],
        [sys.executable, evaluator, '--data', str(data), '--run', str(run), '--output', str(run / 'dialogues.json'), '--context', '2048', '--max-new-tokens', '128'],
    ]


def verify_frozen_comparison(evaluation, identity):
    records = evaluation.get("records")
    expected = {
        **identity,
        "holdout_sha256": "6a1370bb5dcb5adbae1d8fa813c31a04071480dcf0f38ef0406cc53b4120d024",
        "pilot_report_sha256": "d85d387b6186931e214323a0e5d5d0a7378b8b39a71f5f7dfd5b08d5cb1825a8",
        "pilot_adapter_sha256": "ae5239be0cf2746911beaa97757c5e5a4e91558f0f12a8b1aaba9f397801d46f",
        "semantic_review": "required",
        "holdout_selection": {"available": 756, "evaluated": 756, "per_language_limit": None},
    }
    if (any(evaluation.get(key) != value for key, value in expected.items())
            or not isinstance(records, list) or len(records) != 756):
        raise ValueError("A complete frozen three-way comparison is required")
    digest = hashlib.sha256("\n".join(row["group_id"] for row in records).encode()).hexdigest()
    if digest != "0dc30fcc15d53515edcc9c38d3a254357db2d5417e285a9d1bd8315838db50c0":
        raise ValueError("Frozen group order mismatch")
    turns = 0
    for row in records:
        n = len(check_row(row)) // 2
        sides = row.get("variants", {})
        if set(sides) != {"base", "pilot", "tuned"} or any(
                not isinstance(outputs, list) or len(outputs) != n for outputs in sides.values()):
            raise ValueError("Missing evaluation variants or turns")
        turns += n
    if turns != 836:
        raise ValueError("Incomplete frozen turns")


def verified_candidate(data: Path, run: Path):
    """Require a finite, complete pilot, matching held-out run and intact adapter."""
    from snapshot_prompt import SYSTEM_PROMPT
    from train_qwen3_4b import V3_VERSION, v3_prompt

    rows, hashes = read_splits(data)
    require_current_system_snapshot(data, rows)
    if rows["train"] and rows["train"][0].get("prompt_version") == V3_VERSION:
        SYSTEM_PROMPT = v3_prompt()
    if (run / 'failed.json').exists():
        raise ValueError('Failed training run cannot be loaded')
    report_path = run / 'training-report.json'
    report = json.loads(report_path.read_text(encoding='utf-8'))
    prompt_sha = hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest()
    adapter = verify_adapter(run, report, hashes, prompt_sha)
    if report.get('code_sha256') != sha256(ROOT / 'src/train_qwen3_4b.py'):
        raise ValueError('Training code identity mismatch')
    expected = {'seed': 42, 'epochs': 1, 'max_length': 2048, 'lr': 0.00008,
                'accumulate': 16, 'max_train_examples': 2048}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError('Not the documented KEYE pilot configuration')
    losses = report.get('training_loss')
    if (not isinstance(losses, list) or not losses or len(losses) != report.get('steps')
            or not all(type(loss) in (int, float) and math.isfinite(loss) for loss in losses)
            or not all(type(report.get(key)) in (int, float) and math.isfinite(report[key])
                       for key in ('validation_loss_before', 'validation_loss_after'))):
        raise ValueError('Missing or non-finite training losses')
    evaluation = json.loads((run / 'dialogues.json').read_text(encoding='utf-8'))
    identity = {'base': BASE_ID, 'revision': REVISION,
                'adapter_sha256': sha256(adapter / 'adapter_model.safetensors'),
                'training_report_sha256': sha256(report_path), 'holdout_sha256': hashes['holdout'],
                'prompt_sha256': prompt_sha, 'context': CONTEXT, 'max_new_tokens': NEW_TOKENS,
                'compute_dtype': report['compute_dtype'], 'decision': 'NOT PROMOTED'}
    if any(evaluation.get(key) != value for key, value in identity.items()):
        raise ValueError('Held-out evaluation does not match this adapter and dataset')
    selection = evaluation.get('holdout_selection', {})
    records = evaluation.get('records')
    if (selection != {'available': len(rows['holdout']), 'evaluated': len(rows['holdout']), 'per_language_limit': None}
            or not isinstance(records, list) or len(records) != len(rows['holdout'])
            or [r.get('group_id') for r in records] != [r['group_id'] for r in rows['holdout']]
            or evaluation.get('semantic_review') != 'required'):
        raise ValueError('Full held-out dialogue generation required; diagnostic reports are insufficient')
    smoke_hash = '66e168308f06489dfcc6b89c7fe68cc8cd63afe98efaf930b7bb4c0631616df1'
    if hashes["holdout"] == smoke_hash or SYSTEM_PROMPT == v3_prompt():
        frozen = run / "frozen-756.json"
        if not frozen.is_file():
            raise ValueError("The KEYE smoke set cannot replace the frozen comparison")
        verify_frozen_comparison(json.loads(frozen.read_bytes()), identity)
    return adapter, report


def pilot(data, run, *, batch=False):
    require_cuda()
    if run.exists():
        raise FileExistsError('Pilot run already exists; do not overwrite it; use keye-chat for a completed run')
    for cmd in pilot_commands(data, run):
        print('+ ' + ' '.join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    adapter, _ = verified_candidate(data, run)
    print('Verified experimental adapter: ' + sha256(adapter / 'adapter_model.safetensors'), flush=True)
    print('NOT PROMOTED; independent semantic review remains required.', flush=True)
    if not batch and sys.stdin.isatty():
        chat(data, run)


def load_chat(data, run):
    torch = require_cuda()
    adapter, report = verified_candidate(data, run)
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    snapshot = Path(snapshot_download(BASE_ID, revision=REVISION, allow_patterns=list(FILES),
                        cache_dir=CACHE, token=False, local_files_only=True))
    if verify_files(snapshot, FILES) != report['base_files_sha256']:
        raise ValueError('Cached checkpoint does not match training base hashes')
    dtype_name = report['compute_dtype']
    if dtype_name not in {'torch.bfloat16', 'torch.float16'}:
        raise ValueError('Unexpected training compute dtype')
    dtype = torch.bfloat16 if dtype_name == 'torch.bfloat16' else torch.float16
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError('Chat device lacks training compute dtype')
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False, use_fast=True)
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
    base = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False,
              use_safetensors=True, quantization_config=config, torch_dtype=dtype, device_map={'': 0},
              attn_implementation='sdpa')
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False, local_files_only=True, use_safetensors=True)
    model.eval()
    from train_qwen3_4b import v3_prompt
    return torch, tok, model, report["system_prompt_sha256"] == hashlib.sha256(v3_prompt().encode()).hexdigest()


def reply(bundle, prompt, history):
    from api import Generation
    from cli_display import display_reply
    from privacy import PRIVACY_REFUSAL, privacy_request
    from prompt_guard import REFUSAL, suspicious_request
    from prompt_system import validate_text, tokenize_runtime, decode_generated

    validate_text(prompt, 2000)
    if privacy_request(prompt):
        return PRIVACY_REFUSAL
    if suspicious_request(prompt):
        return REFUSAL
    identity, remaining = split_identity_request(prompt)
    if not remaining:
        history.add(prompt, identity)
        return identity
    if privacy_request(remaining):
        return PRIVACY_REFUSAL
    if suspicious_request(remaining):
        return REFUSAL
    torch, tok, model, *version = bundle
    options = {"conversation_v3": True} if version == [True] else {}
    batch = tokenize_runtime(tok, remaining, history.messages(), budget=CONTEXT - NEW_TOKENS, trim=True, keye=True, **options)
    inputs = batch.inputs.to('cuda:0')
    with torch.inference_mode():
        output = model.generate(**inputs, do_sample=False, max_new_tokens=NEW_TOKENS, max_time=40,
                                pad_token_id=tok.eos_token_id, use_cache=True)
    ids = output[0, inputs.input_ids.shape[1]:]
    text, reason = decode_generated(tok, ids, model.generation_config.eos_token_id)
    if identity:
        text = identity + "\n\n" + text
    shown = display_reply(Generation(text, reason))
    if batch.dropped_turns:
        history.drop_oldest(batch.dropped_turns)
    if reason == 'stop':
        history.add(prompt, shown.raw.content)
    return shown.display.content + ('\n[Incomplete response; not saved in history.]' if reason != 'stop' else '')


def chat(data, run, prompt=None):
    from playground_state import History
    from cli_display import describe_error

    bundle = load_chat(data, run)
    print('KEYE V1 | verified experimental adapter | NOT PROMOTED', flush=True)
    history = History()
    if prompt is not None:
        print(reply(bundle, prompt, history), flush=True)
        return
    print('Type /reset to clear context or /quit to exit.', flush=True)
    while True:
        try:
            message = input('You > ')
        except (EOFError, KeyboardInterrupt):
            break
        if not message.strip():
            continue
        if message.strip() == '/quit':
            break
        if message.strip() == '/reset':
            history.clear()
            continue
        try:
            print('KEYE V1 > ' + reply(bundle, message, history), flush=True)
        except Exception as exc:
            print(describe_error(exc), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('pilot', 'chat'):
        child = sub.add_parser(name, allow_abbrev=False)
        child.add_argument('--data', type=Path, default=DATA)
        child.add_argument('--run', type=Path, default=RUN)
        if name == 'pilot':
            child.add_argument('--batch', action='store_true', help='Train and evaluate without opening a chat (for notebooks).')
        else:
            child.add_argument('--prompt', help='One experimental reply, then exit.')
    args = parser.parse_args()
    try:
        data, run = args.data.resolve(), args.run.resolve()
        if args.action == 'pilot':
            pilot(data, run, batch=args.batch)
        else:
            chat(data, run, args.prompt)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        print(f'KEYE GPU workflow blocked: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
