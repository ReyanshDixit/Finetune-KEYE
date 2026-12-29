# Phase 03 — Training configuration and preflight

**Training status: BLOCKED. No optimizer step, new adapter, loss measurement, or promotion.**

I used the existing config-driven QLoRA path, `training/train_qwen3_4b_qlora.py`, not a new trainer. I retained the exact existing parent adapter architecture and original training prompt rather than starting with the public base alone. I corrected the prior trainer's flat prompt/answer loader (which would otherwise miss Phase 2's correct_response field), prefix-length masking (which can supervise the wrong boundary), one-example optimizer step, and adapter-only checkpoint loading. The patch is local pending actual GPU verification; original checked-in configs, inference defaults, release/eval thresholds, security logic and promotion evidence remain unchanged.

## Identity and exact configuration

| Setting | Value |
|---|---|
| Baseline commit | ae2c08fbf59772e9e14c21b258c977d97d04f44b |
| Base and pinned revision | Qwen/Qwen3-4B-Instruct-2507 @ cdbee75f17c01a7cc42f958dc650907174af0554 |
| Warm-start adapter | Existing KEYE V1 original LoRA safetensors; SHA-256 ae5239be0cf2746911beaa97757c5e5a4e91558f0f12a8b1aaba9f397801d46f |
| Parent config SHA-256 | 4deee9cbc50b2d83c16bd1cf095e1ae08c549dbe2bd86620ef9a33b5bdcceb24 |
| Original system prompt SHA-256 | d7714b5faca8e2e58a41cfcfb900ad011b8f42e6aca414a4c46f234159c7aca6 |
| Training data | 205 Phase 2 new synthetic candidates only; SHA-256 1a071e82dcb08436f2c20b5da84baac55d19d499c4d458ffa2b159a9df562da5 |
| Eval-prompt hash list SHA-256 | 6d41fe14885f8a75f5540ec34e348457597e09ea351fdfec4933bd0f810cb778 |
| LoRA rank / alpha / dropout | 16 / 32 / 0.05 |
| Target modules | q_proj, k_proj, v_proj, o_proj |
| Learning rate | 0.00008 (8e-5), same as the locally recovered original parent's training report and documented primary CUDA path |
| Microbatch / accumulation | 1 / 16; effective batch 16 except final partial window |
| Epochs / maximum sequence length | 1 / 2048 |
| Quantization / precision | NF4 4-bit, double quantization, BF16; no silent FP16 or CPU fallback |
| Seed | 42; Python, NumPy, Torch and CUDA seeds, deterministic algorithms, deterministic epoch order |
| Minimum visible VRAM | 16 GiB from existing config-driven QLoRA path (the separate primary trainer documents 14 GiB; retain the stricter threshold here) |
| Optimizer | AdamW, weight decay .01, supervised-token-weighted accumulation, finite loss checks, gradient clipping 1.0 |
| Checkpoints | Every 5 optimizer steps and at epoch end; auto-resume from highest complete verified checkpoint in the same run |
| Planned optimizer steps | ceil(205/16) = 13, not executed |
| Promotion | manual only; no change to current model |

The parent config's rank, alpha, dropout, attention targets, base and revision match. The local weight/config bytes match both the export manifest (weights) and original training report (both files). The currently located training-report.json differs in its whole-file hash from the historical export report reference; I do not claim byte-for-byte recovery of that historical report. Its adapter fingerprints and reported training settings match the independently verified parent files. The original system text was recovered from the private training archive, matching the training system digest. No change to either system prompt or runtime persona. Expanding to MLP projection modules would change the parent's adapter architecture; the documented attention-only target set takes precedence over generic defaults. The narrower one-epoch targeted continuation is experimental and could regress unrelated behavior. A held-out paired regression evaluation remains required; no quality improvement is asserted.

## Configuration and implementation verification

- Phase 2 train candidates, original parent weights/config, original system prompt and frozen evaluation hash file are checksum-pinned by a separate refinement config. Original correction pairs are excluded. No held-out validation/evaluation data enters training; eval_dataset_path is empty intentionally, so an in-training evaluation loss curve is not available for this pilot. Phase 4 must evaluate separately.
- Before model loading, inputs are validated: 205 rows, unique normalized prompts/answers, content digests, exact hash separation, source and split labels. The pinned Qwen snapshot's model/tokenizer object checks use the existing `src/train_qwen3_4b.py` verification helper. No network fetch was performed in the blocked preflight.
- The actual encoder uses the full rendered chat, checks the pinned template and aligned token offsets, masks system and user tokens and role headers using -100, supervises assistant content plus its closing EOS, and rejects overlength/incomplete sequences rather than silently truncating.
- Exact position tests use the existing tiny tokenizer fixture for two assistant turns through the trainer's encoder. They prove integration and relative positions for that fixture; actual Qwen tokenizer token positions and model-specific deterministic kernel behavior are unverified until the real GPU preflight.
- Full resume code writes adapter, optimizer state, RNG states, cursor, loss history, input token count and elapsed/peak statistics into an atomic checkpoint directory with SHA-256 file map and pinned identity. It restores optimizer and RNG states and skips completed windows. Incomplete/tampered/foreign checkpoints fail closed. Offline fixtures verify cursor and integrity; actual GPU interruption/resumption is unverified.
- Existing manifest helper hashes the generated adapter files (including adapter_model.safetensors) and records data/config/model/parent hashes, seed, resume and manual promotion. The live training report records measured train-loss curve, optional validation loss, tokens per second (input tokens divided by recorded elapsed time), peak allocated GPU memory and wall time. No synthetic metrics or adapter manifest were emitted for this blocked run.

## Exact commands and results

| Command | Exit | Result |
|---|---:|---|
| python3 -B -m unittest discover -s training -v | 0 | 25 tests passed (5 new refinement tests included) |
| python3 -B -m unittest discover -s tests -p test_train_qwen3_4b.py -v | 0 | 19 existing primary trainer tests passed |
| python3 -B -m unittest discover -s eval -v | 0 | 89 existing evaluation harness tests passed; Phase 4 preparation only |
| python3 -B training/train_qwen3_4b_qlora.py --config reports/refinement/phase-03-training-config.json --validate-only | 1 | RuntimeError: GPU unavailable; refusing to change model, quantization, or precision |
| Python AST parsing of changed code and test | 0 | syntax valid |
| git diff --check | 0 | pass |
| git diff --exit-code HEAD -- protected paths | 0 | no release threshold, prompt guard, runtime config or training default changes |
| git apply --check --reverse reports/refinement/phase-03-trainer.patch | 0 | patch integrity validated against local candidate |

The Intel Mac has no detected NVIDIA device; nvidia-smi is absent and torch, transformers, peft, bitsandbytes are not installed. Input preflight verified 205 rows and exact parent weight hash before the GPU guard. No compatible authorized GPU was verified. I did not provision a paid machine, silently change precision, or download weights.

## Owner command on an authorized CUDA host

Transfer **only** the local `phase-03-training-config.json`, private `phase-03-inputs/` directory (parent files, training-only candidates, hash list, original system prompt) and `phase-03-trainer.patch` to the host. Do not transfer the diagnostic-only correction pairs into any training data directory. Keep these inputs private; do not commit them. On a new checkout at the locked SHA, from repository root in Bash, with REFINEMENT pointing at the transferred folder containing the three items:

```bash
set -euo pipefail
git checkout --detach ae2c08fbf59772e9e14c21b258c977d97d04f44b
git apply --check "$REFINEMENT/phase-03-trainer.patch"
git apply "$REFINEMENT/phase-03-trainer.patch"
mkdir -p reports/refinement
cp "$REFINEMENT/phase-03-training-config.json" reports/refinement/
cp -R "$REFINEMENT/phase-03-inputs" reports/refinement/
python3.11 -m venv .venv-refinement
source .venv-refinement/bin/activate
python -m pip install -r scripts/qwen3-4b-cuda-requirements.txt
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python -m unittest discover -s training -v
python training/train_qwen3_4b_qlora.py --config reports/refinement/phase-03-training-config.json --validate-only
python training/train_qwen3_4b_qlora.py --config reports/refinement/phase-03-training-config.json --output-dir runs/keye-refinement-v1
python -c 'import sys;sys.path.insert(0,"training");import train_qwen3_4b_qlora as t;print(t.verify_adapter_manifest("runs/keye-refinement-v1/adapter/adapter_manifest.json"))'
```

The pinned dependency lock must resolve successfully on that host; if it fails, stop rather than changing versions without review. The existing trainer automatically verifies the pinned model snapshot before load, checks the actual tokenization and uses the verified parent adapter. The identical training command resumes the latest valid checkpoint in the same output directory if interrupted. Do not rerun after a completed adapter is exported; select instead a new run directory for a genuinely new experiment. A corrupt checkpoint must be investigated, not ignored. The command is prepared and verified for argument shape and offline validations, not executed on CUDA.

## Status and remaining work

`phase-03-training-status.json` records status BLOCKED and all unavailable live metrics as null/empty, and zero executed optimizer steps. No new adapter SHA-256 or adapter manifest exists. The source patch is prepared for review on a draft branch; actual training inputs and weights remain private and local. Prior Step 9 release artifacts and genuine human review are still missing. PR #110 remains draft/unmerged. The evaluation harness regression suite is ready for Phase 4 work against the existing pinned candidate and frozen benchmark when the Phase 4 instructions arrive. No gate thresholds changed; no adapter promotion.
