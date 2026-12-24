# Qwen3-4B QLoRA training path

This path is a config-driven QLoRA training entrypoint for `Qwen/Qwen3-4B-Instruct-2507` at pinned revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Promotion stays **manual**. This path never edits runtime defaults or auto-selects an adapter.

## Config

`training/qwen3_4b_qlora.json` records the base model and revision, 4-bit NF4 quantization with BF16 compute and double quant, LoRA rank/alpha/dropout/target modules, seed `42`, `resume_from_checkpoint: "auto"`, `min_vram_gb: 16.0`, `assistant_only_loss: true`, `include_closing_tokens: true`, and `promotion_mode: "manual"`.

## Helpers

`training/train_qwen3_4b_qlora.py` loads and strictly validates that config, seeds stdlib `random` plus `PYTHONHASHSEED` (and NumPy/PyTorch when installed), sets deterministic CUDA flags when PyTorch is present, resolves the latest `checkpoint-*` directory or an explicit resume path, and builds assistant-only labels. Inclusive assistant spans keep answer tokens and closing tokens; every other position is `-100`. Invalid spans fail closed. The pinned base model, revision, 4-bit NF4 load, and BF16 compute dtype cannot be silently replaced.

The VRAM guard raises `RuntimeError` when no GPU is detected or detected VRAM is below `min_vram_gb`. It never silently changes model, quantization, or precision. `--validate-only` runs config validation and the VRAM check without starting live training. Live training lazy-imports `torch` / `transformers` / `peft` and fails fast if the ML stack, GPU, or dataset is missing. Metrics are written only after a real run.

After training, `adapter_manifest.json` stores SHA-256 checksums for every adapter file plus `dataset_sha256`, `config_sha256`, `base_model`, `base_revision`, `seed`, `resumed_from`, and `promotion_mode: "manual"`. The manifest is written with an atomic replace. Verification recomputes those checksums and fails on tampering. `eval/test_adapter_manifest_gate.py` feeds that training manifest into `eval/release_gate.py`. An intact manifest can write `reports/eval/promotion-manifest.json`. A modified or missing adapter weight or config byte fails closed and leaves any previous promotion manifest untouched. A JSON report and a short Markdown summary are emitted beside the run. The JSON report includes `train_loss_curve`, `eval_loss_curve`, `tokens_per_second`, `peak_vram_gb`, and `wall_clock_seconds`. Offline tests write those fields as empty or null when live training did not run.

## Offline tests

`python -m unittest discover -s training -v` covers config validation, seeding, resume resolution, assistant-only masking, the VRAM guard, no-silent-fallback enforcement, training-report schema, and manifest/report checksums. Live GPU QLoRA training is out of scope for CPU-only environments. `--validate-only` still runs the VRAM guard and fails closed when no GPU is present. The training split is `datasets/multilingual-v1/train.jsonl`.
