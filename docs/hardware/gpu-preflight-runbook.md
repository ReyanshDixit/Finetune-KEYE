# Read-only KEYE refinement GPU preflight

**This preflight is read-only and does not authorize spending or training.** It neither starts a model nor allocates tensors, installs packages, downloads weights, provisions a cloud resource, accepts terms, uploads files, signs up for anything or promotes an adapter. It checks current local prerequisites only. A PASS is not release approval, proof of training, or proof that a model fits in available VRAM during optimization.

## Reviewed identity (unchanged)

- Base model `Qwen/Qwen3-4B-Instruct-2507`; immutable revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
- Refinement config and status are recorded in the **unmerged** PR #111 checkout (reviewed draft head `756d167160c0edfa8ecfe737e214bdff99732b72`), at `reports/refinement/phase-03-training-config.json` and `reports/refinement/phase-03-training-status.json`. The config SHA-256 `41121b1527d42f7547400384d53293fa04efb2a9d98219f3b65e3ceb0def9a98` is pinned, and must agree with the status file. It is absent from main; the generic `training/qwen3_4b_qlora.json` is not a substitute.
- Existing `training/train_qwen3_4b_qlora.py` refinement path keeps NF4/double quant and BF16, seed 42, rank 16, alpha 32, q/k/v/o targets, manual promotion. This preflight reads the required `min_vram_gb` (16 GiB in that reviewed config) and insists on exactly one visible native NVIDIA CUDA device. It does not change the trainer, config, thresholds, or defaults.
- Dependency versions come from `scripts/qwen3-4b-cuda-requirements.txt`; installed local CUDA build suffixes are allowed for the reviewed package versions. NumPy must import. The script does not resolve or install dependencies.

## Zero-spend procedure

At a repository root, inspect the currently available machine, without making a reservation or signing into a provider:

```bash
python3 -B scripts/gpu_preflight.py --help
python3 -B scripts/gpu_preflight.py --json-only
```

The default command fails closed if main lacks the reviewed phase-03 config. Do not copy the private inputs into the public checkout. If the owner already has an authorized **local** reviewed checkout, use the existing references:

```bash
: "${REVIEWED_CHECKOUT:?Set this to the existing authorized local checkout}"
python3 -B scripts/gpu_preflight.py \
  --config "$REVIEWED_CHECKOUT/reports/refinement/phase-03-training-config.json" \
  --status "$REVIEWED_CHECKOUT/reports/refinement/phase-03-training-status.json" \
  --checkpoint-dir "$REVIEWED_CHECKOUT/runs/keye-refinement-v1" \
  --json-only
```

The dataset reference resolves relative to the config directory; only the parent and declared file are checked by stat. Its contents and private holdout are never opened or transferred. `output_dir` is cwd-relative in the draft trainer, so specify `--checkpoint-dir` pointing to the intended trainer cwd-relative output directory when running the utility from a separate checkout. It checks the nearest existing ancestor filesystem without creating a directory. Because the pinned config has no disk threshold, C16 uses a conservative 30 GiB free-disk **preflight** default (not a training/evaluation threshold) for a roughly 8 GB parent plus environment/checkpoints; free disk does not guarantee a full run fits.

For model files, optionally point `--weights-dir` at the already-local immutable snapshot. By default the path is the pinned revision within `HF_HUB_CACHE` (or `HF_HOME/hub`, or the standard home-directory HF cache). C13 verifies concrete declared safetensors shards and index presence and sizes using immutable metadata in `src/train_qwen3_4b.py`; C14 checks the declared tokenizer/config size and hash using Git blob SHA-1 or LFS SHA-256 as appropriate. Full weight hashes, actual tokenizer semantics, private-input integrity and checkpoint-resume equivalence remain the existing trainer's responsibilities. No downloads are performed.

By default C13 makes **no** network request. `--check-network` explicitly opts into a status-only request for the pinned public Hugging Face metadata URL with no credentials, proxy, redirects or response-body download; it cannot make missing local weights pass. Leave this flag off until separately authorized. The dry run did not call it. A `--report PATH` explicitly writes a new JSON file without replacing an existing file or creating its parent. Default invocations write stdout/stderr only; `--json-only` suppresses diagnostic stderr. Keep reports containing local paths private or redact them before sharing.

## Interpret outcomes

The script emits one JSON object `{overall, exit_code, checks, config_path, config_sha256, generated_at}`. Checks C1–C17 are ordered, with `PASS`, `FAIL`, or `BLOCKED`, and a diagnostic `detail`. Standard stderr lists each check; dependencies of missing CUDA or missing/untrusted config are marked BLOCKED rather than pretending to verify them. Only every PASS produces exit 0. Exit 1 is FAIL/BLOCKED (integrity mismatch takes explicit FAIL precedence; unavailable prerequisites otherwise yield BLOCKED); exit 2 indicates CLI/startup/report-output failure.

| Check | Requirement |
| --- | --- |
| C1–C3 | Python ≥3.10, importable reviewed torch, NVIDIA CUDA available; no CPU, ROCm or MPS fallback. |
| C4–C6 | Exactly one visible NVIDIA GPU, name confirmed; native BF16 (`compute capability >= 8` plus `is_bf16_supported(including_emulation=False)`); one device's total bytes meet actual config VRAM minimum. Never sum T4 or multiple GPUs. |
| C7–C9 | bitsandbytes, transformers (and reviewed dependency versions/NumPy), peft import; no installation. |
| C10–C12 | Reviewed config present/digest, trusted recorded status/pin agrees, immutable public base identity. Missing/mismatched C11 blocks C12–C17 evaluation. |
| C13–C14 | Local concrete declared model shards/index present and sizes match; tokenizer/config bytes match declared hashes. |
| C15 | Private dataset directory and configured file exist; stat only, no content read. |
| C16 | Free disk on checkpoint output filesystem, conservative 30 GiB check. |
| C17 | Read-only `nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits` query, no PID disclosure. Unavailable executable has explicit optional-skip PASS note, not hardware readiness; competing processes block. |

Mocked CPU tests cover a simulated 24 GiB device, native BF16/Tesla T4 rejection, multiple GPUs, insufficient memory, missing/tampered config, missing status/file and tokenizer mismatch, mocked network statuses and no default writes/requests. They are test fixtures, not live GPU results.

The next action on a BLOCKED result is to identify an already-authorized no-cost Linux/NVIDIA host with a single compatible device meeting the reviewed minimum, verified local dependencies/snapshot, owner-accessible private inputs and sufficient disk. Free quota is not guaranteed. Do not reserve, purchase, sign up, approve terms, allocate or upload anything to a third party. Once the owner separately supplies an authorized compatible host, run the preflight there. The prior draft trainer's own `--validate-only` command is the next separate review step; a live training command is outside this tool's scope. No release gate may be changed and no adapter may be promoted based on this preflight.
