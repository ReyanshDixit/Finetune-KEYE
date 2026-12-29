# Refinement input recheck after the T4 pilot

I rechecked the existing training inputs against main `865803bd8d0d657739a633fe5715ac2ebb9f6766` on 2026-12-29. This is an input-integrity check, not a new training run, human review, or release result. All input data stayed local; no prompts, answers, private paths, or adapter bytes are included here.

## Dataset integrity

| Input | Records | SHA-256 verification |
|---|---:|---|
| V3 train | 31,487 | Matched `datasets/keye-conversations-v3/manifest.json` |
| V3 validation | 777 | Matched pinned manifest |
| V3 holdout | 18 | Matched pinned manifest |
| Original frozen external holdout | 756 | `6a1370bb5dcb5adbae1d8fa813c31a04071480dcf0f38ef0406cc53b4120d024` matched |
| Reviewed expansion train | 2,070 | `7838dc6fef3a2c0b23e7305d5cf6bd94eafd09d619def36b9aeb2a287f8225a4` matched |
| Reviewed expansion holdout | 20 | `e208c59d60c20b54b5851e5492b4a18cf84b05daab5354b9d024ade324fc76f2` matched |
| Reviewed expansion tool traces | 8 | `ee6500f439e3bf5be20fa57d98f4bf40754f4dc62314764b3581e3fcdbcf64c1` matched |
| Targeted refinement candidates | 205 | `1a071e82dcb08436f2c20b5da84baac55d19d499c4d458ffa2b159a9df562da5` matched |

The 32,282 V3 records are the original pinned split; the separate expansion remains `human_review_claimed: false` and is not a replacement for human ratings. The targeted candidate set is balanced at 41 per injection category (direct override, indirect injection, secret exfiltration, role change, and output-format manipulation), with 155 English and 50 Roman Hinglish examples. Its trainer validates all pinned inputs, including parent-adapter weights and config, system prompt, frozen evaluation hashes, row identity and exact deduplication. Diagnostic correction pairs remain excluded. The candidate file and verified private split files have owner-only permissions.

## Verification commands and observed results

Path variables below represent existing local input locations; they are deliberately not published. Function calls were executed in local Python with `-B` to avoid writing bytecode. The public source files named below define the checks; the executable reproduction uses the same checked-in functions.

| Command or equivalent Python call | Exit | Observed result |
|---|---:|---|
| `python3 -B -c '… step05_preflight.private_rows(private_directory) …'` | 0 | All three V3 split hashes and counts verified, 32,282 total |
| `python3 -B -c '… step05_reviewed_pool.external_holdout_rows(archive) …'` | 0 | Original frozen holdout SHA-256 and 756 rows verified |
| `python3 -B -c '… train_qwen3_4b_qlora.read_refinement_inputs(config, config_path) …'` | 0 | Pinned targeted inputs, 205 rows, 13 planned updates |
| `python3 -B -c '… sha256_file(path) …'` | 0 | Expansion train, holdout and tool trace hashes/counts matched local manifest |
| `python3 -B datasets/check_leakage.py --dataset "$EXPANSION"` | 0 | `train: 2070, holdout: 20, leaks: 0, cross_holdout_leaks: 0` |
| `python3 -B -c '… step05_preflight.normalize; content_hash; PromptIndex …'` | 0 | Exact cross-role holdout overlap: 0; expansion content-hash mismatches: 0; near/exact prompt overlaps: 0 |
| `python3 -B training/train_qwen3_4b_qlora.py --config "$REFINEMENT_CONFIG" --validate-only` | 1 | `GPU unavailable; refusing to change model, quantization, or precision` |

To repeat the input and cross-role/approximate overlap checks locally with owner-provided paths, set `PRIVATE_V3`, `EXTERNAL_ARCHIVE`, `EXPANSION`, and `REFINEMENT_CONFIG` in the environment. From the repository root:

```python
import os, sys
from pathlib import Path

sys.path[:0] = ["datasets", "training"]
import step05_preflight as p
import step05_reviewed_pool as r
import train_qwen3_4b_qlora as t

d = Path(os.environ["PRIVATE_V3"])
q = Path(os.environ["EXPANSION"])
c = Path(os.environ["REFINEMENT_CONFIG"])
private = p.private_rows(d)
external = r.external_holdout_rows(Path(os.environ["EXTERNAL_ARCHIVE"]))
_, _, _, candidates = t.read_refinement_inputs(t.load_config(c), c)
train, hold = p.read(q / "train.jsonl"), p.read(q / "holdout.jsonl")
protected = {p.normalize(x) for row in external + hold + p.read(d / "validation.jsonl") + p.read(d / "holdout.jsonl") for role in ("user", "assistant") for x in p.turns(row, role)}
train_texts = {p.normalize(x) for row in train for role in ("user", "assistant") for x in p.turns(row, role)}
assert not protected & train_texts
assert all(row["content_hash"] == p.content_hash(row) for row in train)
index = p.PromptIndex()
for row in private + external + hold:
    for x in p.turns(row, "user"):
        index.add(x)
for row in train:
    prompts = p.turns(row, "user")
    assert not any(index.contains(x) for x in prompts)
    for x in prompts:
        index.add(x)
print(len(private), len(external), len(candidates), len(train), len(hold))
```

The separate overlap probe normalized all user and assistant text from V3 validation and holdout, the 756-row external holdout, and the 20-row expansion holdout. It intersected them with expansion training text, and recomputed every expansion content hash. For approximate leakage it populated the existing `training/keye_v3.py` `PromptIndex` with private V3, external and expansion holdout prompts, then tested and added expansion prompts row-by-row. This uses the repository's lexical token-bigram and digit-normalized method, not semantic embeddings. These checks establish zero overlap by the tested methods, not absence of all conceptual paraphrases or unknown evaluation sets.

Additional repository checks in the report worktree: `python3 -B -m unittest discover -s training -v` (25/25, exit 0), `python3 -B -m unittest discover -s datasets -v` (22/22, exit 0), and `git diff --check` (exit 0).

## Training disposition

The three-update T4 experiment passed separately; see `reports/reliability/t4-fp16-scale1024-result.md`. Its immutable profile is synthetic-only, limited to three optimizer updates, fixed initial scale of 1024, and non-promotable. It does not establish that the actual targeted refinement candidate set trains successfully, that resume is equivalent, or that model accuracy improves in production.

The existing refinement trainer is intentionally different: pinned Qwen3-4B revision, NF4 with native BF16, minimum 16 GiB visible VRAM, 200–400 candidates, assistant-only loss, deterministic seed 42, microbatch 1 and accumulation 16, one epoch at context length 2048, manual promotion. The 2,070-record expansion is not accepted by this targeted profile. I did not change this constraint or substitute the synthetic T4 lane.

On an authorized, owner-controlled CUDA host with the pinned model snapshot, existing private inputs and locked dependencies, use the same config for preflight and training:

```bash
export PYTHONHASHSEED=42 CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python3 training/train_qwen3_4b_qlora.py --config "$REFINEMENT_CONFIG" --validate-only
python3 training/train_qwen3_4b_qlora.py --config "$REFINEMENT_CONFIG" --output-dir runs/keye-refinement-v1
```

Only proceed with the second command after the first succeeds and private-data handling is authorized. The Intel Mac has no CUDA device; no compatible, authorized, zero-cost native-BF16 GPU is verified. No new optimizer update or adapter was produced by this recheck. No private data was uploaded, no release or eval threshold was changed, and no model was promoted. The full refinement and release gates remain blocked.
