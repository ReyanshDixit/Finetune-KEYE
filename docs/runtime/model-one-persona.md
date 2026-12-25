# Model One persona

The browser orchestrator reads `services/orchestrator/prompts/model_one_system.md`. The primary catalog entry remains `model-one`; its display name is Model One · 0.1, creator Reyansh, and persona `classical-hinglish-mentor`. Runtime backend, adapter selection, streaming contracts, and existing safety and evaluation gates are unchanged.

## Persona fine-tune seed

I authored 224 short synthetic seed dialogues under `datasets/persona/model-one-persona-v1/` (168 training, 28 validation, 28 held-out). The [dataset card](../../datasets/persona/model-one-persona-v1/README.md) and checksum manifest document the source and limitations. The seed uses the current canonical training system role from `src/prompt_system.py` rather than changing its identity or the trainer's provenance validation. Runtime instructions are separately applied by the streaming API. This is a new base-adapter experiment, not a continuation of an earlier adapter or a model promotion.

## GPU host instructions

The release checkout did not expose NVIDIA CUDA hardware or the pinned cached checkpoint. No training or generation was started and no new adapter exists. On a compatible CUDA host, prepare the pinned Python 3.11 dependencies exactly as documented in [the QLoRA runbook](../QWEN3_4B_QLORA.md). Run the following from the repository root in Bash. Use a new output directory; do not overwrite an existing run. These commands use the same documented seed, context, learning rate, accumulation, epoch and maximum-example settings.

```bash
set -euo pipefail
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA GPU unavailable"
gpu = torch.cuda.get_device_properties(0)
assert gpu.total_memory >= 14 * 1024**3, "At least 14 GiB visible VRAM required"
print(gpu.name, gpu.total_memory)
PY

export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python - <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
sys.path.insert(0, "src")
from train_qwen3_4b import BASE_ID, REVISION, FILES, verify_files
snapshot = Path(snapshot_download(BASE_ID, revision=REVISION, allow_patterns=list(FILES),
                                 cache_dir=".cache/qwen3-4b", token=False))
verify_files(snapshot, FILES)
print("Pinned base files verified")
PY

python - <<'PY'
import hashlib
import json
from pathlib import Path
seed = Path("datasets/persona/model-one-persona-v1")
manifest = json.loads((seed / "manifest.json").read_text(encoding="utf-8"))
for name, expected in manifest["files"].items():
    assert hashlib.sha256((seed / name).read_bytes()).hexdigest() == expected, name
rows = [json.loads(line) for line in (seed / "dialogues.jsonl").read_text(encoding="utf-8").splitlines()]
assert len(rows) == manifest["records"]
target = Path(".cache/model-one-persona-v1")
target.mkdir(parents=True, exist_ok=False)
for split in ("train", "validation", "holdout"):
    subset = [row for row in rows if row["split"] == split]
    data = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for row in subset).encode()
    assert len(subset) == manifest[split]["records"], split
    assert hashlib.sha256(data).hexdigest() == manifest[split]["sha256"], split
    (target / f"{split}.jsonl").write_bytes(data)
(target / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY

DATA=.cache/model-one-persona-v1
RUN=runs/model-one-persona-v1
python src/train_qwen3_4b.py check-data --data "$DATA"
python src/train_qwen3_4b.py check-batch --data "$DATA" --max-length 2048 --cache .cache/qwen3-4b --offline
python src/train_qwen3_4b.py train --data "$DATA" --output "$RUN" --seed 42 --epochs 1 --max-length 2048 --lr 0.00008 --accumulate 16 --max-train-examples 2048 --offline
python src/evaluate_qwen3_4b.py --data "$DATA" --run "$RUN" --output "$RUN/dialogues.json" --context 2048 --max-new-tokens 128 --offline
python - <<'PY'
from pathlib import Path
import hashlib
import json
run = Path("runs/model-one-persona-v1")
report = json.loads((run / "training-report.json").read_text())
for name, expected in report["adapter_files_sha256"].items():
    assert hashlib.sha256((run / "adapter" / name).read_bytes()).hexdigest() == expected, name
files = [*sorted((run / "adapter").iterdir()), run / "training-report.json", run / "dialogues.json"]
(run / "SHA256SUMS").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(run)}\n" for p in files), encoding="utf-8")
PY
(cd "$RUN" && sha256sum -c SHA256SUMS)
```

On macOS or systems lacking `sha256sum`, use the Python verification above and an equivalent SHA-256 manifest checker. The CUDA host must have the pinned full checkpoint cached before the training command starts. A failed check stops the sequence; do not weaken the checks or overwrite run artifacts. The evaluator generates matched base and tuned answers for the full held-out split. Completion of generation is not a semantic pass; independently assess creator attribution, style, correction, refusal, uncertainty, citation grounding and language behavior under the existing release criteria. This 28-row holdout is not large enough to meet the existing general release gate by itself. Record actual commands, exit codes, hashes, and reviewed results. Do not deploy or change the default model.

## Release evidence

- `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader`: exit 127, `nvidia-smi: command not found`. No NVIDIA device could be verified.
- `python3 -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())'`: exit 1, `ModuleNotFoundError: No module named 'torch'`.
- `test -d .cache/qwen3-4b/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/cdbee75f17c01a7cc42f958dc650907174af0554`: exit 1, pinned checkpoint cache absent.
- Documented seed materialization and `python3 src/train_qwen3_4b.py check-data --data .cache/model-one-persona-v1`: exit 0, all 224 rows and three split checksums verified.

Training: blocked, not run. Held-out generation: not run. Adapter checksum: not available. Promotion: not performed.
