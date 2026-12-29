# T4 FP16 pilot eligibility

This separate preflight checks the immutable synthetic-only experiment configuration in `training/experiments/t4_fp16_config.json` (SHA-256 `ae33a46faa77937425ec49d8ed4fc99470aa5030c163aae26ed74e25016cf051`). It does not authorize a GPU allocation, training, promotion, paid resource, private upload, or a release gate change. The reviewed BF16 trainer and its original preflight remain untouched.

On an already authorized, zero-cost host, use exactly one visible T4. Set a single numeric CUDA_VISIBLE_DEVICES index before Python imports CUDA (for example, CUDA_VISIBLE_DEVICES=0 even on a single-GPU host); do not use a UUID in this runner's environment or combine VRAM. The preflight maps the selected device to its UUID internally. Supply the verified local model snapshot; no network access or download is attempted.

```sh
python3 -B scripts/t4_fp16_preflight.py --help
python3 -B scripts/t4_fp16_preflight.py --weights-dir "$LOCAL_PINNED_SNAPSHOT"
python3 -B -m unittest discover -s tests -p test_t4_fp16_preflight.py -v
```

The check verifies the public source metadata, complete weight/index/tokenizer digests, the frozen FP16 and original BF16 config hashes, pinned package versions/imports, NVIDIA CUDA device count/name, SM 7.5 architecture support, exact CUDA and `nvidia-smi` memory counters, driver, selected-device idle status, and conservative 30 GiB checkpoint filesystem capacity. The UUID/PID mapping remains internal to the process. Any undeclared model file other than documentation/registry metadata is rejected. `--checkpoint-dir` checks the nearest existing directory without creating it. No private dataset, parent adapter, review workbook, or release evidence is read. The imported CUDA libraries may initialize a CUDA context to inspect actual free memory; no model is loaded, no training tensor is allocated and no optimizer window runs.

Default output is JSON to stdout (no file writing); exit 0 means only read-only prerequisites passed, exit 1 means FAIL/BLOCKED, exit 2 means startup failed. `live_probe_status=UNVERIFIED`, `execution_authorized=false`, `classification=EXPERIMENT_ONLY`, and `promotion=NON_PROMOTABLE` remain fixed in every readiness result. A pass cannot demonstrate numerical feasibility, working NF4/FP16 kernels, usable runtime quota, or a completed training run. The 1 GiB free-memory floor is a pilot safety guard; initial measurement does not replace live post-step peak/headroom checks.

The experiment is limited to 512 tokens, microbatch 1, accumulation 16, at most 3 completed updates and 30 minutes, seed 42, checkpoint cadence 1, NF4 double quant with FP16 autocast and FP32 trainable LoRA/optimizer state. FP16 forward overflow and unsupported deterministic kernels are fail-fast conditions; there is no automatic dtype/model/context/device fallback. 1024/2048-token runs require separate named configurations and independently reviewed actual 512-token memory/finite-loss/gradient/resume evidence before a new explicitly authorized run. The verifier and critic must both approve such evidence; nominal T4 capacity is not sufficient.

No live GPU run was performed during implementation. Mock tests verify fail-closed behavior, not physical GPU or training success. The independent human-review and full release gates remain separate and cannot be satisfied here.
