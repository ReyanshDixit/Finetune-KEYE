# Paired T4 FP16 scale probe

This is a separate **EXPERIMENT_ONLY / NON_PROMOTABLE** synthetic diagnostic, not an adapter training or release lane. The [observed reproduction](../../reports/reliability/t4-fp16-gradient-diagnostic-result.md) stopped at window three, with 1,679,392 nonfinite gradient elements and zero missing gradients at scale 65,536. The cause remains unknown. The finite-only maximum excludes NaN/Inf; neither it nor an estimate from the final FP32 trainable gradients can bound FP16 backward intermediates. Peak CUDA memory counters are cumulative within the worker.

## Pinned design

The original pilot and BF16 configuration files and the dependency and public model pins are unchanged. The probe has a separate SHA-256-pinned configuration, output directory, explicit opt-in, fresh run identifier and five-minute worker wall-clock ceiling. Setup must remain separately bounded, free and offline with the verified public snapshot available. No resume or private inputs are accepted. The original default command remains nonexecuting.

Run only in a separately authorized free single-T4 session:

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -B -m training.t4_fp16_experiment --execute --acknowledge FREE_T4_SYNTHETIC_ONLY --weights-dir "$VERIFIED_SNAPSHOT" --run-id scale-probe-001 --probe-scales
```

1. Validate all original pilot pins and preflight checks plus the separately pinned probe config.
2. Complete the original first two synthetic updates under the unchanged guards. Require the fresh checkpoint manifest, step cursor and adapter SHA-256 to match the previously observed second adapter hash; abort on mismatch. Never consume a checkpoint from an old failed run.
3. Restore optimizer and RNG state from that verified fresh checkpoint for each arm, verify identical trainable weights, model buffers, optimizer and RNG fingerprints at the start, and zero gradients. Build a fresh scaler for each arm. Evaluate scale **1,024 first**, then **65,536** only if the candidate gradients were finite, so a failing conservative arm immediately stops and the expected nonfinite baseline is the last possible observation.
4. Replay the same third window, exact ordered fixture indices, supervised token counts and normalized microbatch weights using the existing math-only SDPA, FP16/NF4, seed, assistant-only loss and finite-logit, loss, gradient and memory checks. At the pre-optimizer boundary, capture scaled/unscaled counts and per-parameter finite max and zero counts; stop before clipping, stepping or scaler update. An optimizer pre-hook forbids any probe step. Verify unchanged weights, buffers and optimizer state and no third checkpoint. No gradients, model values, raw prompt text or responses are written by the probe.
5. Require matching forward losses for both arms. Record independent aggregates and matching state digests. Invalid/incomplete/missing-gradient arms, changed state, unexpected optimizer action, mismatched loss, pin mismatch, timeout or headroom breach fail closed. Never retry numerics automatically.

The observed prior window-three fixture indices were 13,38,45,2,27,37,5,34,6,8,14,15,17,1,7,40 with 87 supervised tokens; these are comparison evidence, not numerical acceptance criteria. The historical finite maximum was pre-unscale 64,279.21484375, post-unscale 0.9808229804039001. Inspect the fresh per-parameter max and zero counts and note any change; zeros are only an underflow proxy.

A finite candidate and nonfinite baseline yield `SCALE_SENSITIVITY_OBSERVED`; both finite yield `BASELINE_FAILURE_NOT_REPRODUCED`. The successful worker status is `PROBE_RECORDED` meaning the diagnostic evidence was collected, never that training passed. Candidate nonfinite stops after its evidence record, with failed run status. A baseline nonfinite is the final diagnostic observation; no further training or optimizer step is possible.

Outputs are confined to `runs/keye-t4-fp16-scale-probe/<run-id>/`; the two successful prefix checkpoints remain non-promotable. The two arm files and paired result contain aggregates and fingerprints, not raw tensor dumps. A separately preregistered and reviewed three-window synthetic lane would be required for training feasibility if the hypothesis is supported. No automatic scale=1 probe, fallback precision, skipped optimizer window, threshold modification, live evaluation claim or model promotion is allowed. Historical checkpoints remain tied to the exact source digest that created them.

## Verification and rollback

Local unit tests cover the opt-in and separate output root, pin checks, pre-step abort, hard step rejection, two-arm state and loss matching, fail-closed candidate, checkpoint identity, and rejection of an ordinary paused pilot result as a probe result. Real CUDA execution remains unverified until the authorized run. Revert this scoped implementation and its separate config to remove the feature; original training defaults and release criteria are unchanged.
