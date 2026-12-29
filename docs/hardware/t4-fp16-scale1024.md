# Conservative-scale synthetic T4 pilot

The paired no-step probe observed the same third-window forward loss and restored state with all 11,796,480 gradient elements finite at initial scale 1,024 (six zeros), whereas 65,536 reproduced 1,679,392 nonfinite elements. No optimizer step was made by either arm. This supports scale sensitivity, not the exact mechanism or successful training. The separate 1,024 lane now tests three full optimizer updates and paired synthetic evaluation from a fresh base; the first two updates also start at 1,024, so this is not a replay of the prior checkpoint.

Run only on a separately authorized free single T4, with the already verified public snapshot and a new run ID:

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -B -m training.t4_fp16_experiment --execute --acknowledge FREE_T4_SYNTHETIC_ONLY --weights-dir "$VERIFIED_SNAPSHOT" --run-id scale1024-001 --scale1024
```

The separate config pins 1,024 and three updates, a five-minute watchdog, separate output root `runs/keye-t4-fp16-scale1024/`, immutable experiment-only/non-promotable identity, and all existing snapshot, config, dependency, fixture, precision, device, seed, memory, gradient, clipping, optimizer and checkpoint checks. No resume, automatic numerical retry, backoff, alternate scale, private input, or promotion. Initial scaling is the sole numerical change; all three accepted before/after scales must be 1,024. On any failure stop and record it, without advancing to another optimizer window.

The worker computes all four baseline/final synthetic losses and paired deltas. Completion validation requires three finite, guarded updates at the fixed scale, exact paired losses/deltas and verified checkpoint lineage/final adapter hash. Successful completion establishes only bounded synthetic numerical feasibility, never release quality or authorization for real data. A lower-scale full training candidate, private evaluation and human review remain separate decisions. Existing BF16 and FP16 configurations and the no-step scale probe remain unchanged. Historical checkpoints remain tied to their exact source digest.

GPU execution has not yet been validated by this implementation. Local tests cover the pinned config, strict fresh-only CLI, identical default scaler initialization, no-step regressions and final completion marker. Rollback: revert the scoped change; original configuration and defaults are unchanged.
