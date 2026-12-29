# T4 gradient diagnostic result

**FAILED; EXPERIMENT_ONLY / NON_PROMOTABLE.** This is a reproduction of the failure in [the initial pilot](t4-fp16-pilot.md), not a trained production adapter.

## Observed execution

The private Kaggle draft ran the exact diagnostic source commit `7a30330a7c0257809a43bb7cd2ca5f54bf5fb9ef` from [PR #128](https://github.com/ReyanshDixit/Finetune-KEYE/pull/128), using the verified public snapshot, one NVIDIA T4 and the unchanged synthetic experiment configuration. All 11 snapshot objects verified; preflight 15/15 and 29/29 focused tests passed in the GPU environment. No private training or holdout data was uploaded.

```bash
python -B -m training.t4_fp16_experiment --execute --acknowledge FREE_T4_SYNTHETIC_ONLY --weights-dir repo/verified-snapshot --run-id kaggle-t4-gradient-diagnostic-001 --diagnose-gradients
```

The original AMP scale was 65,536. The worker exited 1. The captured notebook output shows the scaled and unscaled classifications and counts matched within each window (the code checks classification consistency, not count equality):

| Attempt | Loss | Finite elements | NaN | Inf | Missing elements | Zero elements | Guard |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2.127790136867904 | 11796480 | 0 | 0 | 0 | 6782977 | pass |
| 2 | 2.3413137476453323 | 11796480 | 0 | 0 | 0 | 0 | pass |
| 3 | 1.4126242253908046 | 10117088 | 1645284 | 34108 | 0 | 0 | fail |

There were zero missing parameters in all three windows. The third failure was already visible before unscale; 1,679,392 of 11,796,480 gradient elements were nonfinite (14.24%). The loss was finite. Observed free memory at the third window was 9,540,796,416 bytes; cumulative run peaks at that point were 5,619,470,848 allocated and 5,895,094,272 reserved; total device memory 15,636,037,632. This does not establish the underlying cause.

| Completed update | Tokens/s | Input tokens | Adapter SHA-256 |
|---:|---:|---:|---|
| 1 | 337.4880489516497 | 8192 | `0861706cd17734d7804f65c1c71d5e182f77f28905dde54dc1b859cb582027ef` |
| 2 | 317.60700419514194 | 8192 | `cf93f64706d54325cae63b64f090c47dadf9d12deed3ce4af33d854f711c3be3` |

All five declared checkpoint files matched their manifests in both completed checkpoints. The adapter hashes also match the initial pilot exactly. The third window yielded no new checkpoint. The final failure record states `missing or nonfinite unscaled gradient`; the diagnostic establishes the nonfinite branch, not missing gradients. Final evaluation and actual resume equivalence remain unverified.

Only synthetic diagnostic metadata was copied to the notebook working output. Persistence after session termination is unverified. The draft session was visibly off at 00:26 of 30 hours used; no paid compute.

## Recovered aggregate diagnostic output

The stopped Kaggle notebook retains printed summaries of the raw gradient records. No GPU was restarted to recover these numbers. Each phase inspected 288 parameters with zero missing parameters; 42 had nonfinite gradient elements in window 3.

| Window | Scaled finite-only maximum absolute magnitude | Unscaled finite-only maximum absolute magnitude | Nonfinite parameters | Supervised tokens | Raw record SHA-256 |
|---:|---:|---:|---:|---:|---|
| 1 | 33628.56640625 | 0.5131312012672424 | 0 | 101 | `320fbc30c6a9843f154817b84c1e1fcac725ef05207e52f92fb6ae1ec69c640f` |
| 2 | 31508.142578125 | 0.4807761013507843 | 0 | 88 | `9b0fb9b02d419908422b15f952fce328e48a29715004f2eb94ccd69724491732` |
| 3 | 64279.21484375 | 0.9808229804039001 | 42 | 87 | `182118a677f45a1cf5e33427502f58a4d7f5559564d0e2cffe857eeec7e2a816` |

Window 3 fixture order: `[13,38,45,2,27,37,5,34,6,8,14,15,17,1,7,40]`. The hashes are the recorded notebook output, not a second download/hash of the raw files. The finite-only maximum excludes all NaN/Inf elements, and the trainable gradients are stored in FP32. It therefore cannot bound unknown true values or FP16 backward intermediate magnitudes, nor establish that lowering the scale fixes the mechanism. Exact-zero counts are an underflow proxy, not a proof of numerical fidelity. A matched no-step probe at the same checkpoint state can test scale sensitivity without allowing a failed window to advance.

## Next experimental decision

A separately reviewed, synthetic-only probe can vary **only** initial loss scaling, while holding data order, seed, optimizer, model revision, precision and all guardrails constant. A lower scale is a hypothesis, not an established fix. Retain the original failed record. If a subsequent training-run pilot is approved, require three finite completed windows, verified checkpoint hashes and final paired evaluation. The no-step diagnostic itself must not train or advance an optimizer. If any window fails, stop; do not skip a window, silently reduce the guard, or promote the adapter. Production BF16 training, independent review and all release gates remain unchanged.
