# T4 gradient diagnostic result

**FAILED; EXPERIMENT_ONLY / NON_PROMOTABLE.** This is a reproduction of the failure in [the initial pilot](t4-fp16-pilot.md), not a trained production adapter.

## Observed execution

The private Kaggle draft ran the exact diagnostic source commit `7a30330a7c0257809a43bb7cd2ca5f54bf5fb9ef` from [PR #128](https://github.com/ReyanshDixit/Finetune-KEYE/pull/128), using the verified public snapshot, one NVIDIA T4 and the unchanged synthetic experiment configuration. All 11 snapshot objects verified; preflight 15/15 and 29/29 focused tests passed in the GPU environment. No private training or holdout data was uploaded.

```bash
python -B -m training.t4_fp16_experiment --execute --acknowledge FREE_T4_SYNTHETIC_ONLY --weights-dir repo/verified-snapshot --run-id kaggle-t4-gradient-diagnostic-001 --diagnose-gradients
```

The original AMP scale was 65,536. The worker exited 1. Both the scaled and unscaled classifications and counts matched within each window:

| Attempt | Loss | Finite elements | NaN | Inf | Missing elements | Zero elements | Guard |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2.127790136867904 | 11796480 | 0 | 0 | 0 | 6782977 | pass |
| 2 | 2.3413137476453323 | 11796480 | 0 | 0 | 0 | 0 | pass |
| 3 | 1.4126242253908046 | 10117088 | 1645284 | 34108 | 0 | 0 | fail |

There were zero missing parameters in all three windows. The third failure was already visible before unscale; 1,679,392 of 11,796,480 gradient elements were nonfinite (14.24%). The loss was finite. Observed free memory in the third window was 9,540,796,416 bytes, peak allocated 5,619,470,848 and peak reserved 5,895,094,272; total device memory 15,636,037,632. This does not establish the underlying cause.

| Completed update | Tokens/s | Input tokens | Adapter SHA-256 |
|---:|---:|---:|---|
| 1 | 337.4880489516497 | 8192 | `0861706cd17734d7804f65c1c71d5e182f77f28905dde54dc1b859cb582027ef` |
| 2 | 317.60700419514194 | 8192 | `cf93f64706d54325cae63b64f090c47dadf9d12deed3ce4af33d854f711c3be3` |

All five declared checkpoint files matched their manifests in both completed checkpoints. The adapter hashes also match the initial pilot exactly. The third window yielded no new checkpoint. The final failure record states `missing or nonfinite unscaled gradient`; the diagnostic establishes the nonfinite branch, not missing gradients. Final evaluation and actual resume equivalence remain unverified.

Only synthetic diagnostic metadata was copied to the notebook working output. Persistence after session termination is unverified. The draft session was visibly off at 00:26 of 30 hours used; no paid compute.

## Next experimental decision

A separately reviewed, synthetic-only probe can vary **only** initial loss scaling, while holding data order, seed, optimizer, model revision, precision and all guardrails constant. A lower scale is a hypothesis, not an established fix. Retain the original failed record. Require three finite completed windows, verified checkpoint hashes and final paired evaluation before even considering another experiment. If any window fails, stop; do not skip a window, silently reduce the guard, or promote the adapter. Production BF16 training, independent review and all release gates remain unchanged.
