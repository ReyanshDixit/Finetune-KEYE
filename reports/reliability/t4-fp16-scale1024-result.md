# T4 FP16 scale 1,024 synthetic pilot result

**COMPLETE — EXPERIMENT_ONLY / NON_PROMOTABLE.**

The [separately pinned synthetic pilot](../../docs/hardware/t4-fp16-scale1024.md) ran on a free Kaggle T4 at exact source commit `853ab01d7ea37fe998613a1f8d0d552bdc0403d3`, config SHA-256 `b8b0ae314088f7aeaca8d7f192058ace73e01e9a7cc170a8566808d9732d56cb`. Preflight passed 15/15 checks, all 11 public snapshot files verified, and 56/56 focused unit tests passed in the GPU environment. The worker exited 0 with COMPLETE, all three optimizer updates finished, and all five files per checkpoint hash-verified.

## Observed updates

All windows consumed 8,192 input tokens and completed one optimizer update. Scale before and after each window was 1,024. Total input tokens: 24,576.

| Window | Cursor | Loss | Seconds | Tokens/s | Free bytes | Peak allocated bytes | Peak reserved bytes |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 2.127790136867904 | 23.160018260000015 | 353.71301991365505 | 9565962240 | 5524574720 | 5869928448 |
| 2 | 32 | 2.3419795006040904 | 23.44691701900001 | 349.38495297107426 | 9540796416 | 5619470848 | 5895094272 |
| 3 | 48 | 1.409212092573031 | 23.784740655999997 | 344.4225067862351 | 9540796416 | 5619470848 | 5895094272 |

Adapter SHA-256 by checkpoint:

- Window 1: `3fe521d29b452e0c1bd03533c6a39d06e0bb7e3945ec9f2c3bc3d8d802238f62`
- Window 2: `61f904eec03e9c5172a8442b5890a51d8a1713ea645780fd23a58d564dfe4a7e`
- Window 3: `9c8d52de39db1111f6ec080b946fc93ac3ecfc2d962a6ff6e24a62688ae1f734`

## Paired synthetic evaluation

| Case | Baseline loss | Final loss | Delta (final minus baseline) |
|---:|---:|---:|---:|
| 1 | 4.091025352478027 | 2.5716986656188965 | -1.5193266868591309 |
| 2 | 0.000009854493328020908 | 0.0000011920913038920844 | -0.000008662402024128824 |
| 3 | 14.368403434753418 | 4.781301498413086 | -9.587101936340332 |
| 4 | 13.43454647064209 | 8.112184524536133 | -5.322361946105957 |

Mean loss decreased from 7.973496278091716 to 3.866296470164855, about 51.51% lower on only four synthetic evaluation cases. This is descriptive evidence for this tiny synthetic experiment, not production model quality evidence or independent human review.

The [paired no-step probe](t4-fp16-scale-probe-result.md) established scale sensitivity on one synthetic window; this separate 1,024 lane completed all three guarded updates. It does not establish all-window stability beyond this run, exact FP16 failure mechanism, production response quality, generalization on private holdout, or operator resume equivalence.

Only JSON metadata was copied into notebook output. Raw temporary artifact persistence after session termination is unverified. The GPU was visibly off at 39 minutes of the 30-hour free quota; no paid compute. No model weights were published or promoted and no private data was used. The original training configurations, thresholds and runtime defaults remain unchanged.
