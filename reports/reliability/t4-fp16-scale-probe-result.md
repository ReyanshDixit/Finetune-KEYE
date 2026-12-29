# T4 paired loss-scale probe result

**PROBE_RECORDED / SCALE_SENSITIVITY_OBSERVED — EXPERIMENT_ONLY / NON_PROMOTABLE.**

I ran the separately pinned [paired scale probe](../../docs/hardware/t4-fp16-scale-probe.md) on a free Kaggle T4 at exact source commit `5facefe926703bdfcce12f9e001f0c381bc0d976`. The preflight passed 15/15 checks, all 11 public snapshot objects were verified and 51/51 focused T4 tests passed. The probe exited 0; this is a successful diagnostic, not completed training. The separately pinned probe configuration SHA-256 is `eb76854a3d4759e951935193af7e663807bb1cb0585179591e35f1665503b9a2`.

I reproduced two successful prefix optimizer updates with cursor positions 16 and 32. Each checkpoint's five files verified, and both adapter hashes matched the previous [gradient diagnostic](t4-fp16-gradient-diagnostic-result.md):

- Update 1: `0861706cd17734d7804f65c1c71d5e182f77f28905dde54dc1b859cb582027ef`
- Update 2: `cf93f64706d54325cae63b64f090c47dadf9d12deed3ce4af33d854f711c3be3`

Both arms replayed the same third synthetic window at loss 1.4126242253908046, with ordered fixture indices `[13,38,45,2,27,37,5,34,6,8,14,15,17,1,7,40]`. The saved start-state fingerprints were identical:

| State | SHA-256 |
|---|---|
| Buffers | `2814894bbbeb0761775e8496c39a84f1dce73c453e6b2a5290f8a3827c60baa2` |
| Optimizer | `c54e593e1cd505145a7e7a9281e1a875638195c1047b8a3cea47889fb36497f2` |
| RNG | `dd6a82c50f3c999c2d7ea73ff0a615450c9014a0a24f4e745fda10d2e2078374` |
| Weights | `1044add6729d74081ad8137c5cc9960c69e06bc7be4fbf38d2cdafbf27340f31` |

## Matched gradient observations

The scaled and unscaled classification counts matched within each arm. No missing gradient parameters or elements occurred.

| Loss scale | Finite elements | NaN | Inf | Exactly zero | Nonfinite parameters | Scaled finite-only max | Unscaled finite-only max |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 11,796,480 | 0 | 0 | 6 | 0 | 1004.2688598632812 | 0.9807313084602356 |
| 65,536 | 10,117,088 | 1,645,284 | 34,108 | 0 | 42 | 64279.21484375 | 0.9808229804039001 |

Both counts cover 11,796,480 elements. The 65,536 arm reproduced the previous 1,679,392 nonfinite elements (14.24%). The finite-only maximum excludes NaN/Inf; six zeros at scale 1,024 are an underflow proxy, not proof of numerical underflow.

The notebook printed these arm-record SHA-256 values:

- Scale 1,024: `e114fa6bbf56a0acc92b7577d9e201e624e4fa73c2575bc706b0e263e05f7500`
- Scale 65,536: `aa5670d787442d8a9ec1f08573239a06c666efc4c83c99e54c906d6e77c4c066`

The worker recorded **zero probe optimizer updates**, no third checkpoint, and two prefix updates overall. Only synthetic aggregate metadata was copied to the notebook output; persistence of raw records after session termination is unverified. The GPU session was visibly off at 00:34 of the 30-hour free quota; no paid compute.

## Interpretation and next gate

On this **single matched synthetic window**, lowering initial scale to 1,024 avoided the observed nonfinite gradients while keeping the forward loss identical. This supports scale sensitivity, not proof of the exact FP16 intermediate causing failure, all-window stability, valid optimizer stepping, live model quality or production readiness.

A separately pinned full three-update **synthetic** pilot at scale 1,024 remains to be designed, reviewed and executed. Require all three optimizer updates, unchanged gradient/optimizer safety gates, hash-verified checkpoints and final paired evaluation. The original pilot and BF16 configuration, release thresholds, runtime and model defaults remain untouched. No adapter from this probe is promotable.
