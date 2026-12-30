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

## Fresh continuation reproduction

**SUCCEEDED at three evaluated windows (two guarded prefix optimizer updates, third window no-step comparison).** On Dec 30, I ran the already-merged and pinned no-step probe once, at commit `c3fcdfb49108f70e3a4b4a7f852eff4058bcf2f7`, free Kaggle T4. Before starting, quota showed 00:39 / 30 hours; session was explicitly stopped and displayed OFF afterwards. No spend, no private input, no promotion, no final adapter. The temporary intermediate prefix checkpoints are not release candidates. This re-runs the paired no-step probe, not the separate historical three-update 1,024 pilot.

Preflight exit 0, 15/15: python, pins, torch, bitsandbytes, transformers, accelerate, huggingface-hub, safetensors, setuptools, peft, numpy, hardware, smi, snapshot (11/11 public files), disk. Device T4 15,636,037,632 bytes total, 15,526,068,224 free at preflight, driver 580.178.04, CUDA 13.0, free scratch 2,670,391,484,416 bytes. Additional probe pin check exit 0, `eb76854a3d4759e951935193af7e663807bb1cb0585179591e35f1665503b9a2`; focused tests 56/56 exit 0.

| Window | Loss | Peak allocated bytes | Peak reserved bytes | Free bytes | Scale before / after | Tokens/s |
|---:|---:|---:|---:|---:|---|---:|
| 1 | 2.127790136867904 | 5524574720 | 5869928448 | 9565962240 | 65536 / 65536 | 357.3806293734049 |
| 2 | 2.3413137476453323 | 5619470848 | 5895094272 | 9540796416 | 65536 / 65536 | 352.72262884185983 |
| 3, low scale | 1.4126242253908046 | unreported | unreported | unreported | 1024 / no update | unreported |
| 3, original scale | 1.4126242253908046 | unreported | unreported | unreported | 65536 / no update | unreported |

The pinned no-step variant checks memory in each arm but does not emit per-arm memory/time, and does not emit gradient maxima for the first two prefix windows. I did not change the pinned trainer to manufacture these metrics. The 288 per-parameter maxima for both phases of each third-window arm were collected in [the numeric sidecar](t4-fp16-scale-probe-maxima.json); every unscaled maximum was observed to equal the scaled maximum divided by its power-of-two scale exactly. Null means no finite gradient value, not zero. Aggregate counts and maxima exactly reproduced the original two-arm table above (both arm-record hashes identical). Prefix checkpoint file hashes verified. 1,024: 11,796,480 finite, 6 zeros, 1004.2688598632812 before and 0.9807313084602356 after; 65,536: 10,117,088 finite, 1,645,284 NaN, 34,108 Inf, 64279.21484375 before and 0.9808229804039001 after.

Commands:
- `python -B scripts/t4_fp16_preflight.py --weights-dir "$VERIFIED_SNAPSHOT"`: exit 0.
- `python -B -c 'from training.t4_fp16_scale_probe import validate_config; print(validate_config())'`: exit 0.
- `python -B -m unittest discover -s tests -p 'test_t4_fp16*.py' -q`: exit 0 (56).
- `CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 python -B -m training.t4_fp16_experiment --execute --acknowledge FREE_T4_SYNTHETIC_ONLY --weights-dir "$VERIFIED_SNAPSHOT" --run-id continuation-scale-probe-001 --probe-scales`: exit 0, 171.542 seconds. Result PROBE_RECORDED / SCALE_SENSITIVITY_OBSERVED, 2 prefix updates and 0 probe updates. No third checkpoint or final adapter. Both arms matched start state exactly; no second arm would execute if first were nonfinite.

This is a hypothesis test: scale sensitivity is supported, not proven causal sufficiency. Without scale-1 measurement, the precise mechanism cannot be claimed. Original lane remains blocked on the nonfinite guard. A separate full 1,024 experiment already completed historically (see t4-fp16-scale1024-result.md), but is not the current probe, does not establish production quality, and was not promoted.
