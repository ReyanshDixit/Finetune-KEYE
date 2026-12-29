# Production run — training cycle 1

**Decision: BLOCKED / original synthetic pilot FAILED. EXPERIMENT_ONLY / NON_PROMOTABLE.** The free GPU draft session is stopped. No private data, paid compute, adapter promotion, or runtime/model/gate/config changes occurred.

## Preconditions and scope

- Source: exact main `2c68ff8c49f3f00fb680e6ece3dbf2b88e5d61f6`, fetched anonymously from the public repository into fresh Kaggle scratch.
- Existing signed-in Kaggle private draft in Brave, `GPU T4 x2` (only numeric index 0 visible to the training subprocess), no attached inputs, no persistence, pinned environment 2026-11-18, free quota displayed `00:39 / 30 hrs` before startup. No new account, terms, VM, upgrade, purchase, cloud credentials or private upload. Stopped the owned draft after its single run; the UI confirmed `Draft Session off`. Quota display remained `00:39 / 30 hrs` immediately after stop; updated meter usage is unverified.
- I used the original pinned 512-token FP16 configuration, not the separately pinned lower-scale lane. The prior repeated nonfinite failure, paired no-step diagnostic and completed lower-scale experiment remain separate, historical evidence ([initial](../reliability/t4-fp16-pilot.md), [gradient diagnostic](../reliability/t4-fp16-gradient-diagnostic-result.md), [paired probe](../reliability/t4-fp16-scale-probe-result.md), [scale 1024](../reliability/t4-fp16-scale1024-result.md)).

## Fresh actual GPU preflight

| Item | Observed |
|---|---|
| Original FP16 config SHA-256 | `ae33a46faa77937425ec49d8ed4fc99470aa5030c163aae26ed74e25016cf051` |
| Original BF16 config SHA-256 | `41121b1527d42f7547400384d53293fa04efb2a9d98219f3b65e3ceb0def9a98` |
| Trainer SHA-256 | `9dc2c76dfdb3d7d8d7a555f3efd2b3aeafb96b9b6026f09f655e8672cc704d33` |
| Preflight SHA-256 | `c6e93f39ea4972608ca8ea38cefd30bd2cd3d40f437c27b4e3a310d088d24bb1` |
| Dependency lock SHA-256 | `367a7728eee031655cd58300845eba0e0de2605535fecf9a1406ae9c9eebdcf8` |
| Snapshot | Qwen/Qwen3-4B-Instruct-2507 `cdbee75f17c01a7cc42f958dc650907174af0554`; all 11 declared files size and SHA verified; metadata SHA `3ebb897c8ebefa28c3080ab4d2ad7a835fc62b179beee0fe213ff696ad88e6bd` |
| Actual hardware | NVIDIA T4, SM 7.5, driver 580.178.04, CUDA build 13.0; 15,636,037,632 CUDA-visible total bytes, 15,526,068,224 free; 0 other compute processes; nvidia-smi total 16,106,127,360, free 15,526,264,832 bytes |
| Scratch free | 2,670,392,061,952 bytes |
| Package versions | Python 3.11.17, Torch 2.13.0, bitsandbytes 0.51.0, transformers 5.27.1, accelerate 1.16.0, huggingface-hub 2.8.0, safetensors 0.8.0, setuptools 84.1.0, peft 0.22.0, NumPy 2.4.6 (unpinned by reviewed lock) |
| `pip check` | exit 0; no broken requirements |
| `python -B scripts/t4_fp16_preflight.py --weights-dir <verified public snapshot>` | exit 0; 15/15 PASS: python, pins, torch, bitsandbytes, transformers, accelerate, huggingface-hub, safetensors, setuptools, peft, numpy, hardware, smi, snapshot, disk. Preflight itself is eligibility, not training authorization or numerical evidence. |
| `python -B -m unittest discover -s tests -p 'test_t4_fp16*.py' -q` | exit 0; 56/56 tests passed, 0.506 seconds |

## Observed original-lane execution

One new run only, `production-cycle1-original-001`, original config with existing diagnostics enabled and no loss-scale override. Public model downloaded before setting offline flags, no implicit Hub token, no attached Kaggle inputs, no private datasets. Training command:

```sh
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
python -B -m training.t4_fp16_experiment --execute --acknowledge FREE_T4_SYNTHETIC_ONLY \
  --weights-dir <verified public snapshot> --run-id production-cycle1-original-001 --diagnose-gradients
```

**Exit 1 in 142.891 seconds.** 398/398 model weights loaded. The trainer stopped before the third optimizer update at `RuntimeError: missing or nonfinite unscaled gradient`. It did not skip an update or lower its guard; no third checkpoint, no final eval, no successful final result, no automatic retry.

| Completed update | Input tokens | Loss | Seconds | Tokens/s | Peak allocated bytes | Peak reserved bytes | Free bytes | AMP scale |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8192 | 2.127790136867904 | 23.476089876999993 | 348.9507853701766 | 5524574720 | 5869928448 | 9565962240 | 65536 |
| 2 | 8192 | 2.3413137476453323 | 23.80242644399999 | 344.16659239650767 | 5619470848 | 5895094272 | 9540796416 | 65536 |

Completed-update throughput is only for the synthetic training windows. The aggregate training process wall time includes other work. Losses concern different windows and do not establish improvement. Live peak observed memory stayed below device total; that does not establish a numerical failure cause.

| Gradient window | Loss | Finite | NaN | Inf | Missing params | Zero | Guard |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.127790136867904 | 11796480 | 0 | 0 | 0 | 6782977 | PASS |
| 2 | 2.3413137476453323 | 11796480 | 0 | 0 | 0 | 0 | PASS |
| 3 | 1.4126242253908046 | 10117088 | 1645284 | 34108 | 0 | 0 | FAIL |

Third-window 1,679,392 / 11,796,480 nonfinite elements (14.24%); scaled and unscaled classifications and counts match, zero missing parameters. This reproduces the prior numerical guard failure without proving its cause. Failed-window free memory 9,540,796,416 bytes, peak allocated 5,619,470,848 and reserved 5,895,094,272 bytes. No third optimizer step, no final losses.

| Completed checkpoint | Cursor | Adapter SHA-256 | Verified files |
|---|---:|---|---|
| 1 | 16 | `0861706cd17734d7804f65c1c71d5e182f77f28905dde54dc1b859cb582027ef` | 5/5 |
| 2 | 32 | `cf93f64706d54325cae63b64f090c47dadf9d12deed3ce4af33d854f711c3be3` | 5/5 |

Both adapter hashes match the earlier original-scale pilot and gradient diagnostic exactly. The observed notebook printed fresh gradient record digests and failure record digests; [machine-readable aggregates](training-cycle-1.json) are transcribed from that output, not an independently downloaded raw-file archive. No raw adapter weights or optimizer states were downloaded, transferred, committed, or promoted. Temporary raw-file persistence after stop is unverified.

## Stop decision

The required original three-update pilot did not pass. The separately approved scale probe and 1,024 pilot are historical experimental evidence only; no fresh stage 2, scale change, retry, 1024/2048-token advancement, BF16 refinement, private training, holdout upload, or promotion was started. Private refinement remains separately blocked without precise approval for dataset handling, compatible compute, provenance and independent release evidence. Production remains NO-GO for this training lane. Session stopped, no paid GPU.
