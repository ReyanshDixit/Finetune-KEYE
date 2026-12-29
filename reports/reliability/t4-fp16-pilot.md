# Free T4 FP16 synthetic pilot: observed run

**Decision: FAILED (partial execution); EXPERIMENT_ONLY / NON_PROMOTABLE.** The production BF16 refinement remains blocked. Successful optimizer windows are not evidence of release quality.

## Environment and preconditions

- Private Kaggle draft notebook (no inputs attached), free T4 x2 allocation; only numeric index 0 exposed to Python. Session was stopped after the failed experiment. Kaggle displayed 00:19 of 30 hours used at stop; no purchase or paid compute.
- Python 3.11.17 isolated via uv, Torch 2.13.0 (CUDA 13.0), bitsandbytes 0.51.0, transformers 5.27.1, peft 0.22.0, accelerate 1.16.0, huggingface-hub 2.8.0, safetensors 0.8.0, setuptools 84.1.0. NumPy 2.4.6 (not pinned by the reviewed lock). pip check exit 0.
- NVIDIA T4 SM 7.5; driver 580.178.04; CUDA device total 15,636,037,632 bytes, initial free 15,526,068,224 bytes; nvidia-smi initial 15,526,264,832 free / 16,106,127,360 total bytes. Preflight 15/15 PASS. Scratch filesystem had 2,670,393,606,144 free bytes. Setup recovered from the 19.5 GiB working-directory limit and system Python ensurepip failure using scratch space and uv.
- Pinned public Qwen/Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`; all 11 public snapshot objects passed size and SHA checks. Experiment config SHA-256 `ae33a46faa77937425ec49d8ed4fc99470aa5030c163aae26ed74e25016cf051`. Original BF16 config SHA-256 `41121b1527d42f7547400384d53293fa04efb2a9d98219f3b65e3ceb0def9a98`.
- Synthetic fixture 48 train / 4 eval, full 512-token examples, 16 microbatches per update, FP16 compute / FP32 trainable LoRA. Actual public overlap: 230 prompts, zero exact matches, max TF-IDF cosine 0.16492755060206174 below 0.90. Raw train/eval exact overlap 0 (max 0.10936375200809435); padded exact overlap 0 (max 0.000006965872835192059). Private overlap **UNVERIFIED**; no private dataset or review workbook uploaded.

## Execution history

| Run | Exact source commit | Result | Completed optimizer updates |
|---|---|---|---:|
| kaggle-t4-001 | `67b451d6f14210b0df4d5ed64c674ffed0b09b1a` | Exit 1: model loaded 398/398 weights, automatic rotary Hub kernel version 2 unavailable offline | 0 |
| kaggle-t4-002 | `bfaeefd354a31055acc73902b2c60b5a2df188bf` | Exit 1: missing or nonfinite unscaled gradient at third effective update | 2 |

The second run used the kernel fix from [PR #125](https://github.com/ReyanshDixit/Finetune-KEYE/pull/125), now merged at `297c920761c0d45e6068d250a1c2896355f83f5f`. The exact runner SHA-256 in both checkpoint manifests is `4ef929f917413b76945e5dd31dd04321b18624e9792b59c007a5489e3c09022e`. The retry ran 22 focused tests on Kaggle before execution; all passed. The kernel failure did not recur. The gradient check rejected the third optimizer window and did not produce a third checkpoint or a final result; no automatic retry of the numeric failure was attempted.

Command for the observed retry (verified public weights on local scratch, exact source checkout; not a request to repeat):

```bash
export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -B -m training.t4_fp16_experiment --execute --acknowledge FREE_T4_SYNTHETIC_ONLY --weights-dir "$VERIFIED_SNAPSHOT" --run-id kaggle-t4-002
```

## Completed-window measurements

Raw measurements from checkpoint.json; no final evaluation or full-run performance result.

| Update | Cursor | Input tokens | Loss | Seconds | Tokens/s | Peak allocated bytes | Peak reserved bytes | Free bytes | AMP scale before / after |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 16 | 8192 | 2.127790136867904 | 22.89634238099984 | 357.7864037706738 | 5524574720 | 5869928448 | 9565962240 | 65536 / 65536 |
| 2 | 32 | 8192 | 2.3413137476453323 | 23.10584856399987 | 354.5422699932158 | 5619470848 | 5895094272 | 9540796416 | 65536 / 65536 |

The completed windows consumed 16,384 input tokens. The observed free memory at these checkpoints was above the 1 GiB floor, but memory or loss on the failed window is not reported. Baseline synthetic per-item losses were 4.091025352478027, 0.000009854493328020908, 14.368403434753418, and 13.43454647064209. The two training window losses refer to different examples and cannot establish improvement. Final eval, paired loss delta, actual paused/resumed equivalence and total training wall time are **UNVERIFIED**.

## Audit of partial checkpoint artifacts

Each checkpoint's five declared files was independently hashed in the live notebook and matched its manifest: adapter/EXPERIMENT_ONLY.json, adapter/README.md, adapter/adapter_config.json, adapter/adapter_model.safetensors, state.pt. Both were expressly non-promotable.

| Checkpoint | Updates | Adapter SHA-256 | state.pt SHA-256 | File hash matches |
|---|---:|---|---|---|
| 1 | 1 | `0861706cd17734d7804f65c1c71d5e182f77f28905dde54dc1b859cb582027ef` | `4ff8a5ebfcc361ded5e7fb1a58c8fa2adeb95bd738538d28f910696c525a2882` | 5/5 |
| 2 | 2 | `cf93f64706d54325cae63b64f090c47dadf9d12deed3ce4af33d854f711c3be3` | `4033abe30b0ef47b7ffb10b954bb726ab355f6adb0fdf9578a6c12010d5b8f1e` | 5/5 |

Only synthetic checkpoint metadata and failure records were copied to the notebook's working output before session stop; no adapter weights, optimizer state or private data were committed, published or promoted. The notebook draft contains observed output, but persistence of temporary working files after the session stop is not established. The failure record states exactly `missing or nonfinite unscaled gradient`: it does not distinguish missing gradients from nonfinite gradients, and does not establish the root cause. Do not attribute this to memory or the particular scale without evidence.

## Next decision

The present single-T4 FP16 configuration did not complete its three-window acceptance condition. Do not resume the failed run, relax the gate, change the original BF16 lane, or proceed to 1024/2048 or real-data training on this evidence. A new independently reviewed diagnostic plan can isolate gradient failure and explicitly evaluate a different scaler initialization on synthetic data without changing the release thresholds. Independent human review, live quality evaluation and a compatible production training path still remain required. No production adapter was replaced.
