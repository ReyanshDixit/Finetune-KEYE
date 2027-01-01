# Hardware-gated native inference tuning

KeyE currently runs the exact pinned `llama-server` revision `9bee005774b5366bc7c2c1202785b70b9169ec28` with the private full Q4_K_M/Q5_K_M backbone and verified BF16 PLE shard. Its existing Intel Mac build disables Metal, runs one CPU slot and uses 2,048 context tokens and all physical cores. Historical Ollama experiments are separate; applying an Ollama Modelfile to the split candidate could omit the required PLE and silently substitute an unrelated model. The native launcher remains the supported KeyE entry point. No training code, weights, model digest, trusted prompt, fallback, or release gate changes are involved.

## Opt-in profiles

```sh
./run.sh start --profile full-q4 --tuning compact
./run.sh start --profile full-q5 --tuning chat
./run.sh start --profile full-q4 --tuning agent
```

`KEYE_NATIVE_TUNING=baseline|compact|chat|agent` is the equivalent environment option. The explicit launcher flag overrides it. Keep `baseline` (the default) for the previously qualified 16 GiB Intel Mac; `compact` is an opt-in paired test candidate for that host, not a promised upgrade. Long-context profiles are opt-in and rejected on inadequate memory rather than silently shrinking the context or replacing the model.

| Profile | Native context | Decode threads | GPU placement | KV and attention |
|---|---:|---|---|---|
| baseline | 2,048 | physical cores | 0 | original server defaults |
| compact | 2,048 | floor(physical cores / 2), minimum 1 | 0 | q8_0 K/V and Flash Attention on |
| chat | 32,768 | floor(physical cores / 2), minimum 1 | native VRAM auto-fit | q8_0 K/V and Flash Attention on |
| agent | 65,536 | floor(physical cores / 2), minimum 1 | native VRAM auto-fit | q8_0 K/V and Flash Attention on |

The active native flags are explicit; `--n-gpu-layers auto --fit on --fit-target 1024` delegates GPU-layer placement to the pinned server's own allocator, with 1 GiB device reserve. The context is pinned and `--fit-ctx` requests the selected minimum. Actual effective `n_ctx` must match `/props`; otherwise startup aborts. On a CPU-only build auto-fit does not create a GPU. The host remains macOS-only until a separate memory guard is qualified. Existing startup/free-memory/swap guard and runtime watcher remain active; new conservative admission requires total RAM >=24 GiB and estimated headroom >=12 GiB for chat, or >=32 GiB and >=16 GiB respectively for agent. The admission estimates are safety floors, not measured per-model capacity guarantees, and current CPU-only builds or incompatible attention kernels may fail safely rather than accelerate. The pinned build's `--help` is checked before launch.

Native context allocation is not an unbounded API context expansion: the external chat request cap stays 32 KiB, fixed 24-history-message retention and retrieval budgets remain bounded, native wire/output/deadline guards are unchanged, and the existing tokenizer/usage checks use the actual negotiated context. The 32K/64K profiles are available for future bounded workloads; they do not claim 64K user input or longer than the 512-token generation cap today.

## Optional standalone Ollama configuration

For a **separately verified, complete standalone GGUF** or already installed compatible Ollama tag only, render the Modelfile from the observed physical cores, measured fitting GPU-layer count and RAM snapshot:

```sh
python3 scripts/render_tuned_modelfile.py --base compatible-local-tag \
  --physical-cores 12 --gpu-layers 20 --ram-gib 64 --free-percent 80 --mode chat > Modelfile
```

This command renders text without downloading, creating or loading anything. The values above are illustrative inputs, not recommendations or measurements. The native runtime auto-fit determines layer placement on supported GPUs; use [read-only Ollama calibration](ollama-layer-calibration.md) to select the maximum verified tested placement from actual `/api/ps` observations and confirmed layer counts. `--gpu-layers 0` for CPU. The generated `PARAMETER num_gpu`, `num_thread`, `num_ctx` must be accepted by the installed Ollama version. Verify actual residency/context with `ollama ps`, memory and runtime logs. In a distinct manually configured loopback Ollama daemon, use `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0`; these daemon-wide settings are emitted to stderr, not embedded inaccurately in the Modelfile. Do not install or restart an existing daemon automatically. Do not point this configuration at KeyE's split private backbone.

## Optional same-family MTP drafter

The upstream [Gemma 4 E2B assistant GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/blob/64ef033dc9f85a88f88e70cceb0a7457366bea64/mtp-gemma-4-E2B-it-BF16.gguf) is available (170,194,016 bytes, SHA-256 `48a801d2ea0ff2c1cd6617f26c06a9bd7c876e90168a6d4494cdbbcd7e5963fb`). This is a target-dependent MTP helper, not a standalone fallback or a new trained KeyE. The owner can supply the exact public artifact at an absolute, owner-controlled path outside Git. No automatic download, upload or weight modification occurs.

```sh
KEYE_GEMMA_MTP_DRAFT=/absolute/path/to/mtp-gemma-4-E2B-it-BF16.gguf \
  ./run.sh start --profile full-q4 --tuning chat
```

This opt-in requires an explicit tuned full candidate, a matching digest and additional memory admission (at least 24 GiB total and 14 GiB estimated headroom; 18 GiB headroom for agent) and uses `--model-draft`, `--spec-type draft-mtp`, `--spec-draft-n-max 3`. CPU-only placement in compact, native automatic placement for chat/agent. It must report speculative decoding enabled via `/props`; startup failures do not retry with a different model or imply compatibility. Compatibility, acceptance rate, speed and quality with the fine-tuned split PLE runtime are not live-verified; keep this disabled until matched testing succeeds. The upstream assistant has the same family but its dependencies on target hidden state/cache mean availability is not compatibility proof. A different model family is not a compatible draft.

## Paired benchmark and evidence

Run only on the idle qualified macOS machine with the existing launcher configuration, exact native binary, private weights and PLE. No training, online/GPU CI or model download is used. The script refuses if a native or Ollama process is present; it will not terminate existing processes. It sequentially starts owned authenticated loopback servers, inspects exact candidate artifacts and native effective context, uses matched fixed synthetic prompts, deterministic settings and no prompt-cache reuse, reads bounded native SSE and records actual terminal `timings.predicted_n` and `predicted_per_second`, reply hashes, context, threads, platform and median paired rate. It closes each process before starting the next and has a 900-second wall budget. Three fixed prompts per variant make it a diagnostic, not a statistical/semantic release gate. Output equality is not proof of correctness. For actual 50-request promotion metrics retain the existing separate release gate; user-facing TTFT and web retrieval overhead are not measured by this benchmark.

```sh
python3 scripts/benchmark_native_tuning.py --profile full-q4 --tuning compact --execute --confirm-idle
python3 scripts/benchmark_native_tuning.py --profile full-q5 --tuning compact --execute --confirm-idle
```

Use `--tuning chat` or `--tuning agent` only on qualifying hardware. Add `--draft /absolute/path/to/mtp-gemma-4-E2B-it-BF16.gguf` only for a separate candidate comparison. Store reports outside Git and compare the exact same hardware, workloads and model variant. The baseline-first order can warm the OS file cache before the tuned run; repeat with `--reverse` and compare both orders. A 20-second read-idle timeout and 100-second per-query deadline remain enforced by the native connection guard; these are not speed metrics. `median_decode_change_percent` is calculated only from measured matched samples. On errors no fabricated result is emitted.

| Variant | Goal (not a benchmark result) | Baseline measured | Tuned measured | Delta |
|---|---|---|---|---|
| Q4_K_M | 40–48 tok/s, speed-first | unavailable | unavailable | unmeasured |
| Q5_K_M | 35–42 tok/s, fidelity-first | unavailable | unavailable | unmeasured |

Those ranges are requested target figures, not a hardware-independent expected performance or speed claim. Q4 is smaller and often reduces memory bandwidth; Q5 retains more weight precision and may improve fidelity while requiring more memory. KV quantization and Flash Attention can lower memory pressure but are backend/model dependent and may reduce precision; halving physical threads may worsen CPU throughput. Wider context increases cache/pre-fill costs. Speculation may add computational overhead or change output fidelity. The older pilot's 10.51 tok/s approximate native rate is historical different-model evidence, not a valid baseline. The real full-model before/after numbers remain **BLOCKED**: the Mac was offline and the private model and pinned native server were unavailable on the cloud computer. The script was verified to reject a Linux run, and offline fixture metrics are not live measurements. No speed improvement is asserted until the actual paired run completes.

Primary references: [pinned llama.cpp server options and metrics](https://github.com/ggml-org/llama.cpp/blob/9bee005774b5366bc7c2c1202785b70b9169ec28/tools/server/README.md), [Ollama local FAQ](https://docs.ollama.com/faq), [Gemma 4 assistant model source](https://huggingface.co/google/gemma-4-E2B-it-assistant).
