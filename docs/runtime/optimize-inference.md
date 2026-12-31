# Optimize-v2 inference audit and candidate export

The existing runtime is Ollama; local `ollama show keye-v1-tuned:latest` reports qwen3, 4.0B parameters, Q4_K_M, num_ctx 2048, not the installed untuned Gemma 4 E4B Q4_K_M (6.6 GB). The separate trained Gemma 4 E2B artifact contains LoRA weights only, trained against the pinned Unsloth BnB 4-bit snapshot in the candidate configuration. An exploratory high-precision merge and checksum-verified split Q4/Q5 export completed; exact source lineage has not been independently re-established. See [PLE resolution](ple-resolution.md). Adapters cannot be applied across E2B and E4B or Gemma/Qwen. The current prompt digest also differs from the requested digest; no prompt edits are made.

The target is Intel macOS, six physical CPU cores, 16 GiB. The current standard chat profile already uses native Ollama streaming and 2048 context, with guarded buffering for identity, structured and retrieval-sensitive replies. No 200 ms first-content-token promise is justified. A transport start event is not TTFT. No CUDA GPU or llama.cpp binary is installed on the verified machine.

## Export (candidate only)

`python3 scripts/optimize_inference.py audit` is read-only. A complete merged snapshot must be external to the checkout, flat, with a manifest covering every file and explicit independently verified source-base equivalence and merge evidence. The manifest is an attestation from that independent merge verifier, not a proof by itself. Never fabricate it for the adapter ZIP. The source-base snapshot manifest digest must point to retained verification evidence. The tool checks the exact adapter, training revision, prompt, file hashes, Gemma architecture and high-precision safetensors headers. It will not load an adapter by itself or requantize an existing Q4 file. Keep model files out of Git.

```sh
python3 scripts/optimize_inference.py export --merged /path/to/verified-merged-checkpoint \
  --llama /path/to/llama.cpp --revision 9bee005774b5366bc7c2c1202785b70b9169ec28 --output /path/to/new-export
```

Only after preflight and independent confirmation of idle memory headroom, add `--execute --confirm-idle`. This runs the upstream converter to BF16 and quantizes each independent Q4_K_M and Q5_K_M output from BF16. It requires a user-provided locally installed, clean pinned llama.cpp build; no dependency install, paid inference or upload is initiated. The process uses a fresh stage, bounded subprocesses, and publishes only both artifacts plus hashes. A bounded GGUF metadata check verifies architecture and declared file types BF16 (32), Q4_K_M (15), Q5_K_M (17), but is not an independent tensor quantization audit or proof of quality; validate metadata and generated responses before use. The converter exports language weights only; image/audio projector handling is separately required.

## CPU serving candidate

The command builder specifies loopback-only, one slot, physical cores, `--ctx-size 2048` (llama.cpp's native spelling, not Ollama's `num_ctx`), GPU layers zero. Tests cover argument generation. Memory mapping remains default until paired tests demonstrate that `--load-mode none` (or older `--no-mmap`) improves latency without swap growth. A 16 GiB machine may regress significantly with two model allocations. Speculation remains disabled; compatible tokenizer/token IDs/chat template and architecture must first be established and actual memory and speed measured. Qwen 0.6B is not a Gemma 4 draft. Current upstream supports `--spec-draft-n-max 5` and `--spec-draft-p-min 0.9`; the latter is a minimum greedy draft probability, not an empirical acceptance ratio. No 2–3x claim.

The isolated warmup function is unit-tested with an injected candidate-server transport and remains unintegrated into the live runtime. The `scripts/optimize_benchmark.py` CLI runs matched cold and warmed isolated loopback CPU server trials on Intel Mac only, using exact exported artifact hashes, process ownership checks, memory and swap guards, a 900-second wall budget, actual terminal SSE token metrics and first nonempty content timing. Run only after the normal server is idle and both artifacts are verified:

```sh
python3 scripts/optimize_benchmark.py --llama /path/to/llama.cpp --export /path/to/new-export --variant Q4_K_M --execute --confirm-idle
```

Repeat with Q5_K_M or separately with `--no-mmap` only when safe; the latter is an experiment, not a default. Compare measured cold and warm rates against the same workload and benchmark the existing serving model separately for a fair baseline. For startup cache experiments, use the candidate server's `/apply-template` to derive the exact common prompt prefix, then `/completion` with `n_predict: 0`, `cache_prompt: true`, and the same slot. Measure actual reused tokens on subsequent requests; a readiness signal or preallocation is not cache reuse. Never bypass the existing guarded streaming API.

## GPU candidate

AWQ and vLLM are conditional, not available on this CPU-only host. The 26,787-record dataset requested for calibration has not been verified in the current intended revision. For a separately validated NVIDIA runtime, first verify actual model architecture support, exactly 128 admitted training-only calibration examples, memory feasibility, licensing and tooling; AutoAWQ compatibility is not guaranteed. vLLM continuous batching, prefix caching and 32 concurrent sequences are candidate parameters, not a hardware-capacity or throughput claim.

Primary upstream references: [llama.cpp conversion](https://github.com/ggml-org/llama.cpp/blob/master/convert_hf_to_gguf.py), [quantization](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md), [server and speculative flags](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

## Gate

The source E2B training run has 2,070 records / 259 optimizer steps; held-out loss 6.966 to 3.055, but only 2/5 matched generation tests passed with both base and tuned. Poll/flow protocol and arithmetic failed. The candidate remains NO-GO. The exploratory split Q4/Q5 files are verified, and Colab Q4 lazy-PLE loading and generation smoke passed without a complete correct answer. GPU AWQ output, valid Mac speed delta, memory-map comparison, speculative acceptance rate, startup cache hit rate, and serving model switch remain unestablished. See the [speed benchmark gate](speed-benchmark.md). Preserve existing rollback/runtime defaults. Run the existing full release suite and matched CPU/quality benchmarks on the actual converted candidate before recommending promotion.
