# Optional Gemma standalone Ollama calibration

The supported KeyE native launcher uses the verified split GGUF backbone and BF16 PLE; an Ollama Modelfile is **not** a substitute for that runtime. Native GPU placement stays hardware-gated by llama.cpp auto-fit. For a separately verified complete standalone Gemma model, the read-only calibration tool renders an independent Q4_K_M or Q5_K_M Modelfile using measured placements and the model's exact digest.

Ollama's [running-model API](https://docs.ollama.com/api/ps) reports model identity, quantization, context and allocated VRAM. It does not report the maximum possible layer count, free VRAM, or actual layer-level placement. Do not divide bytes by the number of layers or infer a maximum from one response. With no other model or workload running, use an operator-approved local test daemon, a known VRAM budget and a safety reserve. For each bounded trial, set a candidate layer count, verify actual offloaded layers from the daemon's model-loading log, and collect a read-only snapshot:

```sh
python3 -m scripts.ollama_layer_calibration capture
```

Record only successful observed samples. Each object in the JSON trial array has `requested_layers` (integer), `effective_layers` (integer verified by the runtime log), and `ps` (the actual API response). Preserve the measurement log privately alongside the trial file. One exactly matching model, digest, family, quantization and context must be present. Duplicate trial counts, malformed reports and mismatched profiles fail closed. Failed/partially offloaded trials cannot win. Choose the maximum independently verified tested layer count whose actual allocated VRAM leaves the required reserve. This is the largest **verified tested** placement, not proof of a global theoretical optimum.

Render a profile once the corresponding actual measurements and hardware values exist; for example, the following shell variables are supplied by the local operator, not example benchmark numbers:

```sh
python3 -m scripts.ollama_layer_calibration select \
  --trials "$KEYE_TRIALS" --model "$KEYE_OLLAMA_MODEL" --digest "$KEYE_MODEL_DIGEST" \
  --quantization Q4_K_M --mode chat --vram-budget-mib "$KEYE_VRAM_BUDGET_MIB" \
  --physical-cores "$KEYE_PHYSICAL_CORES" --ram-gib "$KEYE_RAM_GIB" \
  --free-percent "$KEYE_FREE_PERCENT" > Modelfile.q4
```

Use Q5_K_M, distinct Q5 trial evidence and the exact Q5 model digest to render `Modelfile.q5`. Use agent mode for 65,536 tokens, only after measuring that exact context; chat mode requests 32,768. The tool renders the measured `num_gpu`, half the physical core count (minimum one), and `num_ctx`; the output also instructs using `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` in the separately launched daemon. No paid call, model download, process restart or model loading is performed by this utility. Do not run it against a shared/active service. The real monitored Mac setup remains unqualified for these wider contexts; use the native baseline until measured.

Offline verification: `python3 -m unittest discover -s tests -p test_ollama_layer_calibration.py -v`. The test mocks the HTTP API and verifies strict observed placement selection, not live VRAM or runtime speed.
