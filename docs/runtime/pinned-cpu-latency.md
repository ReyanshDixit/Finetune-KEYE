# Pinned local CPU latency measurement

I use a separate loopback-only diagnostic to measure the existing KEYE V1 Ollama export, without rewriting historical release reports. The workload contains 100 distinct synthetic prompts. It is not a semantic or security evaluation.

```bash
python3 -B scripts/benchmark_keye_cpu.py
python3 -B scripts/benchmark_keye_cpu.py --execute --output /tmp/keye-cpu-preflight.json
python3 -B scripts/benchmark_keye_cpu.py --execute --full --output /tmp/keye-cpu-100.json
```

The default runs no requests. Execution requires the exact existing tag/digest on the local Ollama daemon. Every request uses a new synthetic message, 64 generated tokens maximum, explicit CPU-only placement, four threads, fixed seed, and a fresh history. No response text is persisted. The report includes per-request wall time, time to first text, provider timing, token count, warm/cold state and CPU placement. Ollama may internally reuse shared prompt prefixes; this is not a cold-cache benchmark. Do not compare it to unrelated hosts as if their results were interchangeable.

The full run starts with five requests and stops if preflight p95 exceeds the existing 5 s latency target or projected execution exceeds the 15-minute cap. A partial preflight, failed request, or budget stop is not a 100-sample release result. Outputs must be outside the repository, never overwritten. Do not start a different local model concurrently; a different active model, missing digest, or unverified CPU placement fails closed. This report is a diagnostic and is not written to reports/benchmark.json or any promotion evidence. A genuine 100-sample result still requires review before any gate decision.
