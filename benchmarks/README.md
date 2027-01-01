# Reproducible KeyE benchmark suite

The benchmark has two deliberately separate evidence modes. `fixture` executes streaming parsing, seeded workloads, statistics, report generation, bounded concurrent admission and the comparison gate without downloading models, contacting a network, GPU hardware or installing packages. Its token and latency values are simulated fixture inputs, and its throughput measures the fixture harness only. **It cannot establish model performance.** `live` starts the exact private fine-tuned Q4_K_M/Q5_K_M backbones with the verified shared PLE and pinned llama.cpp executable. It never changes training or model artifacts. Actual full-model measurements remain unavailable until the qualified Mac and private artifacts are accessible.

## Offline smoke and CI

From the repository root, run:

```sh
python3 -m benchmarks run --mode fixture --output /tmp/keye-bench-fixture
python3 -m benchmarks compare /tmp/keye-bench-fixture/report.json /tmp/keye-bench-fixture/report.json
python3 -m unittest discover -s tests -p 'test_benchmark_suite.py' -v
```

Choose a fresh output directory on reruns; existing benchmark reports are never overwritten. The sample fixture response contains simulated prefill 100 TPS, decode 20 TPS, TTFT 25 ms and E2E 75 ms. Those constants verify the parser/report pipeline, **not** KeyE's inference quality or speed. Throughput in fixture mode is not comparable across runs.

## Real measurements (qualified local Mac only)

Prepare the existing private launcher configuration and exact artifacts documented in the repository README. Both profile paths must be available; use the per-profile `KEYE_GEMMA_FULL_Q4` and `KEYE_GEMMA_FULL_Q5` environment paths or configuration file instead of a generic `KEYE_GEMMA_BACKBONE` override. Stop your existing model workloads yourself and ensure adequate memory headroom; the harness refuses to run when a native or Ollama process is resident and never kills an unrelated process. Do not run it in parallel with a live chat, another benchmark, or a second model server.

```sh
python3 -m benchmarks run --mode live --execute --confirm-idle \
  --tuning baseline --output "$HOME/keye-benchmark-baseline"
python3 -m benchmarks run --mode live --execute --confirm-idle \
  --tuning compact --output "$HOME/keye-benchmark-candidate"
python3 -m benchmarks compare "$HOME/keye-benchmark-baseline/report.json" \
  "$HOME/keye-benchmark-candidate/report.json"
```

`--tuning` matches the existing native launcher (`baseline`, `compact`, `chat`, `agent`). The 32K and 64K variants remain hardware-gated. Fixture and live reports record the selected profile; the same synthetic workload fits the common 2K budget so allocations outside that window are not proof of 32K/64K prompt handling. `--profiles full-q4 full-q5` is the default. `--config /absolute/private/launcher.json`, `--seed 42`, `--repeats 5` (5–10 allowed), `--warmups 2` (1–3), `--tokens 64` (32/64/96/128), and `--concurrency 2 4` (unique integers 1–4) are explicit options. One exact model runs at a time, with bounded 100-second requests and a 900-second overall budget. Failure/timeout is recorded as blocked rather than silently substituting a model. Model files and inference credentials remain outside Git. The native benchmark does not request a drafter; compare that optional experimental path with the existing separate native-tuning diagnostic if desired.

The benchmark records the native binary digest, model digests, pinned PLE digest, repository revision and dirty status, system/CPU/RAM information, context allocation, decoder threads, workload digest and sample seeds. Warmups are excluded from normal latency/throughput percentiles. The seeded schedule repeats each of three fixed synthetic prompts at least five times, shuffling their order independently per repeat. Warmups and prompt-cache setting are identical across profiles; model sampling is deterministic (`temperature=0`, per-repeat seed). Neither cache warmth nor OS scheduling is fully controlled. For an additional order-effect check, run candidate before baseline in fresh output directories and compare consistency. This is an inference diagnostic, not a semantic-quality or production release gate.

## Metrics and boundaries

- **Prefill and decode TPS:** actual native SSE terminal `timings.prompt_n`, `timings.prompt_per_second`, `timings.predicted_n`, `timings.predicted_per_second`. Empty output, missing/malformed timing, invalid token counts, deadline exhaustion or wire overflow fails closed. No character-count estimate.
- **TTFT:** monotonic elapsed milliseconds from the start of the admitted native request, including template application and tokenization, until the first nonempty streamed content. **E2E:** same start until complete terminal stream. These exclude model startup, routing/RAG, browser/UI, network-provider latency and queued time before the benchmark worker starts. Both report nearest-rank p50/p95/p99 over completed sequential samples. For small samples p95/p99 may equal the maximum; larger samples are needed for release-level tails.
- **Concurrent throughput:** each concurrency level runs five or more bounded waves. Worker barrier launches up to four attempted requests through the existing single-slot nonblocking admission lock. Busy results are counted separately, not queued/retried or allowed to bypass the guard. Successful requests per wall second and successful decoded tokens per wall second are measured across waves, including thread scheduling. The report includes attempted, completed, busy and errors.
- **Peak RSS:** sampled native-process resident bytes at approximately 100 ms intervals after startup readiness; this is an observed inference-phase maximum, not OS high-water mark or unified-memory attribution. Missing samples produce `null` with a reason. **VRAM:** unavailable explicitly on the qualified macOS runtime; no attribution is inferred from RSS, GPU-layer arguments, or a model-size estimate. Ollama `/api/ps` residency fields do not expose an exact loaded layer count or free VRAM; on eligible native platforms the existing pinned server handles VRAM auto-fit.
- **Regression gate:** compare only complete reports with the same evidence mode, hardware, workload, native artifact digests, model profiles, and exact sequential prompt digests. Live comparison also requires clean repository revision evidence. Recompute percentiles from raw samples and reject inconsistent stored summaries. Each selected profile's candidate p95 TTFT must be at most 110% of its baseline p95. `--max-regression-percent` can only tighten the default 10% budget. A regression returns exit 1; mismatched/incomplete reports or unavailable measurements return exit 2. Fixture comparison is never live qualification.

## Outputs

- `report.json`: machine-readable report metadata, raw samples, summary, concurrency, memory availability, blocked reason.
- `samples.csv`: one row per warmup, sequential sample and concurrent attempt, including hashes, seed, status, measured token counts and latency fields.
- `report.md`: human-readable evidence-labelled metric and concurrent throughput tables.

Live report output stays local; share only verified reports deliberately. No private prompts or raw response content are saved, only public synthetic workload metadata and SHA-256 digests. The command exits nonzero if a run is blocked or fails. The measured report can be compared only once both real runs complete. No GPU or live network tests run in CI.
