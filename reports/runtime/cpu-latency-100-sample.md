# Full 100-sample CPU latency measurement

**FAIL** on the unchanged 5,000 ms p95 requirement. The measurement completed successfully; that is not a release pass.

I ran the newly merged opt-in measurement mode once on the original Intel Mac, main `7f5587c840e5641aa207cf3e2c1890285b5a7e6c`. Model `keye-v1-tuned:latest`, digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244`, system SHA-256 `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63`. 4 requested threads, 300-second keep-alive, pinned 2048 context, 64-token output cap, CPU only. Before launch `ollama ps` showed no loaded model. The browser preview was stopped so there were no additional intentional inference requests. All 100 requests observed 2048 context, zero VRAM bytes, and distinct prompt hashes.

```sh
python3 -B scripts/benchmark_keye_cpu.py --execute --full --measurement-only --num-thread 4 --keep-alive-seconds 300 --budget-seconds 1800 --output /tmp/keye-live-close-20261230/cpu-100.json
```

Exit 0, full count recorded, 964.370 seconds including profile preflight. The wall-clock cap was 1,800 seconds. No retries or new hardware/configuration.

| Metric | Observed |
|---|---:|
| Requests measured | 100/100 |
| Errors | 0 |
| p50 total ms | 8,733.475 |
| p95 total ms | 17,181.541 |
| p50 TTFT ms | 704.133 |
| p95 TTFT ms | 1,457.992 |
| Median decode tokens/sec | 6.116 |
| Required p95 ms | 5,000 |
| Gap ms | 12,181.541 |

[Full per-request record](cpu-latency-100-sample.json). The unchanged workload intentionally caps each generation: 60 stop and 40 length terminals, all valid measured responses under the pre-existing benchmark contract, not semantic completion claims. No raw text was saved. The earlier five-sample partial preflight in [continuation-cpu-full.json](continuation-cpu-full.json) was not a complete 100-sample baseline; no speedup is inferred from this comparison.

The CPU gate's measured state is FAIL. The official gate program still rejects promotion because the diagnostic is not written into reviewed evidence; no gate code, thresholds, defaults, model pins, or reviewed evidence changed. The remaining action is an approved reproducible compatible profile or faster hardware followed by a full 100-request run meeting the same 5-second p95. No paid compute or promotion.
