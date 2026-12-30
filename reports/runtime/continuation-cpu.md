# CPU latency continuation

**BLOCKED: 11,820.098 ms p95, 6,820.098 ms above the unchanged 5,000 ms gate.** The full harness stopped at 5/100. No release evidence or defaults changed.

Pinned local model digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244`, identical serialized system prompt SHA-256 `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63` at each point; each request used the existing 64-output-token cap. Host: Intel Mac, Ollama 0.40.26, six physical and twelve logical cores. Only synthetic workload and answer hashes retained. Cache hit rate is not observable in the provider response; warm model residency is not a prefix-cache counter.

| Requested profile (one axis from 4-thread baseline) | Samples | p50 ms | p95 ms | TTFT p95 ms | median decode tok/s | median prefill ms | median decode ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Current default, auto threads | 5/5 | 8174.027 | 24893.377 | 16649.858 | 7.744 | 467.989 | 7543.502 |
| threads_4 | 5/5 | 5805.238 | 24682.755 | 15586.115 | 8.442 | 573.664 | 5212.144 |
| threads_2 | 5/5 | 12633.525 | 31896.332 | 17271.433 | 4.711 | 1218.160 | 11514.030 |
| threads_6 | 5/5 | 7605.796 | 17415.854 | 10741.912 | 8.892 | 440.198 | 6673.849 |
| threads_8 | 5/5 | 10289.505 | 18352.543 | 10374.487 | 5.812 | 573.296 | 7977.818 |
| context_1024 | 5/5 | 8903.163 | 31292.041 | 20320.113 | 5.686 | 666.644 | 8217.985 |
| context_4096 | 5/5 | 8861.551 | 24956.549 | 14113.409 | 5.658 | 722.414 | 8113.286 |
| batch_64 | 5/5 | 10721.761 | 25920.443 | 14560.498 | 5.634 | 754.412 | 9935.053 |
| batch_128 | 5/5 | 8177.361 | 24495.801 | 13866.983 | 5.987 | 707.829 | 7447.936 |
| batch_512 | 5/5 | 8012.220 | 24399.001 | 12810.327 | 6.013 | 817.880 | 7317.815 |
| keep_alive_300s | 5/5 | 7815.913 | 12341.503 | 821.518 | 5.540 | 684.218 | 7155.199 |
| Full attempt, selected 4 threads / 300s keep-alive | 5/100 | 7446.003 | 11820.098 | 904.990 | 6.249 | 657.207 | 6767.661 |

Physical cores = six, so threads_6 covers both requested six and physical_cores. Baseline context 2048 and the requested length variants 1024/4096 are measured; 1024/4096 are diagnostic only. KV f16/q8_0 and flash on/off: BLOCKED, recognized daemon-only variables; no verified per-request field, no isolated daemon or owner-approved service restart. Prefix is identical but prefix-cache hit rate is BLOCKED because the API has no verified reuse counter. No change to the running daemon or current defaults.

Best complete sweep point: 4 threads, 2048 context, 300-second keep-alive (p95 12,341.503 ms); the selected 100-attempt had p95 11,820.098 ms and exited 1, as intended by the existing fail-fast preflight. No additional 95 samples were run. Cold/warm differences affect timing; no causal speedup claimed.

## Commands and exit codes

- `python3 -B scripts/benchmark_keye_cpu.py --execute --runtime-auto-thread --budget-seconds 120 --output /tmp/keye-continuation-20261230/cpu-default.json`: 0.
- Existing `run_profile_sweep(660, sink)` with explicit thread point definitions below: 0, 50/50; 549.807 s.
- `python3 -B scripts/benchmark_keye_cpu.py --execute --full --num-thread 4 --keep-alive-seconds 300 --budget-seconds 90 --output /tmp/keye-continuation-20261230/cpu-full.json`: 1 (five-sample target preflight).

```python
import importlib.util
spec = importlib.util.spec_from_file_location("bench", "scripts/benchmark_keye_cpu.py")
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)

def points(cores):
    original = b.OPTIONS
    return ([("threads_4", dict(original), "120s")]
        + [(f"threads_{n}", {**original, "num_thread": n}, "120s")
           for n in dict.fromkeys((2, 6, cores, cores + 2)) if n != 4]
        + [(f"context_{n}", {**original, "num_ctx": n}, "120s") for n in (1024, 4096)]
        + [(f"batch_{n}", {**original, "num_batch": n}, "120s") for n in (64, 128, 512)]
        + [("keep_alive_300s", dict(original), "300s")])
b.profile_points = points
with open("/tmp/keye-continuation-20261230/cpu-sweep.json", "x") as sink:
    result = b.run_profile_sweep(660, sink)
```

The script module `b` was loaded from `scripts/benchmark_keye_cpu.py` via importlib, with no source edit. Raw [default](continuation-cpu-default.json), [sweep](continuation-cpu-sweep.json), [full](continuation-cpu-full.json). To close: use verified compatible faster hardware/configuration, run the unchanged full 100-case benchmark and meet the existing target. Rollback is a report-only revert.
