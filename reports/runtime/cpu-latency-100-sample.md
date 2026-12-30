# Full CPU measurement — blocked

Starting main: `744c2f45132becd1f96682ec775fcb1b31a8f247`.
I added an explicitly selected `--full --measurement-only` diagnostic mode. It disables only the early latency/projection stop, leaves the original five-sample fail-fast behavior unchanged, and retains model digest, CPU-only checks, bounded request timeouts, request-failure handling and wall-clock stop. Only this mode allows a maximum 1,800-second budget; normal mode stays capped at 900 seconds. The mode reports completion of the measurement, not passage of the release gate.

The Intel Mac was offline on connection attempt. On the Linux fallback, `ollama ps` exited 127 (executable not found), `curl -fsS --max-time 3 http://127.0.0.1:11434/api/tags` exited 7 (connection refused) and the benchmark below exited 1 at profile preflight (`profile_support_ValueError`).

```sh
python3 -B scripts/benchmark_keye_cpu.py --execute --full --measurement-only --num-thread 4 --keep-alive-seconds 300 --budget-seconds 1800 --output /tmp/keye-v3-cpu-100.json
```

| Evidence | Result |
|---|---|
| Planned / measured | 100 / 0 |
| p50, p95, TTFT, median decode rate | Unmeasured |
| Threshold | 5,000 ms, unchanged |
| CPU gate | BLOCKED |
| Last measured partial diagnostic | 5/100, p95 11,820.098 ms; gap 6,820.098 ms; not a complete gate measurement |

[Machine-readable result](cpu-latency-100-sample.json); [prior partial run](continuation-cpu-full.json). Reconnect the original Intel Mac, verify the installed pinned model, and run the exact command with a new private output path. A complete but slow measurement is FAIL, not PASS. No speedup, production certification or model change is claimed.

Focused test command: `python3 -B -m unittest discover -s tests -p test_benchmark_keye_cpu.py -v`, exit 0, 17 tests. The default test stops at five slow samples; the new synthetic test completes 100 slow samples and checks that safety failures and budget expiration still stop execution. Synthetic tests are not latency measurements.
