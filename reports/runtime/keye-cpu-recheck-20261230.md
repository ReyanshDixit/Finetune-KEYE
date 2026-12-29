# Pinned CPU gate recheck

I ran the existing CPU-only measurement without changing the workload, token cap, context, thread count, model, or release target, at main `cbae2ba78829692c85abdf833f38b08bcc666db2`:

```sh
python3 -B scripts/benchmark_keye_cpu.py --execute --full --budget-seconds 900 --output /tmp/keye-cpu-recheck-20261230.json
```

The exact pinned `keye-v1-tuned:latest` digest and system SHA matched the benchmark. No other model was loaded at preflight. The first synthetic request failed with `TimeoutError`; the process stopped at 30.490996 seconds, exit 1, as designed. Planned 100, attempted 1, successes 0, errors 1, `complete=false`; p50 and p95 are null because no successful measurement was recorded. The pinned text model remained resident temporarily according to the daemon, so I did not force-unload it or retry a potentially active request. No model output text was saved. Raw diagnostic SHA-256 `5017cd9819a0fdc14599277c8f6fa963dd3804b8669fdfc8841cda6adbbcf871`, 836 bytes, preserved in [local CPU recheck](keye-cpu-recheck-20261230.json).

The earlier five-request CPU diagnostic reported p95 23.19s; see [previous report](keye-live-cpu-preflight.md). The latest recheck neither establishes a latency percentile nor removes the prior performance blocker. I did not bypass the mandatory preflight or lower the 100-request / 5-second gate. The separate compact retrieval paired synthetic benchmark is not this CPU gate. No release evidence or model defaults changed; no spending or adapter promotion.
