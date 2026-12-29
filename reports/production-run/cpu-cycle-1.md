# Actual CPU preflights

The existing full benchmark ran against the unchanged pinned text model, serially, on the Intel Mac. Both exit 1 due to the unchanged 5-second latency target. No 100-sample release result was emitted.

| Configuration | Completed | p50 | p95 | elapsed |
|---|---:|---:|---:|---:|
| Runtime auto threads, keepalive 120s | 5/100 | 9838.5 ms | 24141.2 ms | 53.46 s |
| 4 threads, warm keepalive 300s | 5/100 | 7436.7 ms | 23759.3 ms | 51.92 s |

The 4-thread trial reduced median latency but did not meet the gate. Small sequential preflights include load costs and are not paired proof of a general speedup; no runtime defaults changed. The raw anonymized benchmark evidence is in [cpu-cycle-1.json](cpu-cycle-1.json). No further same-configuration CPU run is warranted without a verified intervention.
