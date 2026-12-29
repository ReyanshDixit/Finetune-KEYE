# CPU profile investigation

This is a measured CPU profile; the release gate status is reported as-is and no threshold was changed.

## Baseline lock

I locked main at `3f921263f7474b6f5679d4031cb3145fa9a97194` before changing the code. `git switch main && git pull --ff-only && git rev-parse HEAD` exited 0; the local node_modules symlink was not tracked or included. [PR #127](https://github.com/ReyanshDixit/Finetune-KEYE/pull/127) is merged. The harness is `scripts/benchmark_keye_cpu.py`, with 100 distinct synthetic prompts, 64-token cap, 5-sample preflight, a loopback-only Ollama endpoint at 127.0.0.1:11434, and unchanged 5-second p95 target.

```text
ollama version is 0.40.26
NAME                    ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL
keye-v1-tuned:latest    c4b1e02e0136    2.9 GB    100% CPU     2048       llamacpp    4 minutes from now
Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz
Physical cores: 6
Logical cores: 12
RAM: 17179869184 bytes
```

Pinned digest: `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244`. GGUF SHA-256 pinned in `api/keye_chat.py`: `c8bde83fc841d77fb08ee4a6f51fb184e1bb61bd08287359a370fa4ca2111d9d`. The verified launcher checks the full local blob at startup; the 2,497,286,432-byte blob file exists. Effective system prompt SHA-256 independently recalculated: `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63`. No model or release evidence was changed.

Prior measured baseline ([five-case preflight](keye-live-cpu-preflight.md)): p50 6383.9495 ms; p95 23191.3843 ms; 48.1198 seconds total; 5/5 transport successes; two length-capped responses; stopped on target/budget. [Subsequent recheck](keye-cpu-recheck-20261230.md): one timeout, zero successes, no valid percentile. These are not release measurements. `src/release_gate.py` requires at least 100 runs and finite positive p95 <= 5000 ms; the gate starts BLOCKED.

Scope: one PR, local inference only, zero paid compute, one model stream at a time, 20-minute wall-clock limit; at most five observations per point and one full harness attempt. No new dependencies or daemon-wide changes.

## Fresh five-sample baseline and decomposition

The historical harness uses explicit 4 threads, 2048 context, 64 output tokens, CPU-only, temperature 0, seed 42 and 120-second keep-alive. This is the gate-harness baseline, not a claim that the interactive launcher specifies four threads (it leaves threads automatic). I preserved its settings for comparison. All five requests succeeded at transport level, two stopped at the length limit and three finished normally. Empirical p50 8119.6 ms, p95 22994.9 ms, TTFT p95 12977.5 ms. For the maximum sample (nearest-rank p95), load took 5335.2 ms (23.20%), prefill 7620.1 ms (33.14%), decode 10016.7 ms (43.56%), and the residual ~23 ms (~0.10%) comprises provider/transport overhead and rounding. Warm requests spent 83–94% of total time decoding. Median decode was 6.39 tokens/s. Model residency and short prefill are not direct evidence of prefix cache reuse; the provider does not expose a reuse counter, so cache hit rate is unverified.

## CPU sweep

All ten points used exactly the same five distinct synthetic workload prompts, one request at a time, same model/system/seed/temperature/64-output cap and one changed axis. No daemon-wide config changes. Samples per point: 5; total 50/50 successful transport requests, 508.2 seconds. Results are observational and small-sample, not enough for a release claim. Text output lengths and finish reasons can vary between options even with a fixed seed. Per-point p95 is the maximum of five measurements, including any runner reload; it is not a stable long-run p95. The in-flight sweep used the initial instrumented harness; subsequent loopback pin/redirect hardening does not retroactively apply to previous measurements.

| Configuration | completed | p50 ms | p95 ms | TTFT p95 ms | Median decode tok/s | first load ms |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 5/5 | 8119.6 | 22994.9 | 12977.5 | 6.39 | 5335.2 |
| threads_6 | 5/5 | 9896.9 | 21439.4 | 12039.2 | 6.76 | 5202.3 |
| threads_8 | 5/5 | 4645.4 | 22069.4 | 12211.0 | 6.79 | 5159.0 |
| threads_5 | 5/5 | 4950.2 | 21222.4 | 11419.5 | 6.53 | 4827.5 |
| context_1024 | 5/5 | 8752.9 | 23911.6 | 12474.9 | 5.52 | 5058.6 |
| context_4096 | 5/5 | 7318.0 | 29256.2 | 17904.4 | 6.45 | 9398.3 |
| batch_64 | 5/5 | 8619.0 | 24318.6 | 13803.5 | 6.12 | 4867.5 |
| batch_128 | 5/5 | 8798.7 | 21382.8 | 12436.0 | 6.23 | 4827.4 |
| batch_512 | 5/5 | 7738.8 | 24192.7 | 13277.6 | 6.30 | 5351.6 |
| keep_alive_300s | 5/5 | 9838.4 | 10916.2 | 863.0 | 6.77 | 1.4 |

All points miss the unchanged p95 target. The 300-second keep-alive profile has the lowest observed p95, but its first request did not incur the cold reload experienced by other points. Its p50 is worse than the baseline. The best cold-reload comparable eligible point was five threads, not a proven causal speedup (output lengths and thermal conditions differ). Do not combine unmeasured settings. Context 1024/4096 are excluded from live profiles because the pinned runtime context is 2048. The preferred experimental profile is exactly four threads, no explicit batch, 300-second keep-alive, 2048 context; it is not enabled and is not approved for production.

| Blocked axes | Reason |
|---|---|
| KV f16/q8_0/q4_0 | Daemon-level setting in installed Ollama; no verified safe per-request control or authorized isolated daemon. |
| Flash attention on/off | Daemon-wide option, not present as verified per-request axis. |
| Prefix-cache toggle/hit-rate | Static prompt is byte-stable; Ollama response metrics do not expose a reusable-prefix counter. Warm residency/pre-fill speed is not proof of hits. |

## Bounded public search

I added an opt-in, default-off 1.4-second foreground deadline and at most two global daemon workers with no pending queue. Existing intent routing avoids greetings and local algorithms, and searches current facts/officeholders, time-sensitive questions and explicitly public web requests. No private inference of arbitrary unknown names. A stalled DNS/header call may occupy a worker until the OS returns; it cannot exceed the foreground wait or spawn a backlog. A deadline miss reports that current facts could not be verified; no invented source or untrusted output. The default search is unchanged to avoid degrading existing verified 3–4 second multi-hop lookups. Only safe stable educational queries reuse a normalized query/provider/language TTL (600s), freshness and role lookups bypass cache; invalid/late cache results and encoded/multilingual private inputs are screened. The existing source membership and SSE tool/status contract remain unchanged.

Actual loopback-only synthetic paired measurement, [raw JSON](search-latency.json), 15 fixtures, 11 triggered (73.33% of scripted mix, not traffic). No live third-party provider result is claimed.

| Fixture group | count | baseline p50 ms | baseline p95 ms | fast p50 ms | fast p95 ms |
|---|---:|---:|---:|---:|---:|
| All triggered (different provider counts in race cases) | 11 | 29.483 | 1660.457 | 148.266 | 1402.245 |
| Same single-provider delay (comparable) | 8 | 35.365 | 1660.457 | 33.184 | 1402.245 |
| Successful fast search, not paired | 6 | n/a | n/a | 91.494 | 150.749 |

Three slow single-provider fixtures intentionally timed out, two returned no result, and three invalid-first race fixtures accepted only the second valid result. The reduced tail is a deadline/availability tradeoff, not an apples-to-apples provider acceleration. This does not prove production search timings. See [fast search](../../docs/runtime/fast-public-search.md) and [future alternate decoder design](../../docs/runtime/cpu-decode-accelerator.md).


## Mandatory 100-sample attempt

Selected measured profile: four threads, 2048 context, no explicit batch, 300-second keep-alive. I used the hardened harness (pinned unique model tag/digest, remote metadata checks, no redirects or proxies, explicit output cap and local CPU). Exactly one full attempt, 90-second budget:

```sh
python3 -B scripts/benchmark_keye_cpu.py --execute --full --num-thread 4 --keep-alive-seconds 300 --budget-seconds 90 --output /tmp/keye-cpu-full-selected-20261230.json
```

Exit 1 as designed: planned 100, attempted/successes 5, errors 0, p50 9570.309 ms, p95 11358.313 ms, TTFT p95 1237.906 ms, median decode 5.955 tok/s, total 43.635 seconds. Two length-capped outputs, three normal stop. All five warm loads ~1 ms. Preflight status `preflight_exceeds_latency_or_time_target`; remaining 95 requests not attempted. The selected profile does not meet p95 <= 5000 ms and cannot qualify for the 100-sample release gate. The sweep and preflight are diagnostics, not production-release evidence; no benchmark.json or reviewed promotion evidence modified.


Additional auto-thread diagnostic (interactive thread selection, otherwise same gate harness options) exited 1 with 4/5 successes and a fifth timeout; p50 7816.5 ms and p95 26904.0 ms of only four successful observations, partial TTFT p95 17708.4 ms, median decode 6.405 tok/s. Not an eligible complete profile. The request timed out at the 55-second budget; I stopped all inference rather than overlap a potentially in-flight request. A post-merge live inference repetition is explicitly deferred because the measurement stop condition was reached; main health/CI can still be verified. The suite's aggregate harness execution was 606.866 seconds. Approximate combined wall time including orchestration gaps (derived from report mtimes) was 663.177 seconds, an estimated 3.177 seconds over the internal 660-second sweep sub-budget, not the 20-minute overall task budget. The ten-point sweep itself was within its cap (508.229s). This overrun is disclosed; no additional live inference was attempted.

## Exact commands and exit codes

| Command | Exit |
|---|---:|
| `git switch main && git pull --ff-only && git rev-parse HEAD` | 0 |
| `ollama --version && ollama ps && sysctl -n machdep.cpu.brand_string hw.physicalcpu hw.logicalcpu hw.memsize` | 0 |
| `gh pr view 127 --json state,mergedAt,url` | 0 |
| `python3 -B scripts/benchmark_keye_cpu.py --execute --profile-sweep --budget-seconds 660 --output /tmp/keye-cpu-profile-sweep-20261230.json` | 0 |
| `python3 -B scripts/benchmark_keye_cpu.py --execute --full --num-thread 4 --keep-alive-seconds 300 --budget-seconds 90 --output /tmp/keye-cpu-full-selected-20261230.json` | 1 (preflight stopped) |
| `python3 -B scripts/benchmark_keye_cpu.py --execute --runtime-auto-thread --budget-seconds 55 --output /tmp/keye-cpu-auto-thread-20261230.json` | 1 (timeout) |
| `python3 -B scripts/benchmark_fast_search.py --output reports/runtime/search-latency.json` | 0 |
| `python3 -B -m unittest discover -s tests -p test_benchmark_keye_cpu.py -v` | 0 (15 targeted tests) |
| `python3 -B -m unittest discover -s tests -p test_ollama_cpu_profile.py -v` | 0 (9 targeted tests) |
| `python3 -B -m unittest discover -s tests -p test_fast_public_search.py -v` | 0 (8 targeted tests) |
| `python3 -B -m unittest discover -s tests -p test_web_search.py -v` | 0 (5 tests including allowlist) |
| `python3 -m compileall -q src tests deploy scripts` | 0 |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | 0 |
| `git diff --check` | 0 |
| `git diff --exit-code origin/main -- eval/thresholds.yaml src/release_gate.py docs/PRODUCTION_READINESS.md config/models.yaml contracts services/orchestrator/prompts src/prompt_guard.py` | 0 |
| `python3 -B -m unittest discover -s eval -q` | 0 (104 tests) |
| `python3 -B src/release_gate.py` | 1 (seven release gates blocked; CPU gate remains BLOCKED) |

Raw [CPU profile sweep and full attempt](cpu-profile-sweep.json), SHA-256 `87467f0cc2a3b37a8771b6d474c636246b7995bb2f665b057699af4060a1176d`. Raw search SHA-256 `9314144723071c1b724b85e5fb56fd02d0afbe288add4891dee8e83dcb561665`. No private prompts or output text were retained; workload hashes and synthetic labels only.

Independent review initially rejected broad private-intent screening and caching before validation. Those defects were reproduced on mocked paths and corrected with normalized/decoded multilingual rejection and validate-before-cache behavior; final reviewer accepted 68 focused regression tests. The CPU harness review found permissive redirect/model-pin handling and empty preflight-failure reports; these were tightened and independently rechecked (24 CPU/profile fixture tests passed). The application runtime keeps its existing model default; no profile enabled, no daemon config changed. Full human/model quality and production latency promotion remain unverified.

Full Python regression `python3 -B -m unittest discover -s tests -q`: exit 0, 695 tests, three skipped. Existing resource warning was non-fatal. The standard free provider and launcher stay usable; the role-question cache veto also conservatively bypasses cache even outside fast mode. Remaining blockers: installed daemon lacks verified safe per-request KV/flash controls, prefix reuse counter unavailable, full 100-request gate stopped at five, opt-in profile not production validated, optional auto-thread timeout, and real external provider latency deliberately unmeasured in loopback-only scope.

Decision: incomplete; blocker: CPU p95 11.358s at selected-profile preflight exceeds unchanged 5s threshold; remaining 95 requests fail-fast, unavailable per-request daemon axes and prefix reuse evidence, and last auto-thread diagnostic timed out. The scoped diagnostic and opt-in feature implementation is eligible for PR review only after checks pass; no production promotion.

Rollback: single-commit revert of the squash merge; the tuning layer and fast search are opt-in and default OFF. Unset `KEYE_CPU_PROFILE` and `KEYE_FAST_SEARCH` (or set them to 0) and restart only the owned runtime when authorized.
