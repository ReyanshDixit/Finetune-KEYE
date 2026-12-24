# Model One runtime loop

Baseline: `main` at `6fdae96fe1b47621fdf37455cd54d2ebf8580e5d`. Final: `main` at `7d473e2709b73adb8bd95240e0e51dafc2136c4e`. I recorded this report from the six merged runtime pull requests, the committed fake-mode benchmark at `reports/runtime/model-one-benchmark.json`, and the unit-test counts those pull requests recorded.

## Stop reason

I stopped the runtime loop after 6 cycles. Every actionable P0 and P1 runtime gap I had queued is resolved on `main`: SSE backpressure, lossless delta reconstruction, multi-turn prompt-injection and fence-escape protection, live Ollama delta and citation rewrite fidelity, concurrent web-fetch latency, and response-cache key fidelity with failure-caching prevention. The remaining items are P2 polish or blocked on a live local Ollama daemon and GPU hardware.

## Completed cycles

| Cycle | Branch | Merged PR | Merge commit | Gap fixed | Measured delta |
| --- | --- | --- | --- | --- | --- |
| 1 | `agent/rey/phase3-runtime-loop-1` | [#73](https://github.com/ReyanshDixit/assistant-finetune/pull/73) | `eb434c689111f36dc953264c98d79627072864df` | P0 SSE backpressure and progressive chunked flushing in `api/server.py` and `tests/test_sse_streaming.py` | Gated probe `early_bytes` 0 -> 387, `early_has_start` false -> true, first frame 3.102 ms; clean client-disconnect handling; 280 tests passing |
| 2 | `agent/rey/phase3-runtime-loop-2` | [#75](https://github.com/ReyanshDixit/assistant-finetune/pull/75) (closes #60) | `dcec3711f48a6238c1abb80303c942179f9670b4` | P1 lossless SSE delta chunking in `services/orchestrator/stream.py` and `tests/test_lossless_deltas.py` | Contiguous slices keep `"".join(deltas) == original_text` across spaces, newlines, tabs, code indentation, Markdown, and multilingual/Hindi text; 287 tests passing |
| 3 | `agent/rey/phase3-runtime-loop-3` | [#78](https://github.com/ReyanshDixit/assistant-finetune/pull/78) | `60308b19b3f142acd1b8f059f12b680cd494e4c5` | P1 multi-turn prompt-injection guard and fence-escape hardening in `services/orchestrator/injection_guard.py`, `services/orchestrator/runtime.py`, `tests/test_live_prompt_injection.py`, and `scripts/model_one_benchmark.py` | Prior-turn user injections are inspected and neutralized; benign follow-ups and assistant memory stay intact; `<user_content>`, `<user_message>`, and `<untrusted_evidence>` closing tags are escaped; `multi_turn_history` benchmark case added at 1.0 pass rate; 295 tests passing |
| 4 | `agent/rey/phase3-runtime-loop-4` | [#80](https://github.com/ReyanshDixit/assistant-finetune/pull/80) | `4a807d3f35fb4ed6248eca2f04cebcc9a759f7f9` | P1 live Ollama delta and citation rewrite fidelity in `services/orchestrator/runtime.py` and `tests/test_ollama_delta_fidelity.py` | Trailing whitespace is kept when citations are appended; conflicting tokens are held on `search_unavailable` fail-closed rewrites so the answer is never duplicated; cached completion matches `"".join(deltas)` byte-for-byte; 303 tests passing |
| 5 | `agent/rey/phase3-runtime-loop-5` | [#81](https://github.com/ReyanshDixit/assistant-finetune/pull/81) | `e0067a562487af634b0e67eb44ebb5b71997f115` | P1 bounded concurrent web fetching in `packages/tools/web_search.py`, `packages/tools/web_fetch.py`, and `tests/test_web_fetch_concurrency.py` | `ThreadPoolExecutor` with max 4 workers and a shared 8s deadline; rank order preserved; SSRF safety intact; 4 x 0.15s fetches dropped from 0.6005s sequential to 0.1512s concurrent (~4x faster); 307 tests passing |
| 6 | `agent/rey/phase3-runtime-loop-6` | [#84](https://github.com/ReyanshDixit/assistant-finetune/pull/84) | `7d473e2709b73adb8bd95240e0e51dafc2136c4e` | P1 response-cache key fidelity and search-failure cache safety in `packages/cache/keys.py`, `services/orchestrator/runtime.py`, and `tests/test_response_cache_keys.py` | Exact prompt, message, and context whitespace hashing prevents code-indentation and newline cache collisions; `search_unavailable` fail-closed responses are never cached, so recovery is immediate; 314 tests passing (11 skipped); fake-mode benchmark p50 0.194 ms / p95 1.979 ms; accuracy, citation, and injection all 1.0; `cache_hit_rate` 0.8273; live metrics blocked (`http://127.0.0.1:11434` unreachable) |

Cycle 1 measured the gated HTTP probe on `POST /v1/chat/stream`. Before the change, the handler collected every SSE frame and wrote one body after the generator finished, so the probe recorded 0 early bytes and no `message.start`. After the change, frames flush as they are produced with chunked transfer encoding.

Cycle 2 closed the remaining half of #60. Fake-mode and cached-replay streams had split completions on whitespace and rejoined each chunk with single spaces. Each chunk is now a contiguous slice of the original string.

Cycle 3 inspects every user turn. A current-turn injection or secret request is still refused. An earlier injected user turn is neutralized so a later benign follow-up can continue. Assistant turns stay in memory.

Cycle 4 keeps every already-emitted live Ollama character, appends only a missing citation suffix, and holds model tokens when search was required and unavailable so the fail-closed rewrite is sent once.

Cycle 5 fetches ranked Model One search hits concurrently. A blocked, failed, or timed-out URL keeps the search snippet and does not discard faster pages that already returned.

Cycle 6 hashes exact prompt, message, and assembled-context text for response-cache keys. Prefix and embedding keys still fold surrounding whitespace. Search-unavailable completions no longer occupy the 300s response cache.

## Measured end-to-end deltas

Baseline is `6fdae96`. Final is `7d473e2`.

| Measurement | Baseline `6fdae96` | Final `7d473e2` |
| --- | --- | --- |
| Unit tests (`python3 -m unittest discover -s tests`) | 277 | 314 (+37 tests, 0 failures, 11 skipped) |
| Fake-mode p50 latency | 0.258 ms | 0.194 ms |
| Gated SSE first-frame bytes | 0 bytes | 387 bytes in 3.102 ms |
| Four-page fetch (4 x 0.15s) | 0.6005s sequential | 0.1512s concurrent |
| Injection checks | `direct`, `ignore_previous`, `secret`, `indirect` | Same four cases plus `multi_turn_history` at 1.0 pass rate |
| Live Ollama metrics | blocked | blocked, pending local Ollama/GPU |

The committed fake-mode report on `7d473e2` records `p50_latency_ms` 0.1944064999861439, `p95_latency_ms` 1.978672000007009, `accuracy_pass_rate` 1.0, `citation_correctness` 1.0, `injection_pass_rate` 1.0, `cache_hit_rate` 0.8272727272727273, `live_metrics_status` `blocked`, and `live_metrics_reason` `local model host is unreachable (host=http://127.0.0.1:11434, model=model-one)`. The baseline fake-mode report on `6fdae96` records `p50_latency_ms` 0.25805250000132673 and the four original injection cases.

Fake-mode latency is a wall-clock sample on 20 requests. The p50 drop from 0.258 ms to 0.194 ms is the recorded end-to-end movement across these cycles. Live token timing, live injection obedience, and GPU latency remain unmeasured on this machine.

I re-counted unit tests with `python3 -m unittest discover -s tests -q`. At `6fdae96` the command exited 0 with 277 tests and 11 skipped. On this report branch, based on `7d473e2`, the same command exited 0 with 314 tests and 11 skipped.

## Remaining ideas (P2 / hardware-gated)

- Live Ollama/GPU latency and obedience benchmark once the local daemon is running.
- Model-native tokenizer option for budget accounting. Current counts use the runtime whitespace splitter unless the live backend reports eval counts.
- Concurrent enrichment in the legacy `src/retrieval.py` helper. Model One streaming already uses `packages/tools/web_search.py`.
- Search-provider freshness upgrades when live API keys are configured.
- Outer-whitespace preservation in `packages/context/builder.py`. Each turn is still stripped before assembly, so prompts that differ only by outer whitespace can still share an assembled context.

## Residual risk and uncertainty

The injection filter is still a narrow deterministic check. Encoded, multilingual, or paraphrased injections can evade it. Fake-mode completions are deterministic hashes, so they prove the guard and stream path, not live model obedience.

A fetch that ignores the shared deadline can leave a worker thread running after the timeout; the request itself returns the pages that finished. Live `completion_tokens` still prefer the backend eval count when it is present, so a citation suffix may not be included in that count.

`mypy` and `pyright` are not installed, so static typechecking did not run. Compile checks are a syntax and import pass.

## Rollback path

This report adds `reports/runtime/loop-report.md` only. Revert that file or reset to `7d473e2709b73adb8bd95240e0e51dafc2136c4e` on `main`. The six runtime cycles stay on `main` unless those pull requests are reverted separately. Nothing is being deployed, and no adapter is being promoted.

## Decision and acceptance criteria

- Six completed cycles recorded with branch, merged PR, merge commit, gap fixed, and measured delta: pass
- Stop reason recorded after all actionable P0 and P1 runtime gaps were resolved: pass
- End-to-end deltas from `6fdae96` to `7d473e2` recorded, with live metrics marked `blocked`: pass
- Remaining P2 and hardware-gated ideas recorded: pass
- Merge of this report is not model promotion. Deployment stays disabled until separately authorized.
