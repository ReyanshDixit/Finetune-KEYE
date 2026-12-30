# Live context assembly canary

## Change and motivation

I verified the merged context estimator on the actual pinned local Intel Mac model, using an isolated ephemeral loopback API instance and synthetic history only. No running service, model weight, cache configuration, runtime default, or release threshold changed.

## Metrics and verification

Baseline/source commit: `45513d3abe3d117316d4e6557d59eaceee990258`. Model `keye-v1-tuned:latest`, digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244`. The first 34,489-byte request correctly failed the 32 KiB body limit before generation; I reduced the fixture to 27,949 bytes and retried once. Warmup excluded; measured order regex → split → split → regex. All five real requests completed normally and yielded the same correct sentence, identical context SHA-256 and identical answer SHA-256. Every response generated 13 tokens. The context estimator reported 3,055 tokens. Results: [machine-readable capture](context-live-canary.json).

| Mode | Context assembly (ms) | First token (ms) | Total (ms) |
|---|---:|---:|---:|
| warmup | 112.724 | 10320.245 | 11662.976 |
| regex | 461.727 | 690.188 | 2619.415 |
| split | 190.773 | 561.034 | 3810.545 |
| split | 148.060 | 473.869 | 3121.985 |
| regex | 524.625 | 898.102 | 3673.404 |

| Warm median (two each) | Regex | Split | Reduction |
|---|---:|---:|---:|
| Context assembly | 493.176 ms | 169.416 ms | 65.65% |
| First token | 794.145 ms | 517.452 ms | 34.84% |
| Total response | 3146.410 ms | 3466.265 ms | -10.17% |

The assembly measured 65.65% lower, and first-token median 34.84% lower on this workload. Total median was 10.17% higher, not a speedup. This very small, warm, repeated-context sample does not estimate p95 or general model performance. No production gate evidence.

## Reproduction

Run on the existing pinned local model with `ASSISTANT_WEB_SEARCH=0 python3 -B` from the source commit. Use `api.keye_chat.verified_runtime()` and `make_server(port=0, runtime=runtime)`. Build 20 alternating user/assistant messages, each with 25 space-separated sentences `Synthetic orchard record {i}.{j} reports one wooden box.` (i=0..19, j=0..24). Append user text `In exactly one short sentence, summarize this fictional inventory fact: the orchard has seven blue baskets and a brass gate.` POST JSON to `/v1/chat/stream` with `effort=high` and `retrieval=false`. Use the baseline regex counter from [prior report](context-token-count.md) and stdlib split counter, patching `context.builder.count_tokens` and `context.compress.count_tokens` inside the isolated process only; time `ContextBuilder.build` with monotonic `perf_counter()`, hash its rendered prompt, and timestamp first `message.delta` and final stream receive. Perform one split warmup and counterbalanced regex/split/split/regex requests sequentially. Shut down the temporary server. Keep the regular service running. The two baseline and two candidate timings represent actual HTTP/stream/model execution, not a fake generator.

## Residual risk and uncertainty

A single synthetic history with warm Ollama prefix reuse is not a representative traffic sample. Actual generation remains CPU-bound; reviewed functional and operational evidence remains missing. No rollout before a separately verified deployment.

## Rollback path

Report only; no runtime change. Revert these two files if the evidence needs correction.

## Decision and acceptance criteria

Report the measured context and first-token deltas, not end-to-end speed or gate clearance. Do not promote an adapter from these measurements.
