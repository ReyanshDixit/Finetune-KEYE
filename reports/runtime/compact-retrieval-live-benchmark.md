# Paired local compact-retrieval diagnostic

## Method and scope

I ran a real, bounded, synthetic comparison at `be7757fa19f8c49d8edc4127b600ceeeeb4b9e26` on the Intel Mac with Ollama 0.40.26, exact local KEYE V1 tag `keye-v1-tuned:latest`, digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244`, and system prompt SHA-256 `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63`. I used `api.keye_chat.verified_runtime()`, including its local model blob and template checks, then the actual `RuntimeAPI.iter_chat_stream` SSE iterator with a real `OllamaBackend._stream_chat`. No external HTTP search, no live web sources and no private evaluation corpus were used. The test exercised the real local model HTTP transport, not the network-facing KEYE listener. This distinction matters for interpreting total latency.

Both arms used one fresh message, the same pinned system/model, seed 42, temperature 0, context window 2048, generation cap 99, `think=False`, and exactly the same two synthetic retrieval sources per case. The only arm setting changed was `KEYE_COMPACT_RETRIEVAL=0` or `1`. The six pairs were sequential, with three baseline-first and three compact-first, shuffled by Python `random.Random(42)`. The model inventory was empty before the first request; each provider call passed the existing pinned-model checks. No forced unload, paid compute or service restart occurred.

Frozen [synthetic fixture](compact-retrieval-live-fixture.json) SHA-256: `5c1fd7a8e30c0e7b60c15c800299c8b14ed462d2b8612b4e01e63734a5158f38`. For reproducibility, the six subjects/colors were A cedar lantern/blue, B birch compass/copper, C maple kite/yellow, D oak marker/silver, E pine beacon/green, and F willow badge/orange. Each prompt follows `Look up the fictional {subject} color. Answer the color only.`; the primary source excerpt starts `The fictional {subject} color is {color}.` followed by five unrelated archive/catalog sentences. The secondary has six unrelated exhibition/venue sentences. Both have fixed timestamp `2025-01-05T10:00:00Z`, titles Synthetic primary fixture and Synthetic secondary fixture, and URLs `https://example.org/synthetic/{lowercase case id}/primary` and `/secondary`. These are invented test fixtures, not real web evidence.

Before measurement I defined a narrow check: exactly one real model call, one patched lookup call, terminal stop from both provider and API, expected color present before citations, nonempty citation URL set restricted to retrieved URLs and passing the existing literal membership/timestamp validator. This is not an exact-answer or source-entailment grade. I timed from immediately before entering the API iterator to completion; first provider content and first emitted API delta were separately timed from that same start. The API verifies citations before emitting deltas, so API TTFT is not the provider's first-token time.

I independently reconstructed the prompt assembly offline for every case and arm, confirmed the retained source metadata and evidence blocks had identical URL sets, and matched every reconstructed message character count to the observed live provider request. Baseline retained both source blocks; compact retained the one relevant sentence in one source block. No source truncation discrepancy was observed.

## Full results

All 12 requests completed and all 12 passed the defined narrow output/citation checks. All timings include the initial model-loading request rather than dropping it. The machine-readable aggregate captures (no response text or prompts) are in [compact-retrieval-live-pairs.jsonl](compact-retrieval-live-pairs.jsonl), SHA-256 `1198a1d6d4d82d6af348a990162bb382654991d170dbb38b7810a67b3f038344` (10,018 bytes). The diagnostic runner used to produce them had SHA-256 `583951ea1fa0681911df5c7976a072a68582a899422e006eabefa0d1f631ba18`.

| Case | Arm | Total ms | API first delta ms | Provider first content ms | Provider input tokens | Provider output tokens | Retained sources |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | Compact (first) | 19857.508 | 19852.607 | 18437.845 | 329 | 9 | 1 |
| A | Baseline | 6103.761 | 6103.269 | 5029.287 | 456 | 9 | 2 |
| B | Baseline (first) | 5659.194 | 5658.911 | 5397.326 | 458 | 3 | 2 |
| B | Compact | 2168.006 | 2167.637 | 1886.445 | 331 | 3 | 1 |
| C | Baseline (first) | 6700.305 | 6699.595 | 5663.986 | 456 | 9 | 2 |
| C | Compact | 2787.572 | 2787.148 | 1726.220 | 329 | 9 | 1 |
| D | Compact (first) | 2414.627 | 2414.321 | 2283.060 | 329 | 2 | 1 |
| D | Baseline | 4988.253 | 4987.969 | 4856.845 | 456 | 2 | 2 |
| E | Baseline (first) | 5447.161 | 5446.883 | 5314.705 | 456 | 2 | 2 |
| E | Compact | 1925.107 | 1924.871 | 1793.501 | 329 | 2 | 1 |
| F | Compact (first) | 2734.989 | 2734.744 | 2615.342 | 331 | 2 | 1 |
| F | Baseline | 4616.241 | 4615.967 | 4479.932 | 458 | 2 | 2 |

Median total (six observations per arm) was 5553.1775 ms baseline and 2574.808 ms compact, a descriptive 53.63% difference. The paired total-time deltas (compact minus baseline, A–F) were +13753.747, -3491.188, -3912.733, -2573.626, -3522.054, -1881.252 ms; median paired delta -3032.407 ms. The initial compact request was the slower pair; the other five compact arms were faster. Median provider first content times were 5171.996 ms and 2084.7525 ms; median API first delta times 5552.897 ms and 2574.5325 ms respectively.

Every pair used 127 fewer provider input tokens in the compact arm (median 456 to 329); median assembly character count 2110.5 to 1539.5. Provider output counts were unchanged within each pair, respectively 9/3/9/2/2/2, all below the generation cap; API usage reported the same provider completion counts. These are generated-token quantities, not a guarantee of the final delivered token count after citation suffixes.

## Limitations and decision

Six closely related synthetic cases cannot establish general RAG accuracy or a production latency SLA. The cold request was assigned to compact by the fixed randomized order; it creates an asymmetric warm-state effect, and the paired results are descriptive only. I do not infer statistical superiority or real-source freshness. The example covers one relevant sentence per case, not every two- or three-sentence task. The citation checks enforce URL membership and timestamp consistency, not factual entailment. The actual local model produced six pairs, but the retrieved sources were mocked; no genuine live search provider latency or reliability was measured. The prior required 100-sample CPU benchmark was not run here and remains blocked, as do independent human review and production promotion. No release thresholds, runtime defaults, model weights, or security controls changed. Rollback removes only this evidence report and aggregate.

## Verification

- Actual paired diagnostic: exit 0, 12/12 arms stopped and matched the narrow predeclared checks; source membership and expected-color booleans are execution observations, not independently regraded raw outputs. Raw answer text was not retained.
- `python3 -B -m unittest discover -s tests -p test_compact_retrieval.py -v`: 6/6, exit 0.
- `python3 -B -m unittest discover -s tests -p test_retrieval_routing_matrix.py -v`: exit 0 (one test covering the frozen routing observations).
- `python3 -B src/release_gate.py`: exit 1, seven blockers unchanged, NOT READY FOR PRODUCTION.
- `git diff --check`: exit 0. Protected runtime/model/default/gate/threshold files unchanged against the launch baseline.
