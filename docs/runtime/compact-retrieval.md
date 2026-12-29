# Opt-in compact web evidence

`KEYE_COMPACT_RETRIEVAL=1` enables deterministic extractive selection for successful web search results in Model One. Unset or any other value preserves the existing path. This is an optional latency experiment, not an accuracy guarantee.

The existing source validation and neutralization run first. The selector ranks complete punctuated sentences with positive unique query-term overlap after a small stop-word filter; ties preserve source and sentence order. It removes case-folded whitespace-normalized duplicate sentences, keeps at most three distinct sentences, and never pads with irrelevant or unfinished content. Instruction-removal markers are excluded. It groups the selected excerpts by original source without inventing a URL, timestamp or assertion. A source with no selected sentence drops out before the existing `web-N` indexing; the resulting IDs and citation source list use the same order. The existing untrusted-evidence wrapper is applied to each group before context assembly; if budgeting leaves a changed or incomplete web evidence block, the experiment fails closed rather than emitting a mismatched citation. If the selector finds no evidence, the existing search-unavailable path applies. Caller-provided local context, system/user/history, local references, provider configuration and default behavior are unchanged.

## Synthetic verification

At `38c8f6620cc597189f407ce2ac0c2dbe0a5cee2c` I ran 200 context assemblies per variant on a Mac using `Runtime(backend="fake", model_one_mode=True, builder=ContextBuilder(retrieval_token_cap=256))`. I mocked `search_and_fetch` with the four static sources in `tests/test_compact_retrieval.py`, the request `{"prompt":"Explain cache latency","retrieval":true}`, and used `time.perf_counter()` around `runtime.assemble` only. The first variant used `KEYE_COMPACT_RETRIEVAL=0`, the second `1`; each used a fresh runtime with its normal caching behavior. Percentiles use median and nearest-rank p95.

| Metric | Existing path | Compact opt-in |
| --- | ---: | ---: |
| Iterations | 200 | 200 |
| Retained web source blocks | 4 | 3 |
| Assembled retrieval whitespace tokens (including local context) | 86 | 58 |
| Assembled prompt whitespace tokens | 243 | 215 |
| Assembly p50 (ms) | 4.198 | 3.887 |
| Assembly p95 (ms) | 4.846 | 4.390 |

These are one-run synthetic context-assembly timings, not true model tokenizer counts, end-to-end latency, network latency, generation throughput or an SLA. Six focused tests cover deterministic top-three evidence, punctuation and duplicate handling, injection neutralization, wrapper and source alignment, default preservation, complete/stream citation membership and no-relevance/insufficient-budget failure. The heuristic is lexical rather than semantic; it cannot establish factual entailment, negation scope, multilingual sentence completeness, relevance quality or sufficient support. A live paired retrieval-quality evaluation and model latency benchmark are needed before choosing it as a default. Final unit discovery ran 586 tests (583 passed, three skipped), exit 0; evaluation suite 104/104, exit 0. Release gate exit 1 with the same seven blockers. No release threshold, model defaults, provider settings, API schema, cache or human evidence changed.

To roll back the experiment unset `KEYE_COMPACT_RETRIEVAL`; the default path remains intact. No deployment or promotion is authorized.
