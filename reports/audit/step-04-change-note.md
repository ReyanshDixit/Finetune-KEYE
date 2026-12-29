## Summary

I added optional text and sanitized HTML rendering to local JSON completions, preserved Markdown by default and kept HTML out of the stream. I measured the two HTTP paths with offline fixtures and kept the results separate from promotion evidence.

## Preconditions

I pulled main at `8368ee3f07beb1447dfd0630862a170a8af2cb85`. Both `gh pr view 106` and `gh pr view 107` required unavailable CLI authentication. I verified merged status through the repository API for [#106](https://github.com/ReyanshDixit/Finetune-KEYE/pull/106) at `42b55f90f1c24f2f6860777d9c7d3a49ccba8ccf` and [#107](https://github.com/ReyanshDixit/Finetune-KEYE/pull/107) at the baseline SHA. I confirmed `reports/audit/step-02-change-note.md:1` and `reports/audit/step-03-change-note.md:1` on main.

- I found no `response_format` with `git grep -n response_format main -- '*.py'` (exit 1). The separate allowlists excluded it in `src/api.py:66` and `api/server.py:34–36,89`. The former serialized JSON at line 144. The latter routed only the stream at line 367.
- I traced six contracted event types in `services/orchestrator/sse.py:6–60` and their emission at `services/orchestrator/runtime.py:668–816`. The constructors use only declared fields. The generic encoder checks names and object type, without enforcing every payload property. I checked actual frames against `contracts/chat-stream.schema.json:6–99` and `contracts/usage.schema.json:6–43` using `tests/test_chat_stream_contract.py:87–104`.
- I searched for `sanitize|html|escape|bleach|markupsafe`. I found retrieved-text filtering at `src/untrusted.py:21`, input checks at `src/prompt_guard.py:68–81` and frontend rendering tests at `apps/web/tests/formatting.test.tsx:7–95`. I found no server HTML sanitizer for completions. I followed the [context-specific escaping guidance](https://cheatsheetseries.owasp.org/cheatsheets/Cross_Site_Scripting_Prevention_Cheat_Sheet.html).
- I found generation timing at `src/benchmark.py:24–50` and runtime measurements at `scripts/runtime_benchmark.py:33,134` and `scripts/model_one_benchmark.py:186`. I found no paired HTTP benchmark measuring the first complete delta and non-streaming total. I used `docs/PRODUCTION_READINESS.md:9–17` and `src/release_gate.py:34–44` for the existing criteria.

## Modified files

| Path and line | What I changed | Requirement |
| --- | --- | --- |
| `src/output_format.py:20–146` | I validate the format, render a small Markdown subset and rebuild HTML from an allowlist. | B2, B4, C1 |
| `src/api.py:30–45,67–69,197–210,231–236` | I preserve default bytes, format validated replies and refusals and return a distinct invalid-format error. | B1, B2, C1–C2 |
| `api/server.py:37,232–257` | I reject HTML before generation and convert split text markers before emitting deltas. | B3 |
| `docs/API.md:47` | I give three JSON examples and describe stream behavior. | B5 |
| `tests/test_output_format.py:14–100` | I compare expected fragments, fixed-ID bytes, JSON envelopes, failures and fence handling. | C3–C4 |
| `tests/test_chat_stream_contract.py:145–174` | I verify error-only streams, lossless text and existing payload shapes. | B3, C3 |
| `scripts/benchmark_latency.py:35–183` | I run separate offline workloads and summarize timings, counts, lengths and errors. | D1–D4 |
| `reports/runtime/latency-benchmark.json:1–243` | I record the measured source revision and workload distributions. | D2–D4 |
| `docs/runtime/latency-benchmark.md:1–27` | I document reproduction and gate limitations. | D5–D6 |
| `reports/audit/step-04-change-note.md:1` | I record scope and evidence. | C4, D6, E1 |

## Unchanged files

| Path | Why I left it untouched |
| --- | --- |
| `contracts/chat-stream.schema.json`, `contracts/usage.schema.json` | I reused the existing event and usage fields. |
| `data/`, `datasets/`, `training/` | I used only synthetic benchmark inputs. |
| `eval/thresholds.yaml`, `src/release_gate.py`, `docs/PRODUCTION_READINESS.md` | I preserved evaluation and release criteria. |
| `src/prompt_guard.py`, `src/untrusted.py`, `src/prompt_system.py`, `src/prompts/` | I kept injection detection, retrieved evidence and prompts upstream of presentation. |
| `src/web_search.py`, `src/search_providers.py` | I kept provider behavior unchanged. |
| `apps/web/` | I ran checks without changing the UI. |

## Scope compliance check

I checked `git diff --name-only main HEAD` against the table. I changed no unrelated files, dependencies, authentication controls or token budgets. I checked 11/11 expected format cases and 3/3 JSON format envelopes. These are developer-reviewed regression cases. I did not submit them as independent promotion evidence.

## Remaining risks and follow-ups for Step 5

I observed two HTTP 503 responses in 100 concurrent JSON requests and zero timeouts across 600 attempts (`reports/runtime/latency-benchmark.json:168–243`). The status alone does not identify the cause. Text streaming waits for usage. Markdown remains incremental. I could not measure live inference because `artifacts/base/model.safetensors` was missing and `command -v ollama` found no executable. I recorded no live performance or production pass.
