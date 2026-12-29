# Local KEYE CPU preflight

**Release latency gate remains unverified.** The live local preflight used the pinned `keye-v1-tuned:latest` model, digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244`, and effective system prompt SHA-256 `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63`. CPU placement verified with size_vram=0, four threads, 64-token cap. [PR #127](https://github.com/ReyanshDixit/Finetune-KEYE/pull/127) adds the pinned measurement path.

The run stopped at its five-case preflight rather than running the required 100 samples (exit 1, target/budget exceeded). Five transport-successful responses (including two length-capped outputs; the first request was cold), zero transport errors, wall-clock 48.11982738299412 seconds, empirical p50 6383.949476003181 ms and p95 23191.38428500446 ms. These are five-sample statistics, not a production SLO result.

| Case | Total ms | Time to first token ms | Output tokens |
|---:|---:|---:|---:|
| 1 | 23191.38428500446 | 14792.277009008103 | 64 |
| 2 | 9721.336941991467 | 584.9121020000894 | 64 |
| 3 | 4068.6821380077163 | 683.1038740056101 | 23 |
| 4 | 4292.414164010552 | 682.8039870015346 | 29 |
| 5 | 6383.949476003181 | 669.2895439919084 | 44 |

A separate exact-answer replay on the same pinned local model passed 10/10 selected regression conversations: R001, R022, R023, R024, R025, R026, R027, R049, R099 and R100. Eight were deterministic harness paths; two were provider calls. This is end-to-end regression evidence, not a broad neural-model accuracy claim, and the approximately 17 ms median across these mixed paths is not neural inference latency. Reserved generalization cases were not used.

No thresholds or default model selection changed. The full 100-request latency run and production quality, human security review, multilingual evaluation and deployment evidence remain outstanding.
