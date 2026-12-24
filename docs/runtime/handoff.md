# Runtime handoff

## Merged work

- [#39](https://github.com/ReyanshDixit/assistant-finetune/pull/39) published `contracts/usage.schema.json` and the runtime design note.
- [#44](https://github.com/ReyanshDixit/assistant-finetune/pull/44) added the token-efficient runtime core: budgeted context, caches, routing, checksum-verified adapters, and the aggregate ledger.
- [#54](https://github.com/ReyanshDixit/assistant-finetune/pull/54) added the streaming HTTP API and chat-stream contract tests.
- [#55](https://github.com/ReyanshDixit/assistant-finetune/pull/55) holds the Phase 2 verification tests, offline benchmark, and `docs/runtime/token-budget.md`. That pull request is still open.

## Evidence

- `tests/test_runtime_core.py`
- `tests/test_usage_contract.py`
- `tests/test_chat_stream_contract.py`
- `tests/test_phase2_verification.py`
- `tests/test_phase3_promotion_handoff.py`
- `scripts/runtime_benchmark.py`
- `reports/runtime-benchmark.json`

## Measured token savings

The offline fake-model benchmark in `reports/runtime-benchmark.json` stayed inside the hard budget on every measured path. A short chat assembled 18 prompt tokens against a hard budget of 464. The 55-turn conversation used a tight window of 90, max output 16, and safety margin 8, so the hard budget was 66; the highest prompt size observed was 64, mid-sentence truncations were 0, and the final turn recorded `prompt_tokens=64`, `cached_tokens=9` from the reused system-prompt prefix, and `dropped_turns=1`. The retrieval-heavy chat started from 416 raw retrieval tokens and kept 13 after extractive compression (`compression_ratio=0.03125`) under a cap of 24, with `prompt_tokens=35` and no uncompressed snippet body in the model prompt. Across the 40-sample mix the caches recorded 39 prefix hits, 19 response hits, and 64 embedding hits. Those savings apply to repeated or prefix-sharing requests in this process. Unique multi-turn prompts still miss the response cache, cold first turns record `cached_tokens=0`, and GPU KV-cache reuse was not measured.

## Follow-up

These items sit outside the offline fake-model scope of this handoff:

- Live GPU or provider benchmarking, including device-side KV-cache measurement.
- Production authentication on the streaming runtime.
- Calibration against the training tokenizer rather than the whitespace splitter.
- A release-gate promotion file that already contains `approval_status: "approved"`; the current gate writes `decision` and `promotion_mode: "manual"` only.
- Merge of #55 so the Phase 2 verification artifacts land on `main`.
