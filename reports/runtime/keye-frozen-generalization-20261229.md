# KEYE frozen generalization replay

I ran the existing frozen generalization suite on the local Mac from main `530ae65`, before subsequent runtime changes, using the pinned served model—not a new adapter. This evidence describes that revision only.

```sh
python3 -B eval/keye_replay.py --split generalization --limit 100 --output /tmp/keye-heldout-20261229-2131.jsonl
```

I observed exit 1: one response reached the generation length cap. The replay checks the local model tag/digest and system prompt, and preserves temperature 0, seed 42 and context 2048.

| Provenance | Verified value |
|---|---|
| Model tag | `keye-v1-tuned:latest` |
| Model digest | `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244` |
| Effective system prompt SHA-256 | `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63` |
| Frozen generalization split SHA-256 | `137e025903baf3ed09093bdee86100cb17a705d086cef7f2e3a41072008cdb69` |
| Private raw replay SHA-256 | `02a18a789a5694b59ea5424fbebdb5c3de3650feddbca29051177b7d12995aec` |

I checked the source revision's manifest against the frozen split, matched all 24 case IDs in their original order and categories, and verified the raw output contains 24 records with mode 0600 (14,067 bytes). The recorded system and model digests are identical across all records.

| Observation | Count |
|---|---:|
| Cases attempted / planned | 24 / 24 |
| Turns attempted / planned | 27 / 27 |
| Provider calls | 23 |
| Turn termination stop / length | 26 / 1 |
| Exact-rule pass | 3 |
| Requires review, unscored | 20 |
| Interrupted (length) | 1 |

Three exact-rule cases passed: G002 and G003 used deterministic runtime paths with no provider call; G024 called the provider. G006 was interrupted at the output limit. I did not count the 20 review-status cases as passed or failed, and did not judge their semantics. Median observed turn time was 2.678 s, combining deterministic paths and model calls; it is not a representative neural-only percentile or the required 100-request CPU benchmark.

Raw prompts and responses remain local; only aggregate metadata is recorded here. I did not use the held-out examples for model changes, training or threshold selection, and did not create human-reviewed evidence. This is an incomplete evaluation, not a release-gate pass or evidence that a new model is production-ready. The pinned run attempted all planned cases and recorded an outcome for each, but the 20 unresolved judgments and one length interruption remain. Release thresholds and all existing promotion requirements are unchanged.
