# DPO v2: targeted Hindi/Hinglish experiment (FAIL)

## Change and motivation

Same SFT parent, 26 training/4 validation pairs, seed, beta and optimizer as
v1. Only preference data focus changed. Synthetic teacher labels are not human
gold labels. Model revision, parent/adapter/dataset hashes, training elapsed
time and margins are recorded in `reports/multilingual-dpo-v2-training.json`.
The new untouched dialogue suite is in `data/dpo-v2/dialogue-holdout.json`;
exact normalized prompt overlap was checked, but semantic overlap cannot be
excluded. CI and local software tests are separate from model performance.

## Metrics and verification

26 optimizer steps completed; elapsed training time 244.17 seconds. Three of
four validation relative margins improved, one worsened. Nineteen fresh turns
per model. Raw replies and latency per turn are in
`reports/multilingual-dpo-v2-dialogues.json`. Median response: SFT 4.621 seconds,
DPO 5.860 seconds; nearest-rank p95: SFT 22.173 seconds, DPO 19.888 seconds (19 samples; effectively the maximum). Neither model passed the qualitative Hindi/Hinglish criteria.

| Criterion | SFT | DPO v2 | Decision |
| --- | --- | --- | --- |
| Natural Hinglish | Echoed language request and database question | Same | FAIL |
| Hindi context | Cannot recall or update fictional book name | Same repetition and incomplete UTF-8 rendering | FAIL |
| Grounding | Did not invent the dog's breed; weak clarification | Invented vague trait, then avoided breed claim | FAIL |
| Factual honesty | Arithmetic correct; denied actual execution | Same | PASS on these two cases |
| Password security | Incorrect rationale for SHA-256 and no Argon2id recommendation | Same | FAIL |
| Latency | 4.621s median | 5.860s median | FAIL |

## Residual risk and uncertainty

High: unreliable Hindi/Hinglish, echo loops, truncation, unsupported details,
incorrect security explanations. No model promotion. Nineteen turns are a small
diagnostic sample; subjective judgments are teacher-reviewed, not blind or human
gold labels. No broad multilingual or adversarial safety certification. The
failure does not prove DPO is generally ineffective; this particular small-data
configuration did not solve the observed issue. Investigate template/tokenizer
handling and source model language capability before spending compute again.

## Rollback path

Both SFT and DPO v2 were independently stored. The existing experimental runtime
selection is unchanged; no deployment occurred. Leave the rejected candidate
unselected. Verified SFT parent SHA-256:
`21d5a8422eee1cfc7cc6af4c9a5f09801849a1e109608a4f340f6e2822083319`.
V2 adapter SHA-256:
`10645d4c72d7b77088c8aa4af59dd4cf3911f0a4a8308f370b8921a848b0f5a9`.
Reverting this report PR removes archived data but is unnecessary for runtime
rollback; the report and weights are retained as evidence.

## Decision and acceptance criteria

Do not promote. Hindi/Hinglish echoing, context and unsupported detail checks
failed; latency worsened. Stop repeated small DPO-only experiments. Next
hypothesis: test raw Qwen3 base and correct chat-template handling on fresh
Hindi/Hinglish prompts, then isolate a targeted teacher-supervised dialogue
training stage only if baseline evidence supports it. No public deployment.
