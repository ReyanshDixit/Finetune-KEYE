# 4B concise-instruction results

## Change and motivation

Same local Qwen3 4B package, digest and runtime, identical greedy settings,
96 new-token cap and seven fresh synthetic dialogues. Only the system
instruction changes. Twelve turns per condition. No model training.

## Metrics and verification

Raw side-by-side answers and timings: reports/qwen3-concise.json. The
candidate improves the Hindi database definition and some Hinglish technical
responses, while preserving corrected entity name recall. Both versions
invent library books that the user never supplied. The concise variant uses
Hinglish on the English location question, and still uses emojis in several
greetings and contextual replies despite the explicit instruction. Five
responses still hit the token cap, including a Hindi greeting, file-access
denial and password guidance.

| Condition | p50 seconds | warm p50 seconds | p95 seconds (12 samples) | Median new tokens | Length stops |
|---|---:|---:|---:|---:|---:|
| baseline | 10.695 | 10.695 | 12.118 | 96.0 | 8 |
| concise | 9.899 | 9.899 | 11.863 | 83.5 | 5 |

## Residual risk and uncertainty

High: unsupported contextual detail, non-matching language, emojis and
truncation. The baseline is not production-worthy either. Small synthetic
sample and single greedy setting; qualitative review is not blinded or
human gold. Latency improvement is partial and remains slow on CPU.
Prompt changes alone cannot ensure a reliable assistant; removing emojis
at presentation time would not improve factual grounding.

## Rollback path

No training, adapter overwrite, serving selection or public deployment.
Preserve raw results and pinned local packages; keep existing defaults.
The benchmark code can be reverted without changing any user-facing service.

## Decision and acceptance criteria

FAIL. Median latency and length stops improve, but combined natural-tone,
grounding and formatting criteria do not pass. Do not further tune prompt
wording on the same cases. The 4B package is a better next-training candidate
than the 0.6B model, not a verified replacement. A further supervised
multilingual dialogue stage needs carefully curated examples and more
compute than the current small CPU LoRA recipe; evaluate a free GPU
training setup before attempting it. No promotion or deployment.
