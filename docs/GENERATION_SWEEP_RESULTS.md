# Qwen3 base generation ablation results

## Change and motivation

One-variable-at-a-time exploration, pinned Qwen3-0.6B base, eight reused
diagnostic prompts. Three conditions: original system prompt/greedy baseline;
a case-specific language/context instruction; unchanged prompt with repetition
penalty 1.12. Fixed 64-token cap, four CPU threads, no new training or weights.
These cases are exploratory and cannot independently confirm any gain.

## Metrics and verification

All 24 generations completed. Raw text and actual token/latency/termination
measurements are in reports/multilingual-generation-sweep.json.

The matched-language instruction provided a Python list example but still
echoed the Hindi greeting, failed the Hindi name change and RAM explanation,
and invented fictional village details. The repetition penalty suppressed
exact echoes, avoided inventing village attributes, and gave a Python list
example. However it still answered the Hinglish greeting in English,
gave the wrong updated Hindi name, and generated incoherent RAM text.
Both variants therefore failed the pre-specified combined criteria.


| Condition | p50 seconds | p95 seconds (8 samples) | Median new tokens | Exact echoes | Token-limit stops |
|---|---:|---:|---:|---:|---:|
| baseline | 3.906 | 10.367 | 20.0 | 1 | 1 |
| language_prompt | 4.289 | 10.369 | 24.0 | 2 | 1 |
| repetition_penalty | 4.154 | 9.941 | 22.5 | 0 | 1 |

## Residual risk and uncertainty

The model still fails basic language adherence, context recall, factual
accuracy and concision. The prompt was case-specific and not a deployable
language detector. The small reused sample is exploratory, and a reduction in
exact echoes does not demonstrate meaningful conversational improvement.
No safety or general performance certification. A repetition penalty can
suppress repeated words while preserving or creating incorrect reasoning.

## Rollback path

No weights, runtime defaults, or deployment changed. Keep original
checkpoint selection. Revert the diagnostic code PR to remove the optional
exploratory command; preserve the archived report.

## Decision and acceptance criteria

FAIL for both candidates. No new training, runtime change, or promotion.
A stronger free multilingual Qwen3 base is the next reasonable hypothesis,
but its actual accuracy and local memory/latency must be measured before
investing in fine-tuning. Do not change decoding knobs repeatedly to make the
same cases pass.
