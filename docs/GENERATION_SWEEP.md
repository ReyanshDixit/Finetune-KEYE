# Exploratory generation ablation

Hypothesis: explicit local-language instructions or a modest repetition
penalty can improve Qwen3 base generation without weight changes. Test eight
previous diagnostic prompts as exploratory development cases (not new held-out
evidence). Three conditions: unchanged baseline, language-matched system
instruction only, and repetition penalty 1.12 only. All use the exact pinned
base, same prompt/history, greedy generation, 64 new-token limit, 40-second
boundary, four CPU threads. Rotate condition order to reduce timing bias.

Pre-registered development criteria: more natural and correct Hindi/Hinglish
responses, no exact echo/repetitive gibberish, recency/context correctness,
no fabricated attributes or live access, no new factual regressions, and no
increase in median latency. Report raw outputs, token counts, termination,
median/tail latency and uncertainty. No optimized condition is promoted from
these already-seen cases; any promising condition requires separate fresh
dialogues before experimental selection. Both changes may fail. If so, stop
the sweep and assess stronger multilingual bases rather than stacking knobs.

Rollback: no serving or weights are modified. Revert the diagnostic code PR
if needed; the baseline remains unchanged. Privacy: all runs are offline.
