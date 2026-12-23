# 4B instruction-formatting experiment

Hypothesis: a more explicit concise, no-emoji, grounded system instruction
reduces the 4B model's long, truncated output without losing its language and
context gains. Only the system prompt changes; the pinned package, settings,
seed, 96 new-token limit and local runtime are held constant. Seven new
synthetic dialogues, twelve turns per condition; conversation histories reset
between variants. Condition order rotates. No training, no external calls.

Before running: candidate must avoid unsupported details and access claims,
answer in requested language and preserve the renamed entity. It must reduce
length stops and emoji incidence without worsening factual/security correctness,
with lower warm p50 response latency. Human/teacher qualitative assessment
remains separate from software testing and does not prove broad capability.
Report cold/warm timings separately, raw outputs, completion reason and risks.

Any promising candidate still requires fresh adversarial validation, output
format checks and independent review before a local experimental switch.
Production remains blocked. Rollback: remove the optional diagnostic; no
serving configuration or weights are changed.
