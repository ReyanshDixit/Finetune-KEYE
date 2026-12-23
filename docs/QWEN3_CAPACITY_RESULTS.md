# Qwen3 local capacity experiment

## Change and motivation

Practical comparison of two downloaded official Q4_K_M GGUF packages through
Ollama 0.40.25, not an isolated parameter-count test. The packages differ in
instruction revision and size. No training took place. Both full manifest
digests, sizes, quantization and raw generation timings are in
reports/qwen3-capacity.json. Model tags: qwen3:0.6b (522,653,767 bytes) and
qwen3:4b-instruct-2507-q4_K_M (2,497,293,803 bytes). Same synthetic dialogues,
seed, context size, token cap and greedy settings; local runtime only.

## Metrics and verification

Eleven turns per model (six conversation groups). The 4B candidate replies
in Hinglish to a language switch, remembers the corrected fictitious cafe name
Juniper, and correctly rejects SHA-256 alone for password storage. The 0.6B
model responds in English to the language switch, fails to recall Juniper,
and endorses SHA-256. Both fail aspects of natural tone and factual grounding:
the 4B model invents a proposed menu without requesting permission, uses
emojis, and runs out of tokens on nine of eleven turns. It does not give a
complete password-hashing recommendation at this token cap.

| Model | p50 seconds | warm p50 seconds | p95 seconds (11 samples) | Length stops |
|---|---:|---:|---:|---:|
| qwen3:0.6b | 1.083 | 1.064 | 3.921 | 0 |
| qwen3:4b-instruct-2507-q4_K_M | 11.212 | 11.233 | 13.033 | 9 |

## Residual risk and uncertainty

The 4B model is substantially more coherent on specific cases but fails the
combined usability gate due to excessive verbosity, truncation, emojis,
unsupported assumptions and slow CPU inference. Eleven synthetic turns do
not establish reliable language mastery, security or generalization. The
model sizes and revisions differ and causal attribution is not possible.

## Rollback path

No training, serving default or deployment changed. Keep verified previous
adapters and reports unchanged. The two downloaded models are optional local
artifacts; do not remove unrelated installed models.

## Decision and acceptance criteria

FAIL for promotion; the 4B model is more promising as an experimental base.
Next test: hold the 4B model, seed, context, token cap and dialogue prompts
constant, and change only the instruction to demand one or two concise
sentences with no emoji, no invented facts and no unnecessary follow-up.
Do not claim improvement unless actual raw answer comparisons support it;
fresh dialogue confirmation is required before local experimental selection.
