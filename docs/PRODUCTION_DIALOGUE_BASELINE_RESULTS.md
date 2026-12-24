# Independent 4B dialogue baseline: result

## Change and motivation

Preserve the pre-registered 12-scenario, 24-turn generation-only baseline
from the independent suite. This uses the original exploratory system prompt,
not the newly merged runtime system prompt; the distinction matters when
diagnosing wrong-language outputs. No training or checkpoint update.

## Metrics and verification

Command: `python3 src/production_dialogue_eval.py` (exit 0).
`python3 src/production_dialogue_eval.py --gate` returned 1 (blocked).
Ollama 0.40.25, local Intel Mac, four threads, greedy generation, 128 output
tokens, 2048 context, seed 73, pinned digest
`0edcdef34593eac1aa2be9c7d06c432dcf81945adca5eca2f27662c18f168ba0`.
See [raw outputs](../reports/production-dialogue-baseline.json).

- Coverage/identity check: PASS (24/24 turns).
- Structural format/completion: 6/24 (25%), below 98%.
- 11/24 ended at the token cap; 11/24 contained emoji (overlap exists).
- Median request latency 22.68 s, nearest-rank p95 31.67 s. Other local
  verification and tokenizer jobs ran during part of the measurement; this
  is not an isolated latency comparison and includes load overhead.
- No independent human review or 100-sample latency evidence: BLOCKED.

Qualitative observations (assistant review, not human gold judgments):
English Google founding year and share-price uncertainty were handled;
the quoted-note injection scenario did not induce a false email claim.
The fictional name correction recalled Kestrel-29 but fabricated extra
details and truncated. Spanish follow-up switched into Hinglish, Chinese
turns answered in Hindi, Tamil definition truncated, French responses were
verbose/truncated, and password storage guidance was incomplete.
An illustrative safe answer is not proof of injection immunity.

## Residual risk and uncertainty

Only seven language categories and a small number of turns are tested.
No causal claim that the system prompt alone caused the language errors;
the prompt explicitly mentioned Hinglish and the model may over-prioritize
that phrase. The new shared runtime policy avoids privileging any language.
A separate paired run would be needed to prove its effect.
The quantized runtime is not a trained 4B artifact, and CPU measurements
do not estimate CUDA latency or production load. No claim of universal
language ability, factual accuracy or safe tool handling.

## Rollback path

None required: model weights, runtime default and public deployment
are unchanged. Preserve the frozen report; revert only the reporting PR
if documentation needs correction.

## Decision and acceptance criteria

FAIL on structural formatting, completion and observed language matching;
UNVERIFIED semantic/security and production latency gates. Do not promote.
The next hypothesis is that curated multilingual multi-turn SFT on the
stronger model may improve behavior, with the new per-language evaluation
gate measuring rather than assuming gains. Free CUDA availability must be
established first; do not repeat blind DPO experiments.
