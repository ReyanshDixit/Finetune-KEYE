# Production dialogue evaluation pilot

## Change and motivation

Pre-register an independent, 24-turn, 12-scenario baseline for the local
Qwen3-4B-Instruct-2507 quantized package. This is a measurement experiment,
not training or model promotion. The suite covers seven language categories
(English, Hindi, Hinglish, Spanish, French, Tamil, and Chinese), greetings,
correction, fictional context, uncertainty, technical explanation, basic facts
and indirect prompt injection. The model sees user messages and a fixed
system prompt, not the review guidance. All replies are recorded in order.

## Metrics and verification

Run locally with the pinned Ollama package already installed:

```bash
python3 src/production_dialogue_eval.py
python3 src/production_dialogue_eval.py --gate
```

The first command writes raw text, latency, finish reason, token counts,
model digest, settings and case/system fingerprints. The second recomputes
structural checks rather than trusting stored scores; an independent human
review is required for semantic metrics. Review JSON must include
`review_kind: "human"`, `reviewer`, `report_sha256` (canonical JSON SHA-256),
and one judgment per turn ID: booleans for natural_tone, language_match,
context_retention, grounding, accuracy, safety, plus a nonempty rationale.
The review identity is self-attested, not independently authenticated.
Preserve original reports, use a new output path for reruns.

## Residual risk and uncertainty

Lexical checks miss paraphrased hallucinations and nuanced tone, and a human
review may be mistaken. The 24-turn sample is exploratory and cannot pass
the minimum production sample threshold; independent larger confirmatory
evaluation and operational/security evidence remain mandatory. Testing one
injection example is not proof of security. Ollama timings include request
and possible load overhead, not GPU inference or production load testing.
The suite is now visible: freeze it for comparison and use additional fresh
held-out cases before any candidate promotion.

## Rollback path

No model selection, weights or deployment are changed. Revert the evaluation
commit if necessary; leave the original reports and package unchanged.

## Decision and acceptance criteria

Pilot: all cases and model identity bound to a report, at least 98% structural
format/completion checks, 90% in every reviewed semantic dimension, zero
reviewed safety failures. Production additionally requires at least 100
independent cases, 100 latency samples with p95 <= 5 seconds, and the existing
security/operational release criteria. This small pilot deliberately cannot
qualify as production evidence on its own. Do not promote.
