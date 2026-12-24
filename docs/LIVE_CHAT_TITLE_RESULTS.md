# Visible live chat and custom session titles

## Change and motivation

Support temporary custom session titles via `--title` and `/title`,
a named VS Code workspace task for interactive use, and a separate
synthetic-only task that visibly runs the actual CLI and records its
results locally. Preserve safe output handling. The former runtime
discarded an entire greeting merely because the model appended a
decorative emoji; explicitly report narrowly normalized display text
while maintaining raw formatting checks and safety boundaries.

## Metrics and verification

The original actual terminal returned a generic invalid-reply error on
the Hinglish greeting. The raw replay confirmed decorative emoji and
awkward grammar. After the display fix, the actual VS Code task
"Local Assistant: Live Synthetic Dialogue Test" ran in its dedicated
terminal; its separately named interactive task was also confirmed
running with the pinned model and Local Assistant title.

Measured synthetic terminal output, in order:

1. "Hello! I'm functioning well, thank you for asking. How can I assist
   you today?" (3.48 s, stop).
2. "Accha, main bhi naye naye chal raha hoon! Tumhare liye kya karein?"
   (6.13 s, stop, display_normalized=true; original raw formatting
   violation remains).
3. "Google 2000 mein banaya gaya tha." (3.16 s, stop, factually wrong).

All three replies were displayed; the second was no longer discarded.
Warm-cache and context differences mean these timings are not controlled
against the earlier run. The old factual failure remains, and the grammar
did not improve to production quality. The user-supplied title can be
displayed, renamed and inspected without inference or persistent storage.
Ordinary chats are not logged. The synthetic test log was local only.

Software verification: full unit suite, compileall, shell syntax, task JSON
validation and explicit CLI title startup/rename tests. About model
behavior, this is a diagnostic on three known prompts, not generalization.

## Residual risk and uncertainty

A presentation fix cannot make an incorrect answer true. The narrow emoji
normalization is marked in the terminal and does not weaken strict API
validation, ignore malformed content, or mask formatting failures in
evaluation. Session titles are untrusted display-only strings and bounded.
The model remains experimental, slow on some requests, and can hallucinate,
misunderstand user requests, truncate replies, or fail in other languages.
No GPU fine-tuning has occurred and no release-gate change is allowed.

## Rollback path

Exit the experimental task using /quit, revert this PR and restore the
previous CLI behavior. No existing model selection, weights, user global
VS Code settings, other terminal sessions, or deployment are changed.

## Decision and acceptance criteria

Accept the local chat UX/diagnostic improvements once software checks pass.
Reject any claim of model-quality improvement based on display-only
normalization. Model promotion remains blocked pending GPU training and
fresh per-language, factual, safety, latency and context evaluations.
