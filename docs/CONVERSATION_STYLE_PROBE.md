# Live conversational style probe

## Change and motivation

The local 4B terminal accepted an English greeting, rejected the following
Hinglish greeting due to a decorative emoji, and misunderstood the request
for a one-line Google founding date. Isolate whether an additional
style/format instruction fixes these failures, holding the model and
generation settings constant. Fixed prior history is reused so this
exploratory probe does not test an entire candidate conversation.

## Metrics and verification

The actual interactive terminal produced:

- "Hi, how are you?" -> "Hello! I'm functioning well, thank you for asking.
  How can I assist you today?" Complete, 17.79 seconds.
- "Accha, Hinglish mein batao tum kaise ho?" -> generic invalid-reply
  error. Identical raw replay produced "Accha! Main bahut naya hai, lekin
  khush hoon. Tum kaise ho?" followed by a decorative emoji; stop, 26 tokens.
  This violated the raw formatting policy.
- "Google kab bana? Ek line mein jawab do." -> "Google ne koi ek line mein
  nahi banaya." Complete, 2.47 seconds, fact not answered.

Run `python3 src/conversation_style_probe.py` (exit 0).
The actual generated results are in
[conversation-style-probe.json](../reports/conversation-style-probe.json).
Same pinned quantized model, greedy temperature, seed 42, 128 generation
tokens, 4096 context, and four threads. Only an appended system-prompt
instruction changed. The new English greeting was somewhat more natural,
but the Hinglish answer retained awkward grammar and a decorative emoji,
and the factual answer claimed the wrong year (2000 instead of 1998).
All three ended with stop; the raw formatting pass count remained 2/3.

## Residual risk and uncertainty

These are three selected failures, not independent validation or an
assessment of all languages. Qualitative review is not native-speaker
or human-gold evaluation. New latency includes possible warm-cache and
load differences; no speed claim. Formatting normalization cannot improve
grammar or factual accuracy. This prompt variant did not solve the target
quality issues. The user explicitly wants the model tested interactively;
the shell session was verified, but this probe does not claim the VS Code
integrated terminal captured the model response.

## Rollback path

No model weights, default model selection, system prompt or deployment
were changed. Revert the report/test PR independently if needed.

## Decision and acceptance criteria

REJECT appended prompt as a candidate improvement. Preserve the baseline
prompt. Targeted chat UX improvements and supervised 4B training are
separate. Continue evaluating factual correctness, natural language,
context recall, safety and completion before any production promotion.
