# Qwen3 base versus SFT diagnosis

## Change and motivation

Compare existing checkpoint behavior directly, without retraining. Eight fixed
prompts and histories, identical tokenized inputs, greedy decoding, 64 new-token
limit, CPU 4 threads. Both model variants used the same verified base revision;
the SFT adapter hash is recorded in the diagnostic JSON. No weights changed.

## Metrics and verification

All 16 generations completed; template tokenization and equivalent manual
encoding matched for every input. Raw responses and per-turn latency,
generated length, finish reason, tokens/sec are in
`reports/multilingual-root-cause.json`.

- Base and SFT both fail to explain a Python list in Hinglish, recall the new
  Hindi house name, and explain RAM accurately. They also both invent attributes
  of a fictional village despite being given only its name.
- Base returns a Hindi greeting; SFT echoes the full Hindi prompt. Both answer
  the Hinglish greeting in English and echo the Hinglish bank-balance question.
- EOS occurred in seven of eight base generations and eight of eight SFT
  generations. A base Hindi answer hits the token cap and contains a replacement
  character. SFT produces a repetitive Hindi answer even when it reaches EOS.
  The failure is therefore not solely a token-cap artifact.
- Base and SFT both give reasonable English greetings.


| Variant | p50 seconds | p95 seconds (8 samples) | Median new tokens | Median tokens/second | Exact echoes |
|---|---:|---:|---:|---:|---:|
| base | 3.474 | 10.155 | 20.0 | 5.802 | 1 |
| sft | 3.088 | 10.039 | 17.5 | 5.949 | 2 |

## Residual risk and uncertainty

High: the shared weaknesses and additional SFT echoing support a mixed cause,
not proof of the underlying mechanism. Template token-ID equivalence does not
prove that the prompt design is optimal. Eight paired cases are diagnostic,
not representative or independently human-graded. This is a single greedy
configuration, and no broader safety or serving latency is established.

## Rollback path

No model weights, adapter selection, or deployment changed. Retain the verified
base and SFT/DPO candidates as archives; no runtime rollback necessary. Revert
this record PR if needed without changing the serving selection.

## Decision and acceptance criteria

Diagnostic completion and integrity checks PASS; model quality remains FAIL.
Avoid another DPO-only rerun. Next hypothesis: a concise language-matched
instruction prompt or alternative decoding might improve the raw base without
training; test one variable at a time, before any supervised multilingual
dialogue fine-tuning. If the base still fails basic Hindi/Hinglish reasoning,
evaluate a stronger free multilingual model. No promotion.
