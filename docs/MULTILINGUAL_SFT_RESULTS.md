# Qwen3 multilingual SFT: preliminary evaluation

Checkpoint: Qwen/Qwen3-0.6B (pinned revision in multilingual-training.json).
231 tokenized examples, 116 optimizer steps, 9 overlength examples excluded.
Validation loss decreased from 1.7257 to 1.4217. This is not a semantic score.
The candidate is not promoted.

Sixteen held-out single-turn answers from both base and SFT are preserved
verbatim in reports/multilingual-evaluation.json. Review by ChatGPT, not a human
gold annotation or independent blind evaluation:

- Clear gains: correctly expands LLM as Large Language Model; accurately
  abstains from confirming tomorrow's weather without live access; explains
  why plaintext passwords are unsafe; answers Chinese and Tamil greetings in
  their requested language rather than English.
- Clear regressions or persistent issues: Hindi greeting loops over repeated
  Hindi words; Hinglish neural-network explanation just repeats the question;
  French, Arabic and Japanese greetings echo the user instead of advancing
  the conversation; Spanish reply is awkward; the Hindi file-access reply is
  contradictory. The base falsely claims file access. Neither model reliably
  speaks the user's language or retains context.
- English greeting and Google's founding year are correct. Shorter answers
  are not necessarily better; review factual accuracy and helpfulness.

These questions remain diagnostic holdout, not preference-training examples.
Multi-turn SFT regression and fresh DPO-vs-SFT conversations are separate.
Do not use these results to advertise production readiness.
