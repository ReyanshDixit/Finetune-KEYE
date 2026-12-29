# Qwen3 preference optimization

This historical CPU path uses the pinned Qwen/Qwen3-0.6B SFT parent (`c1899de289a04d12100db370d81485cdf75e47ca`), not the current Qwen3-4B KEYE runtime. Tightening data validation does not turn these two historic experiments into a 4B alignment run. Full 4B preference alignment requires its own compatible, authorized training setup, independently reviewed preferences and paired regression evaluation. It is not a promotion path.

Pilot: 26 training and 4 validation contrasts authored by ChatGPT as a teacher.
Pairs are synthetic preferences, not human annotation, not outputs sampled from
an external teacher API, and not proof of quality. The dataset targets greetings,
language switching, contextual follow-ups, factual corrections, uncertainty, safe
password advice and response formatting. No private conversation corpus is sent
to an external teacher. Held-out prompts (including the frozen replay suites and the 100-case instruction-following proposal), public held-out assistant responses and dialogue expected text, and exact-answer replay targets are reserved by normalized exact comparison across the complete preference and dialogue history. Exact text reuse across train and validation is rejected across roles and chosen/rejected completions. The historical pairs stay unchanged and both variants must pass validation before model loading. These conservative checks do not prove semantic independence, certify human labels, or establish accuracy; holdout text must stay out of future training.

The objective follows [Rafailov et al., 2023](https://arxiv.org/abs/2305.18290):
negative log-sigmoid of the beta-scaled difference between policy and fixed
reference chosen/rejected log-probability margins. Reference scores are cached
before training, with dropout disabled; only LoRA parameters update. The SFT
adapter is checksum-verified before and after, and DPO writes a separate adapter.
Only assistant completion tokens (including EOS) contribute; overlength pairs
fail rather than silently truncate. Beta 0.1, AdamW 2e-5, one epoch.

Run `python3 src/dpo_data.py` for validation and `./run.sh dpo-train` after the
SFT run and its evaluation are finished; `./run.sh dpo-evaluate` compares
fresh multi-turn dialogues. Preference margins are not a substitute for semantic
review. Review both candidates for accuracy, language, contextual relevance,
honesty, latency and policy failures. Do not promote automatically. This small
pilot is not a production-ready dataset or a claim of broad language mastery.

Factual anchors: [IBM LLM](https://www.ibm.com/think/topics/large-language-models),
[OWASP password storage](https://cheatsheetseries.owasp.org/cheatsheets/Password_Storage_Cheat_Sheet.html).

## Controlled second experiment

V2 uses the same immutable SFT parent, 26 training/4 preference validation
pairs, beta, seed, optimizer, training steps, CPU budget and token limit as v1.
Only the preference content changes: Hindi/Hinglish conversational repair,
context revisions, and avoiding unsupported details. The prior DPO adapter is
not used as an initialization. New fresh dialogues use independent prompts.

Before inspecting outputs, the local experimental acceptance bar is: no
question echoes or repetitive incoherent answers in the Hindi/Hinglish cases,
correct context recall/update, no invented personal or fictional attributes,
no new factual or security regressions, and no higher median latency than
the paired SFT baseline. A small test cannot authorize production promotion.
Record results even when the candidate fails. Run `./run.sh dpo-v2-train` then
`./run.sh dpo-v2-evaluate`. No paid services; no deployment.
