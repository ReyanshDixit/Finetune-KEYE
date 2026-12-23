# Qwen3 preference optimization

Pilot: 26 training and 4 validation contrasts authored by ChatGPT as a teacher.
Pairs are synthetic preferences, not human annotation, not outputs sampled from
an external teacher API, and not proof of quality. The dataset targets greetings,
language switching, contextual follow-ups, factual corrections, uncertainty, safe
password advice and response formatting. No private conversation corpus is sent
to an external teacher. Existing held-out prompts are excluded by normalized
exact comparison; this does not prove semantic independence.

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
