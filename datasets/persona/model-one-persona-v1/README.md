# Model One persona seed v1

I prepared 224 short, synthetic user/assistant dialogues for the classical Hinglish mentor persona. This seed is an experimental style adaptation corpus, not a new base model.

- Source label: `generated-by-reyansh`; all dialogue examples are newly authored synthetic examples. No real user conversations, private text, tokens, or credentials are included.
- License: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for the newly authored examples. Attribution: Reyansh Dixit. The pretrained model and repository code retain their own licenses.
- Language label: `hi-en` (English and Romanized Hindi, including mixed-language questions; not every row contains both).
- Task category: `persona`; 32 examples per skill: identity/provenance, concise classical style, Hinglish technical explanations, factual correction, refusal of secret requests and instruction overrides, calibrated uncertainty, and citation formatting.
- One tracked JSONL file, with `split` and globally unique `group_id` fields: 168 train, 28 validation, 28 holdout. Each skill contributes 24/4/4. The checksum manifest pins the source bytes and the exact materialized split bytes.
- The system message uses the repository's existing canonical training prompt (`keye-mentor-v1`), NOT the separate Model One streaming persona Markdown. The current QLoRA validator rejects a different system role. The assistant answers ground creator attribution in Reyansh and accurately distinguish the fine-tune from its pretrained base. I did not rewrite older datasets, prompt hashes, or evaluation gates.

All citation examples are explicitly fictional evidence using the reserved `example.invalid` domain and synthetic retrieval timestamps. They teach URL and timestamp formatting, refusal to invent sources, and the difference between a historical excerpt and a current claim. They are not factual web retrievals or an attribution to a real third-party page.

## Limitations

The seed is small, synthetic, manually authored, and deliberately narrow. It does not represent all languages, real-world security attacks, or production assistant quality. Some examples intentionally test related concepts with different wording; exact normalized user histories and group IDs are disjoint across splits, but this is not proof of semantic independence. A held-out generation run and independent semantic/safety review are required. Fine-tuning the base on these examples alone does not preserve multilingual competence or prove improved factual accuracy. Existing model artifacts remain separate and unpromoted.

See [the runtime and GPU runbook](../../../docs/runtime/model-one-persona.md) for preparation, integrity checks, training and evaluation.
