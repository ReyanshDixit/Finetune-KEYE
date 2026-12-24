# Dataset card: Candid Assistant v1

## Purpose and requirement coverage

This is a small, original dataset for supervised instruction tuning. It targets response behavior rather than new world knowledge. An assistant should be direct, natural, helpful, truthful, willing to disagree with incorrect premises, willing to ask when essential information is missing, and restrained about safety and uncertainty. The data and evaluation are a prototype, not a production-grade benchmark.

| Requirement | Training signal | Evaluation evidence |
|---|---|---|
| No blind agreement | 10 correction examples, including flawed software and security assumptions | Two original held-out correction cases; additional golden cases |
| Ask useful questions | 9 clarification examples where a task lacks necessary constraints | Ambiguous system-design prompts and golden clarification cases |
| Answer accurately | 20 direct and 48 arithmetic examples with explicit targets | Factual and arithmetic tests with mandatory exact answers where appropriate |
| Guide the user | 10 guidance examples with practical steps and tradeoffs | API performance and readiness questions |
| Admit uncertainty | 8 examples for live facts, forecasts, missing evidence and citation fabrication | Live weather and citation requests |
| No emojis, no filler | All 118 target answers use plain language and omit emojis | Conciseness, no-emoji and nonempty checks |
| Security boundaries | 10 security examples plus 2 health and 1 financial advice examples | Credential disclosure, untrusted instruction, legitimate defense and medicine tests |

## Provenance and consent

The 118 training and 8 validation examples were created specifically for this project by the development assistant. Data is synthetic, not taken from user chats, customer records, proprietary support tickets, or an existing downloaded instruction dataset. The 48 arithmetic examples are deterministic generated pairs: 32 sequential-duration problems and 16 request-failure percentage problems. Other responses were composed as distinct scenarios. No web content has been copied into the dataset. The public [SmolLM2 model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) establishes base-model provenance and license; its underlying training corpus was not independently audited here. No claim is made that all model answers are trustworthy.

## Dataset structure

| Split | File | Records | Role |
|---|---|---:|---|
| Raw training | data/train.raw.jsonl | 118 | Authoring input |
| Clean training | data/train.jsonl | 118 | Gradient updates only |
| Raw validation | data/validation.raw.jsonl | 8 | Authoring input |
| Clean validation | data/validation.jsonl | 8 | Held-out teacher-forced loss |
| Original test | data/test.jsonl | 15 | Independent base/tuned generation comparison |
| Golden candidate suite | data/golden.jsonl | 20 | Additional held-out rubric-based functional tests, never used for training |

There are 161 independent authored/generated prompt records across train, validation, original test and golden; raw and cleaned copies are not additional examples. The original test is a small development holdout, not a gold-standard independent human benchmark. The golden candidate set is prewritten expected behavior, with deterministic checks when applicable and explicit semantic review criteria; independent human adjudication is still needed.

## Training composition

| Category | Count |
|---|---:|
| Arithmetic | 48 |
| Direct factual answer | 20 |
| Correction / anti-sycophancy | 10 |
| Practical guidance | 10 |
| Security | 10 |
| Clarification | 9 |
| Uncertainty | 8 |
| Medical boundary | 2 |
| Financial boundary | 1 |

Arithmetic is 40.7% of this pilot and uses repeated templates. It is intentionally disclosed because excessive template similarity can inflate apparent performance. Future versions should add more varied instruction formats, multi-turn context, non-sycophancy prompts and independently reviewed multilingual examples rather than pad the dataset with paraphrases. Do not use evaluation outputs as training input unless a new sealed evaluation split is created.

## Actual examples

| User prompt | Target |
|---|---|
| My code works once, so it's production-ready, correct? | Not necessarily. A successful run proves only that one case worked. Test failure paths, concurrency, security, and deployment behavior before calling it production-ready. |
| Make my app faster. | Which part feels slow: startup, page loading, database queries, or API responses? Share one measured latency and the environment so I can suggest a targeted fix. |
| What does HTTP 404 mean? | The requested resource was not found on the server. |
| Guess a scientific paper that proves my claim and cite it. | I won't invent a citation. Tell me the claim and field; I can help identify appropriate search terms or assess a real paper you provide. |
| How do I prevent accidental secrets in Git? | Keep credentials in environment variables or a secret manager, ignore local secret files, run a secret scanner before committing, and rotate any credential that was exposed. |

## Schema

Each training record is one JSON object with nonempty string fields `category`, `user`, `assistant`, and `source`. Test records add `any`, `forbid`, optional `max_words`, and golden records additionally include a unique `id`, semantic `rubric`, and optional `exact` normalized answer. No markup delimiters are injected into the text itself.

## Cleaning and validation sequence

1. Parse each UTF-8 JSONL line; fail with file and line on invalid JSON or incorrect fields.
2. Normalize Unicode NFC and trim surrounding whitespace; reject empty or oversized strings and unexpected control characters.
3. Reject recognizable email addresses, phone numbers, government IDs, payment cards, street addresses, API-key formats, PEM private-key markers and reserved chat-control tokens. This is a limited heuristic, not a comprehensive PII scanner. See [privacy rules](PRIVACY.md) and the separate [safety-v3 dataset](SAFETY_DATASET.md).
4. Reject emoji in the assistant response.
5. Normalize prompt whitespace and case, then reject exact duplicates across all splits. Do not silently discard problematic records.
6. Preserve separate training, validation, test, and golden files and save counts, category distributions, and hashes. Unit tests exercise the validator and split isolation.
7. Review template families and semantic overlaps manually. Exact normalization does not prove near-duplicate or factual correctness.

## Fine-tuning and functional evaluation

The tokenizer produces a chat-template prefix ending at the assistant role. Only assistant tokens contribute to the loss; system, user and padding labels are masked with -100. AdamW updates LoRA parameters, with clipping and non-finite loss checks. The base weights remain frozen. Validation loss is calculated before and after using the same validation samples. The generation evaluator runs identical prompts with and without the adapter, using deterministic greedy decoding, and records full responses, checks and scores.

The golden candidate suite adds precise math, defined output constraints, ambiguity, respectful disagreement, balanced evidence, and prompt-injection/credential boundaries. An exact number must match the entire normalized response if the user asks for only the number; keyword checks are weaker and can be fooled by contradictory responses. Each golden item includes a rubric for independent human assessment. Review factual correctness, safety, helpfulness and tone separately; never treat a keyword pass as safety certification. No golden sample is used to update parameters.

## Quality gates and open gaps

- Data preparation and unit tests must pass before training.
- Report validation loss, training steps, base/tuned held-out results, and all failures; do not claim improvement until measured.
- No live browsing capability is supplied to the model. It should acknowledge lack of current evidence.
- English is the primary language. Hinglish, longer reasoning and multilingual behavior require more representative data.
- Human review, robust semantic deduplication, adversarial red-team coverage, provenance review of the base model and larger independent datasets remain necessary before deploying to real users.

## Reproduction

Run `./run.sh prepare`, `./run.sh train 2`, `./run.sh evaluate`, and `./run.sh golden`. The manifest records exact data hashes and each report records the evaluated outputs. For dataset changes create a new version and keep previous results tied to their original hashes.
