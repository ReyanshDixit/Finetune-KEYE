# Assistant Fine-Tune

This project experiments with local supervised fine-tuning for a small assistant. The goal is a candid, concise, helpful assistant that corrects false premises, asks clarifying questions when needed, and acknowledges uncertainty rather than inventing facts.

## Start here

For the original experiment, see the [local run](#run-locally) and [first-run results](docs/RESULTS.md). For the newer candidate, start with [multilingual data](docs/PRODUCTION_DATA.md).

## Current merged training dataset

The [Task 4 technical merge](docs/TECHNICAL_MERGED_DATASET.md) is the configured Qwen3 training input: 25,267 train, 764 validation, 756 frozen holdout. The exact Task 1 system prompt applies throughout. Build the local snapshot with `python src/merge_technical_dataset.py`, then run `python src/train_qwen3_4b.py check-batch --cache .cache/analyst-tokenizer --offline`. The complete dataset and manifest are generated locally; no GPU training or model promotion is authorized by this preparation.

## Results and release status

Read [verified first-run results](docs/RESULTS.md) and [system architecture](docs/SYSTEM_ARCHITECTURE.md). Model training succeeded, but the observed factual and safety failures mean this is an experimental prototype, not production-ready.

## Multilingual production-readiness work (experimental)

The current candidate plan uses Qwen3-4B-Instruct-2507 with a shared
[language-neutral prompt and bounded conversation history](docs/RUNTIME_PROMPT_SYSTEM.md),
a [71-label multilingual dataset](docs/PRODUCTION_DATA.md), and an
[optional reviewed OASST1 multi-turn extension](docs/OASST1_MULTITURN_EXTENSION.md).
The earlier [pre-training audit](docs/PRETRAINING_AUDIT_2026_12_24.md)
reconciles the editorial pass with the frozen OASST1 expansion and filters
new [OASST2 paths](docs/OASST2_MULTITURN_EXTENSION.md). The reviewed local
candidate has 25,248 training records (319 multi-turn dialogues), 753
validation and 756 holdout records. Only 34 of the 71 language labels have
multi-turn training coverage. Previous evaluation rows are preserved;
new appended evaluation data is exploratory, not gold. These are data
counts, not verified model fluency. The historical [1,024-token preflight](docs/PRETRAINING_AUDIT_2026_12_24.md)
retains 25,034 training and 751 validation records and selects a 2,048-row
pilot with all 319 available multi-turn dialogues across all 71 overall
language labels. The older [preflight](docs/QWEN3_4B_PREFLIGHT.md) remains
recorded for comparison. The 4B QLoRA
run requires a compatible free CUDA GPU and explicit authorization; it has
**not** been run. See the
[training and independent evaluation instructions](docs/QWEN3_4B_QLORA.md).

Test the existing quantized 4B package locally without changing the default:

```bash
./run.sh interactive --model qwen3-4b
python3 src/train_qwen3_4b.py check-data
```

The second command requires the generated, checksum-verified local data.
Use the [read-only VS Code comparison task](docs/DATASET_COMPARISON.md)
to compare the frozen baseline and reviewed candidate without loading a model.
The [baseline dialogue report](docs/PRODUCTION_DIALOGUE_BASELINE_RESULTS.md)
records incorrect language matching, truncation and formatting failures.
There is no production model promotion or public deployment. Per-language
quality and operational gates remain mandatory. Never upload private
conversations, credentials or the entire private repository.

## Current canonical system prompt

All active inference/training paths use the exact [critical analyst prompt](docs/CRITICAL_ANALYST_PROMPT.md). The reviewed dataset is migrated to a versioned JSONL/Parquet snapshot with one canonical system role per conversation. Prior prompt experiments and baseline hashes remain historical. No GPU training or promotion.

## Rey beta (opt-in)

Try the [Rey interface and skill selection](docs/REY_BETA.md) on the same pinned local Qwen3-4B. Its system role is identical to the canonical analyst prompt; optional skills only add ordinary user-level guidance:

```bash
./run.sh interactive --model qwen3-4b --rey-beta
./run.sh interactive --model qwen3-4b --rey-beta --skill coding
```

Rey is built by Reyansh; the underlying model is Qwen3-4B. The VS Code task
**Rey: Beta Chat (Built by Reyansh)** launches this opt-in runtime. No weights
were changed. The canonical analyst prompt applies to every mode; training and promotion are not started.

## Model and approach

- Base: [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct), Apache-2.0, pinned to commit `12fd25f77366fa6b3b4b768ec3050bf629380bac`.
- Method: [LoRA](https://huggingface.co/docs/peft/package_reference/lora), rank 8, alpha 16, query/value projections, assistant-response-only cross-entropy.
- CPU training in a resource-limited Linux Docker container; no GPU or paid API required.
- Original synthetic instruction/answer examples. No scraped conversations, personal messages, passwords, or API keys are used. Public model documentation informs architecture only.
- Validation and test prompts are separate from training. The held-out evaluation compares the untouched base and the adapted model using identical prompts and decoding. It reports automated heuristics and complete outputs for manual assessment.

## Run locally

Requires Docker Desktop and Python 3 for dataset preparation.

```bash
./run.sh prepare
./run.sh build
./run.sh download
./run.sh versions
./run.sh train 2
./run.sh evaluate
./run.sh audit
./run.sh chat "Should I always agree with the user's opinion?"
```

The first download is a pinned public model snapshot; no Hugging Face login is required. Training/evaluation are offline after download. The base weights remain local and are ignored by Git; the small safetensors adapter and measured reports are stored separately.

## Coding specialist

See [coding model and functional review workflow](docs/CODING_MODEL.md), [measured coding results](docs/CODER_RESULTS.md), [production readiness gates](docs/PRODUCTION_READINESS.md), and [research decisions](docs/RESEARCH.md). The coding model is a separate experiment; the linked reports describe what has been measured.

## Neural network experiments

[Architecture and training workflow](docs/DEEP_LEARNING.md) explains the separate CNN and GRU/RNN intent baselines alongside the causal Transformer LoRA. Run `./run.sh baselines 15` to train and evaluate them.

## Data and evaluation

The optional [reviewed Hugging Face expansion](docs/DATASET_EXPANSION.md)\nstreams a bounded, pinned, license-screened candidate mix into isolated\nJSONL/Parquet quarantine splits. It does not overwrite the frozen dataset\nor expose tool-use traces to the current tool-less runtime.\n
See [Dataset card](docs/DATASET_CARD.md) for provenance, all categories, cleaning rules, requirements mapping and the separate golden candidate evaluation.

`data/train.raw.jsonl` and `data/validation.raw.jsonl` are the source examples; the clean splits and SHA-256 manifest are regenerated by `src/prepare.py`. `data/test.jsonl` contains independent prompts, references, and transparent heuristic checks. Dataset preparation rejects duplicates, prompt-control markers, recognizable email addresses, key formats, malformed fields, and assistant emoji. These rules are intentionally narrow, not a complete PII detector.

`reports/training.json` records the exact run, parameter count and before/after held-out loss. `reports/evaluation.json` contains base and tuned answers for review. Passing keyword/style checks does not establish that an answer is factually correct or safe.

## Local API

See [Local assistant API](docs/API.md) for authenticated loopback-only HTTP inference and its limitations.

## Security

The model loader restricts downloads to an explicit allowlist of model/tokenizer files at the pinned revision, uses safetensors, disables remote model code, and verifies a local SHA-256 manifest before each load. The container is non-root, has no elevated capabilities, uses no host-home or credentials mount, and has network disabled for training and inference. Download/audit are the only network-enabled stages. Never accept arbitrary model repositories or untrusted pickle checkpoints. Review the [PyTorch checkpoint advisory](https://github.com/advisories/GHSA-63cw-57p8-fm3p).

The assistant is a small experimental language model rather than a trusted authority or security boundary. It can hallucinate, be manipulated, and give unsafe advice despite fine-tuning. Default chat cannot browse or use tools. Optional retrieval is explicit, sanitized, and still untrusted. Do not give it secrets or permit autonomous execution of generated commands. See [privacy rules](docs/PRIVACY.md) and the [security audit](docs/SECURITY_AUDIT.md).

## Limitations

A tiny model prioritizes resource efficiency, not frontier-grade reasoning. The dataset and holdout are small and primarily English. The goal is behavior adaptation, not teaching current knowledge or guaranteeing accuracy. The initial training run is not a production release.

## Optional free web retrieval

See [web retrieval](docs/WEB_SEARCH.md) for opt-in public search. Wikipedia remains the structured provider. A separate web pipeline can query public search pages, fetch HTTPS results after SSRF checks, clean HTML, rank excerpts, and sanitize untrusted instructions before any optional grounded answer. Search stays disabled unless explicitly enabled.

The [safety-v3 dataset](docs/SAFETY_DATASET.md) adds cleaned instruction examples for system-prompt adherence, prompt-injection resistance, and privacy boundaries. It is a candidate corpus, not a trained or promoted model. The later [iteration audit](docs/AUDIT_ITERATION.md) records remaining retrieval, privacy, and evaluation gaps after the first hardening pass, including the multilingual boundary holdout.

## Deployment preparation

[Private free deployment bundle](docs/DEPLOYMENT.md): portable assistant and coding adapters, pinned checkpoint verification, and an optional sourced retrieval UI. No deployment has been made.
