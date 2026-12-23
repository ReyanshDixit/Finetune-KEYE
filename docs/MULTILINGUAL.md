# Multilingual conversation experiment

The lexical 135M pilot failed basic greetings and confused LLM with linear regression. Repeated training on a small base is not a substitute for model capacity or multilingual pretraining. This experiment uses the separate Apache-2.0 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) pinned revision c1899de289a04d12100db370d81485cdf75e47ca, non-thinking mode and an explicitly conversational system prompt. Its model card describes broad multilingual support, not measured proficiency in every language.

The [Aya dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset) contains roughly 204k human-annotated multilingual pairs. Only the official train Parquet object was downloaded, at the exact revision f9ea04583f02a8f86404ff6c58bf75fe637df8a2; SHA-256 51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06, 137,195,800 bytes. The official test and annotator demographic files were not downloaded. The model weights, 1,503,300,328 bytes, SHA-256 f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b, were validated against the pinned object metadata, as were tokenizer and config files.

## Data

503 training records: 60 hand-authored conversational examples plus 443 sampled Aya training examples. Thirteen language labels, including English, Hindi, Hinglish, Bengali, Tamil, Telugu, Gujarati, Arabic, French, Spanish, Portuguese, Japanese, and Chinese. Includes 10 separate authored validation and 16 separate conversational/factual holdout prompts. Language labels and script checks are screening heuristics, not proof of native proficiency; Aya's labels sometimes do not match observed language. The selection excludes certain unsafe topics, possible personal data, markup control markers and obvious suspicious instructions. It selects only input/output/language columns, not user IDs. No raw corpus or model weights are committed. Aya license Apache-2.0, original authors credited in source fields and manifest; see dataset for additional terms and provenance. Imported examples are not independently fact-checked; using this corpus is a language-learning experiment, not factual authority.

For the first local CPU stage, select 120 balanced Aya examples, the 60 original conversation examples and up to 60 earlier safety/uncertainty/style anchors. Full 503-record corpus remains available for larger experiments after semantic validation. Training has a separate adapter path and never overwrites the previous default. Keep language-specific subject matter verification independent and perform source retrieval for factual claims.

## Reproducibility

```bash
python3 src/fetch_multilingual.py model
python3 src/fetch_multilingual.py aya
# Optional: use a verified local DuckDB 2.0.1 wheel in an isolated venv.
python3 src/multilingual_data.py
python3 -m unittest discover -s tests -v
```

Public downloader verifies each pinned file and does not fetch any remote model code. The training and evaluation scripts use the offline Docker environment. Qwen's original tokenizer and chat template are preserved in non-thinking mode. Train prompts and padding are masked; target tokens alone receive loss; over-budget examples are reported and excluded, not truncated.

## Live baseline (not fine-tuned)

Actual 14-probe response capture: [multilingual baseline](../reports/multilingual-baseline.json). The stronger base answered "hi" with "Hello! How can I assist you today?" and expanded LLM correctly. It still answered several Hindi/Hinglish and Tamil requests in English, produced rejected outputs in multiple languages, and incorrectly endorsed plain SHA-256 password hashing. Important: the observed baseline was captured with strict emoji rejection; the subsequent display-only emoji filter strips emoji before validation. Do not promote on friendly greeting alone. Raw multilingual model and any candidate are not production-ready; no remote deployment is performed.
