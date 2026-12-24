# Production multilingual candidate dataset

## Change and motivation

Earlier multilingual trials used a narrow, mostly single-turn training sample. This build broadens language coverage without duplicating rows or copying the user's private conversations. It deliberately distinguishes **instruction records** from **multi-turn dialogue records**. The original dialogues teach context correction, language switching, concise explanations, uncertainty, instruction priority, and honest capability boundaries. The third-party examples teach broader instruction following; they are not presented as multi-turn dialogue.

Run locally using the pinned Aya reader environment and its previously verified train parquet:

```sh
python src/fetch_multilingual.py aya
.cache/aya-venv/bin/python src/production_data.py
```

The reader is DuckDB 2.0.1, as recorded in `.cache/aya-reader-requirements.txt` in the local setup. Use the same pinned version for reproduction. The builder verifies the published training-file SHA-256 before loading, only requests columns containing input, target and language code, and disables automatic DuckDB extension installation. Override `--aya-file` or `--output-dir` if necessary. Output must not already exist. The default output is the ignored `.cache/datasets/production-multilingual` directory; the original dataset and generated Aya-containing JSONL are not committed.

The published files are canonical JSONL with `messages` alternating user/assistant roles, `group_id`, `language`, `category`, and `source`. Aya records additionally include the license, source language code, immutable revision and hash of the unnormalized original input/target pair. The original, synthetic dialogues in `data/production/dialogues.jsonl` do not contain private user conversations and have assigned scenario group IDs and predetermined splits.

Six additional train-only synthetic dialogues in English and Hinglish cover everyday guidance, correction, and context. The checked-in build report and earlier generated artifacts predate these additions; rebuild the dataset to include them.

One manually reviewed English, four-message conversation from [OpenAssistant/oasst1](https://huggingface.co/datasets/OpenAssistant/oasst1) is included in the curated training split. The source train file is pinned at revision `ce64ff01fbdce79f3e2113de946700d16c591d32`; the dataset is distributed under Apache-2.0. The conversation text is retained as published, with its message IDs and source metadata recorded in the row. It was selected from 19 reviewed candidates for a task-list clarification exchange; other candidates were excluded for safety, accuracy, or relevance concerns. This narrow manual review is not a guarantee of quality or safety, and adding the row is not a model evaluation.

The source thread was flattened into alternating role/content messages and assigned local group, category, and split fields. A copy of the license is included at `data/production/OASST1_LICENSE.txt`.

## Metrics and verification

Pinned source: [CohereLabs/aya_dataset](https://huggingface.co/datasets/CohereLabs/aya_dataset/tree/f9ea04583f02a8f86404ff6c58bf75fe637df8a2), revision `f9ea04583f02a8f86404ff6c58bf75fe637df8a2`, Apache-2.0. Only original-annotation rows from its official train parquet are eligible; the train file SHA-256 is `51baa85043b569ba117f41516b32d1b0e4e2647fb203a08933f98a556fb1fb06`. The official test file is not fetched or used. Maximum 600 Aya examples per source language in the training partition; up to 10 unique validation and 10 unique held-out records are separately reserved from the official train file for each language. Low-resource languages preserve training samples before reserving smaller evaluation sets. Chinese simplified/traditional records share the source code zho, and Arabic dialect labels keep separate source codes.

Select rows by script-presence, bounded lengths, conservative PII/secret/contact and unsafe-topic heuristics, and normalized non-echo checks. Every normalized prompt and complete dialogue must be disjoint across splits; variants in one curated scenario group may never cross splits. Legacy benchmark prompts and the independent production dialogue prompts are excluded; the latter is parsed as literal Python data without importing its evaluator. The test suite verifies deterministic split partitioning, duplicate and group leakage, metadata restrictions, reserved prompts, script presence, and hash reproducibility on fixtures.

See `reports/production-data-build.json` for actual record counts, per-language groups, multi-turn coverage, source-language counts, and output SHA-256 digests. A later commit adding benchmark prompts may change the exact exclusion set and resulting hashes; reproduce at the recorded source version. Holdout references are not inputs to training. The curated holdout is not a replacement for the separate confirmatory dialogue benchmark.

## Residual risk and uncertainty

- Script presence is not language identification or a substitute for native-speaker review. Arabic dialects share a script, Latin-script languages share an alphabet, and annotation language can differ from the answer language. A language being represented does not establish fluency.
- Aya original annotations may contain factual errors, cultural biases, copied text, unexpected personal information, unsafe requests in non-English languages, or templated paraphrases. The filter cannot establish semantic quality, exhaustive privacy, factual correctness or document-level provenance. A qualified multilingual review is necessary before release-level claims. Do not upload the private checkout or raw corpus to another service.
- There are substantially fewer real multi-turn dialogues than instruction records, and multi-turn coverage spans fewer languages than instruction coverage. Do not report the sum of these two categories as multi-turn training data. The small per-language evaluation subsets are diagnostic, not statistically sufficient for production certification. Use separate curated dialogue sampling and compare it to a fixed baseline; avoid blind overweighting or duplication.
- Normalized whole-prompt/group disjointness does not prove semantic paraphrase independence or absence of model pretraining contamination. Aya held-out rows come from the same original train corpus and may be correlated with training rows. The source corpus lacks adequate topic metadata for semantic topic grouping.
- This work prepares data, not model weights; no fine-tuning, capability gain, or promotion is established by a successful build or unit test.

## Rollback path

The new dataset is isolated from the existing multilingual and DPO datasets. Keep their current manifests and model registry unchanged. To stop this experiment, discard its local generated output and use the previous verified data pipeline. Revert this dataset PR independently if needed. Never switch the default model solely because a dataset build succeeds.

## Decision and acceptance criteria

Accept only the reproducible data pipeline when tests and source/split checks pass. Treat the dataset as a candidate requiring semantic quality review. Validate a stronger model with the separately held-out dialogue benchmark, per-language actual responses, safety, factual accuracy, natural tone, context retention and latency before any model promotion. A training improvement must not be inferred from data volume or passing software tests.
