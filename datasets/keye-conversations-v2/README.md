# KEYE conversations v2

I authored 70 small synthetic dialogues for a controlled experiment. The pilot never saw this snapshot. The text in seed.jsonl contains complete user/assistant pairs and split membership. The builder uses the exact `keye-mentor-v1` system role from src/prompt_system.py once. It writes only new directories. The manifest fingerprints both builds and lists languages and task counts.

| Build | Train | Validation | Smoke holdout |
| --- | ---: | ---: | ---: |
| Public seed | 54 | 8 | 8 |
| Private reviewed ZIP plus seed | 25,317 | 772 | 8 |

The original 756-dialogue holdout remains byte-identical inside the original ZIP. Its hash starts with `6a1370bb`. I keep it outside both outputs. The three-way evaluator verifies the original bytes and discards the historical system role in memory before applying one identical prompt to each variant. The eight smoke dialogues cannot establish release quality. The 151 regression and 24 generalization cases in eval/keye-v1 are separate and excluded from training. The earlier persona examples are excluded too.

## Provenance and limits

- `keye-original/v2` is newly written project material. I grant no additional redistribution rights here. It covers identity, reasoning, corrections, technical tasks, uncertainty and defensive responses. No personal conversations were used.
- `keye-reference/<id>` maps to [the reference index](../../config/keye-references.json). Each record has an upstream URL, immutable revision, UTC retrieval time, source SHA-256 and MIT or Apache-2.0 license. These are original explanations, not copied source files. The 20 training examples concern protocol discovery, PEFT, quantization, templates, caching, supervised training, preferences and export.
- The optional private build requires the exact reviewed pilot manifest and technical provenance. It retains the pilot's source labels and original license obligations. See [the original data record](../../docs/TECHNICAL_MERGED_DATASET.md). I publish no imported examples, source archive or private generations. Keep private outputs in .cache or runs.
- I normalized individual user turns with NFKC, case folding and collapsed whitespace. The builder checks every role, group, reserved marker, tested wrapper, new prompt and known evaluation prompt. It rejects privacy findings in the seed and quarantines complete imported training or validation groups with a match. Four imported training groups matched the street address pattern. Their hashed IDs are in the manifest. These may be false positives. I verified that the remaining 25,317 training and 772 validation rows produced zero findings on non-system content. The pilot ZIP is unchanged. A separate test checks existing tracked validation and holdout files. This detects exact normalized collisions only. Paraphrases, subtle errors and stale facts require individual review.
- Only four of 54 training dialogues are multi-turn. English accounts for 41. Hindi, Hinglish, Spanish, French and Japanese coverage is small. The archive remains heavily skewed toward Aya. Reference retrieval overlaps some training topics. Evaluate direct and retrieval-assisted generation separately. The extra validation rows and changed system prompt make historical loss comparisons descriptive only.

## Verification

```sh
python training/keye_snapshot.py --output .cache/keye-v2-seed
python -m unittest discover -s training -v
python src/train_qwen3_4b.py check-data --data .cache/keye-v2-seed
python src/train_qwen3_4b.py check-tokenizer --data .cache/keye-v2-seed --max-length 2048
python src/train_qwen3_4b.py check-batch --data .cache/keye-v2-seed --max-length 2048 --offline
```

For the candidate use the [private build and GPU commands](../../reports/runtime/keye-v1-release.md). The seed alone is for inspection and CPU checks.
