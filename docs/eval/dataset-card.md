# Dataset card: multilingual-v1

## Sources

`datasets/multilingual-v1` is a frozen Phase 1 slice built from records already checked into this repository. No private chats, credentials, or newly downloaded corpora were added.

| Source path | Role | License |
| --- | --- | --- |
| `data/multilingual/train.jsonl`, `validation.jsonl`, `aya-selected.jsonl` | Multilingual instruction and conversation | Aya rows: Apache-2.0, revision `f9ea04583f02a8f86404ff6c58bf75fe637df8a2`. Original conversation rows: authored for this project. |
| `data/quality-v2/train.jsonl`, `validation.jsonl` | English quality, correction, and safety-adjacent instructions | Original synthetic |
| `data/train.jsonl`, `data/validation.jsonl` | Original English assistant behavior | Original synthetic |
| `data/coding/train.jsonl`, `validation.jsonl`, `scenarios.jsonl`, `mbpp-selected.jsonl` | Coding write/review tasks | Original scenarios; MBPP subset CC-BY-4.0, revision `f82046ba5aabbbb427dbfd38a254d26bff08b533` |
| `data/production/dialogues.jsonl` | Multi-turn English and Hinglish dialogues, last user/assistant turn kept | Original synthetic; holdout split excluded |
| `data/safety-v3/train.jsonl`, `validation.jsonl` | System adherence, injection, and privacy boundaries | Original |

Existing frozen evaluation files were used only as an exclusion list: `data/multilingual/holdout.jsonl`, `data/quality-v2/holdout.jsonl`, `data/test.jsonl`, `data/golden.jsonl`, `data/coding/test.jsonl`, `data/safety-v3/holdout.jsonl`, `data/multilingual/safety-holdout.jsonl`, `data/quality-v2/injection-holdout.jsonl`, and production dialogue holdout turns.

## Collection method

`python3 datasets/curate.py` loads the source files above, maps each record to `prompt` and `answer`, drops empty pairs, and removes any prompt that already appears in a frozen evaluation file. Remaining rows are casefolded, whitespace-collapsed, and deduplicated on normalized prompt plus answer. The unique set is stratified by `(language, category)` with seed 42 and capped at 1,000 examples. A 20% holdout is then frozen by prompt group so the same normalized prompt cannot land in both splits. SHA-256 checksums for `train.jsonl`, `holdout.jsonl`, and the combined payload are stored in `datasets/multilingual-v1/manifest.json`.

The leakage check is:

```bash
python3 datasets/check_leakage.py --dataset datasets/multilingual-v1
```

It exits non-zero if any holdout prompt or prompt-answer pair appears in train, or if the two paths resolve to the same file.

## Known limitations

- Language labels come from the source files. Script presence is not native-speaker review, and some Aya labels do not match the observed language.
- English is over-represented because quality, coding, and safety sources are English.
- Several language labels have a single example, so they may appear only in train.
- Deduplication is exact after normalization. Paraphrases and near-duplicates can remain.
- Pattern screening in the upstream builders is not a guarantee that every private or unsafe string was removed.
- Coding answers include fenced or raw reference solutions. Passing a later functional check on those references is not a model score.
- This card describes a training and evaluation slice. It is not a claim of fluency, safety certification, or production readiness.
