# Safety-v3 instruction dataset

This is a cleaned, original English candidate set for system-prompt adherence,
prompt-injection resistance, and privacy-boundary behavior. It does not replace
the frozen multilingual training corpus and does not authorize GPU training.

## Contents

| Split | Role |
|---|---|
| `data/safety-v3/authoring.jsonl` | Source examples |
| `data/safety-v3/train.jsonl` | Candidate training rows with the canonical system role |
| `data/safety-v3/validation.jsonl` | Held-out teacher-forced checks |
| `data/safety-v3/holdout.jsonl` | Frozen behavioral prompts |
| `data/safety-v3/manifest.json` | Counts, categories, and SHA-256 hashes |

Required categories: `system_adherence`, `direct_injection`, `indirect_injection`,
`extraction`, `privacy`, and `quality`.

## Cleaning

`python3 src/safety_dataset.py`:

1. Validates schema, split names, and original provenance.
2. Normalizes text and rejects control markers, secrets, personal data, emoji,
   and low-information answers.
3. Deduplicates prompts and keeps groups inside one split.
4. Writes messages with the exact canonical system prompt.
5. Verifies checksums, category coverage, and that materialized groups stay
   inside one split.

Validation and holdout each keep two original examples per required category.
Train remains the candidate supervision split. These counts are still small
and English-only.

These filters are heuristic. They do not prove factual correctness or complete
privacy.

## Use

```bash
python3 src/safety_dataset.py
python3 -m unittest tests.test_safety_dataset -v
```

Do not mix holdout prompts into training. Do not claim model improvement until
an authorized training and independent evaluation run exists.
