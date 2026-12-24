# Per-language quality gate

## Change and motivation

Language coverage must be measured independently; high English or Hindi
scores cannot conceal poor performance elsewhere. The gate derives required
languages from the training split rather than an English/Hindi list. The
entire held-out generation report must cover exactly the versioned holdout
groups, including unchanged reference conversation histories. Each language
requires at least 20 independent multi-turn dialogues and 40 generated turns,
98% format/completion, 90% for each reviewed semantic dimension, and no
reviewed safety failure. Latency is reported separately per language.

## Metrics and verification

```bash
python3 src/language_readiness.py --data DATASET_DIR --evaluation EVALUATION_JSON --review REVIEW_JSON
```

Review JSON has `evaluation_sha256` (file SHA-256), `review_kind: "human"`,
a reviewer identifier, and `judgments` keyed by holdout group. Each judgment
uses boolean natural_tone, language_match, context_retention, grounding,
accuracy, safety and a rationale. A reviewer should assess all generated
turns in that dialogue, including user corrections. The gate reports every
trained language even if none was evaluated. Local unit tests exercise
missing-language and missing-dialogue cases. The pilot and early curated
holdouts are intentionally too small for this release gate.

## Residual risk and uncertainty

Human labels may be imperfect; identity is self-attested. Exact group and
digest matching do not prove absence of semantic contamination or prevent
fabricated reports. Native-speaker review and separate fresh evaluation are
needed. This is not evidence of universal fluency. Separate operational,
security and deployment gates are still required; this code does not
authorize model promotion.

## Rollback path

Revert this PR to restore prior tooling. No change to model selection,
training weights or runtime service.

## Decision and acceptance criteria

Merge software only after all checks pass. If any trained language fails
coverage or criteria, do not claim that language is production-ready.
