# OASST2 train-only editorial pruning

## Change and motivation

Screening through human ratings and lexical rules did not guarantee factual,
instruction-following, code, or conversation quality. Every one of the 60 newly
screened OASST2 training paths was inspected for obvious defects. This is a
conservative editorial review, not external fact verification, native-speaker
certification, human-gold evaluation or evidence of production readiness.
No answer is rewritten. Review decisions are bound to exact group IDs and
SHA-256 of each original serialized row (including terminal newline), and
to parent and screened manifest SHA-256.

## Metrics and verification

41 paths were rejected: e.g., stale population/exchange-rate/budget figures,
unsupported specific recommendations, invalid technical examples, imprecise
science, unsupported medical/legal claims, failed length/format instructions,
or weak context/persona answers. A later correction does not salvage a whole
training path if the earlier assistant response is materially wrong.
19 paths remain (40 assistant turns): Arabic 1, German 1, English 6,
Spanish 1, Italian 1, Portuguese 3, Russian 3, Ukrainian 3.
The source-side 17 validation and 19 holdout additions were **not** manually
certified; they remain exploratory references, not gold correctness labels.

| Dataset | Train | Multi-turn train | Validation | Holdout |
|---|---:|---:|---:|---:|
| Editorial + OASST1 parent | 25,229 | 300 | 736 | 737 |
| OASST2 screened | 25,289 | 360 | 753 | 756 |
| OASST2 reviewed | 25,248 | 319 | 753 | 756 |

34 / 71 language labels have multi-turn training data; unchanged from
the parent. Validation/holdout have 74/77 multi-turn paths in 19 labels
each, but appended references are exploratory. No universal language
fluency claim is justified.

Frozen reviewed manifest SHA-256:
`5f7f7ea31645657fb64dd6c1741ab04a3d476f0bf1800f53366d4dfd3c28ec51`.

```bash
D=.cache/datasets
python src/review_oasst2.py --parent "$D/production-editorial-oasst1-v2" \
  --candidate "$D/production-editorial-oasst2-v2" \
  --review reports/oasst2-train-review.json \
  --output "$D/production-editorial-oasst2-reviewed-v1"
python -m unittest discover -s tests -p 'test_review_oasst2.py' -v
```

Original train prefix, exact retained raw lines and entire screened
validation/holdout bytes were verified. The old evaluation prefixes
remain byte-identical. The input screened and parent directories remain
untouched. The review log contains only group/row hashes, language,
disposition and non-identifying reason. The output manifest retains raw
screening metrics under `oasst2_extension` and final actual pruning counts
under `oasst2_train_review`.

## Residual risk and uncertainty

A retained path may still contain errors, unsupported nuance, bias,
unrecognized privacy information, or non-native phrasing. Source ratings
plus conservative editorial inspection are not semantic certification.
Technical examples were read, not executed; no performance gain is measured.
Existing parent training paths and all reference answers were not
re-reviewed in this pass. Evaluation must retain independent human-gold
checks and separate safety and latency evidence. Reference quality and
all-language performance remain unverified.

## Rollback path

Use the unchanged editorial+OASST1 parent corpus if the reviewed additions
are not useful; keep the screened dataset and reviewed output isolated.
Revert the code PR if needed. No runtime model, checkpoint or deployment
change has occurred.

## Decision and acceptance criteria

The review candidate is only eligible for separate tokenizer/retention
preflight, not production release or blind GPU training. Require exact
manifest and row binding, unique/disjoint groups and evaluation bytes
unchanged, unit tests and independent behavioral evaluation before any
quality claim. Do not promote or deploy from corpus counts.
