# Task 3: reproducible technical QA cleaning

## Change and motivation

Use the verified Task 2 corpus and canonical Task 1 system prompt. Screen every licensed technical document and paper text; link-only scholarly records are not training content. Strip HTML navigation, scripts, advertising controls, comments, images, Markdown links, fenced code blocks, boilerplate and whitespace. Reject incomplete, low-information, repetitive, sensitive or potentially toxic text. Preserve original evidence and its SHA-256, license, source URL and pinned revision. No generated answers or executed source code.

The candidate stage extracts evidence, not automatically trusted QA. The checked-in review inventory contains explicitly reviewed questions and exact evidence excerpts. Research questions attribute claims to the paper, rather than presenting unreplicated results as established facts. The output is ChatML (one system/user/assistant sequence per example), with the exact approved system prompt. Source documents, rather than individual chunks, define the partition boundary. The original train, validation and holdout files remain unchanged.

## Metrics and verification

Install the pinned requirements and run from the repository root, with the three Task 1 snapshot directories available locally (extract the previously delivered private snapshot archive as needed).

```bash
python -m pip install -r scripts/tech-research-requirements.txt
python src/clean_tech_research.py candidates --output .cache/tech-candidates.json
python src/clean_tech_research.py clean \
  --baseline .cache/analyst-reviewed-v1 \
  --baseline .cache/analyst-tracked-final \
  --baseline .cache/analyst-quarantine-retokenization-pending \
  --review data/review/tech-research-qa.json \
  --output .cache/tech-clean-reproduced
python -m unittest discover -s tests -p 'test_clean_tech_research.py' -v
```

The run verifies each baseline manifest's listed JSONL hashes and row counts. It compares normalized non-system messages from all three snapshots, including held-out and preference records, against new candidate chunks and independently reviewed questions/answers. The shared system prompt is intentionally not indexed. Exact matches use SHA-256 of normalized text; approximate matches use deterministic five-character shingles, 64-permutation MinHash and LSH (retrieval threshold 0.70), followed by exact Jaccard similarity >= 0.85. Accepted new texts are indexed before the next acceptance. Held-out baseline records are used exclusively for exclusion, never as answer sources.

The recorded output manifest lists actual screening counts, split hashes, review hash and exact baseline hashes. Counts are for this bounded documented snapshot, not estimates for uncollected material.

## Residual risk and uncertainty

PII and toxic text checks are conservative patterns, not comprehensive multilingual PII recognition or a semantic moderation model. LSH can miss genuine near-duplicates; semantic paraphrase duplication is not guaranteed absent. Source-extractive QA is grounded in the pinned text but does not independently replicate preprint findings. Only a small selected English QA candidate has been reviewed; this is not language-coverage or model-quality certification. No frozen baseline row was deleted or modified. The new candidate must remain isolated until tokenizer preflight and future approved evaluation/training.

## Rollback path

Revert the cleaning PR or remove its isolated processed and review directories. The raw research and existing Task 1 snapshots are unchanged; inference and production models are unaffected.

## Decision and acceptance criteria

Require exact prompt hash, reproducible output, source-grounded review, no duplicate conflicts and disjoint source-document partitions. Do not merge into the active training data or start a training run without separate approval.

### Actual run

The manifest verifies 29,488 existing records across three snapshots (59,679 distinct non-system texts). It screened 6,617 paragraph/line candidates, rejected 5,441 by formatting, length, sensitive-text and emoji checks, then removed 3 exact and 9 MinHash-confirmed near-duplicates from the new pool. No existing-corpus matches or toxic-pattern hits were observed; this is not a proof of complete decontamination. 1,164 unique chunks remained. Thirty manually selected extractive QA pairs were admitted across eleven distinct source documents: 19 training candidates and 11 validation candidates. All thirteen focused collection and cleaning tests passed. Every emitted row uses the exact system prompt, and none is approved for GPU training. Bibliographic-only records and unreviewed chunks remain outside the QA dataset.
