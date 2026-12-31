# Quality-first dataset expansion

## Change and motivation

The existing training snapshots are immutable. This branch adds a reproducible original candidate-authoring pilot, batch manifest, strict quarantine schema, and a local admission preflight that screens against the checksum-bound original dataset and separate reviewed E2B training expansion. It never edits an approved split or invokes training.

## Metrics and verification

| Artifact | Verified records | Notes |
|---|---:|---|
| Original train | 25,267 | 71 language labels |
| Original validation | 764 | Never moved into training |
| Original holdout | 756 | Never moved into training |
| Original total | 26,787 | Every split checksum and count matched the tracked manifest |
| Existing separate E2B expansion | 2,070 train + 20 holdout | 2,010 reviewed Dolly CC-BY-SA-3.0 rows, 60 originals; not counted toward the original snapshot target |
| New Hinglish technical Q&A | 16 | Four each on Python, JavaScript, system design and ML |
| New multi-turn examples | 4 | Three complete exchanges each |
| New public-source-grounded examples | 5 | Paraphrased answers, exact primary documentation URL and retrieval date |
| New critical-question examples | 2 | Structured long-form answers; exact model-token counts remain unverified |
| New security candidates | 40 | Five for each of eight categories; contains actual multi-turn escalation cases |
| New candidates screened | 67/67 | 0 pattern/exact/near-duplicate rejections on this run |
| New admitted training rows | 0 | Quarantine only |

The local audit screened all 26,787 original records, 2,090 separate expansion records, 7,770 eligible tracked public JSONL records across 75 files, and 5,963 unique protected normalized strings. The original manifest SHA-256 is `b51147fe429426179ad19c9936326b4fdf30a968f3ec1134965ae300bca1ae52`. The separate expansion train SHA-256 is `7838dc6fef3a2c0b23e7305d5cf6bd94eafd09d619def36b9aeb2a287f8225a4`; a separate local comparison found zero exact normalized user or assistant overlap with the original, and zero cross-role overlap with original validation/holdout.

I reused the existing normalized prompt index (exact match, digit-normalized signatures and token-bigram Jaccard at least 0.8), PII/credential pattern screen, independent protected-role exact matching, and evaluation-injection phrase checks. These are bounded heuristics, not a semantic deduplication or complete privacy guarantee. Authoring data is original for this project except for paraphrased factual content derived from the official cited references; no third-party dataset was newly downloaded or licensed. Claims in grounded records were checked against public Python documentation, RFC 9110 and SQLite WAL documentation on 2026-12-31. The candidate source manifest and row hashes bind all metadata and texts; all raw private screening inputs remain local.

Run the audit without copying any private text into reports:

```sh
python3 -B datasets/optimize_v2_expansion.py \
  --archive ~/Downloads/KEYE-reviewed-technical-dataset-v1.zip \
  --reviewed-expansion ~/Downloads/KEYE-Step05-Reviewed-Expansion
python3 -B -m unittest discover -s tests -p test_optimize_v2_expansion.py -v
```

The local audit exited 0 and seven focused regression tests passed. This establishes preflight execution, checksum validation, the candidate schema, rejection of stale/tampered content and attempts to flip training eligibility, leakage controls and no automatic admission; it is not a quality gate pass for training.

## Residual risk and uncertainty

The original dataset embeds the critical-analyst-v1 system prompt hash `d7714b5faca8e2e58a41cfcfb900ad011b8f42e6aca414a4c46f234159c7aca6`, which differs from the required frozen refinement hash `5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a`. The requested hash does match the canonical stripped historical mentor snapshot in `src/prompts/legacy_snapshot_v1.md`, as independently verified using `src/snapshot_prompt.py`. It does not make the active E2B training or this original dataset prompt compatible. No prompt substitution or dataset rewrite is authorized. Separate V3 private snapshot and earlier 205 targeted injection candidates are not certified by this preflight; their historical reports do not prove new dataset admission or coverage of these eight categories. The 67 candidates need independent semantic/security review, exact candidate tokenizer measurement, whole-corpus leakage screening against every applicable private split, including V3, and source verification before an independent admission pipeline can materialize a new compatible immutable snapshot. Neither the 40 security prompts nor any other candidate is represented as an executed model safety evaluation.

The requested total of 50,000 requires 23,213 additional admitted unique records relative to the original total; the requested 5,000 + 2,000 + 1,000 + 500 category counts alone provide 8,500, leaving 14,713 even if every record passes. No repeated strings, synthetic template multiplication or private upload will be used to inflate counts. Source attribution and licensing review are mandatory for a separately approved external corpus. The current candidate generation is deliberately limited to original individually authored examples.

## Rollback path

Remove this isolated quarantine directory, validation tool and focused tests; the original model, prompts, training bytes and split manifests remain untouched.

## Decision and acceptance criteria

**BLOCKED for dataset promotion / NO-GO.** Independent review and all applicable private holdout checks must pass; ensure exact frozen prompt compatibility, confirm source licensing, validate actual tokenizer lengths, require ≥500 individually reviewed adversarial records across eight categories and ≥50,000 total unique, approved records without compromising protected holdouts. Current new admitted rows: zero. No training or promotion performed.
