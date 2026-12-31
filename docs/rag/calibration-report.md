# Candidate native RAG calibration report

## Decision

**BLOCKED.** The previous native BF16 token-table mean-pool diagnostic ranked the expected item first on all 20 fixtures, but accepted none at cosine 0.72. That earlier result was reproduced in the exact native Q4_K_M backbone using its actual Q6_K token table on the same 20 original Colab diagnostic topics (including Python dictionaries and Docker containers). These topics differ from the repository's synthetic test fixture strings. The Q4 run again ranked all 20 correct items first and accepted zero at 0.72. Positive cosine range was 0.3189356–0.6565375; hardest negative range 0.2652671–0.3947498, with its nearest-rank p95 0.3708394. The distributions overlap; the minimum positive is below the observed p95, and the fixed 0.08 relative margin accepted 17/20, not 20/20. Neither rule opens a gate. No calibrated threshold has been activated. The historical 0.72 path remains an explicit diagnostic for backward-compatible tests; auto candidate RAG requires a recomputed successful policy, and no live default changed.

Model binding: E2B Q4_K_M backbone SHA-256 `bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a`. The only admitted score source is the exact native Q4 table with its same tokenizer. Dataset provenance is the exact reviewed 26,787-record report manifest SHA-256 `b51147fe429426179ad19c9936326b4fdf30a968f3ec1134965ae300bca1ae52`. The snapshot describes 25,267 train, 764 validation and 756 frozen holdout records. Sample only reviewed public-safe train rows; never access holdout records for tuning.

## Reproducible gate

Gather 80 independent, reviewed calibration queries from the exact snapshot, plus the 20 frozen fixture queries. Label at least one negative and exactly one relevant candidate per query independently of cosine results; random distractors alone cannot establish real retrieval relevance. Calculate cosine against the same normalized native Q4 embedding and tokenizer. Persist only the hashes, source IDs, labels and numerical scores privately; never commit raw interaction data. Each observation has this shape:

```json
{
  "query_sha256": "<sha256 of normalized reviewed query>",
  "split": "calibration",
  "scores": [
    {"candidate_id": "positive-001", "relevant": true, "score": 0.43},
    {"candidate_id": "negative-001", "relevant": false, "score": 0.19}
  ]
}
```

The illustrative scores above are **not measured**. Before scoring, prepare a separate trusted labels JSON file (list of {split, query, candidates}, each candidate with candidate_id, text, relevant). Label positives/negatives without using model scores. The exact candidate tokenizer JSON hash must be independently recorded from the merged checkpoint. The scorer uses the pinned llama.cpp GGUF Python reader/dequantizer ([official source](https://github.com/ggml-org/llama.cpp/tree/9bee005774b5366bc7c2c1202785b70b9169ec28/gguf-py)) and the matching tokenizer; only up to 64 rows are dequantized at once. Verify algorithm/backend compatibility on the actual artifact. A full local score artifact contains `schema_version: 1`, `model_digest`, `tokenizer_sha256`, `dataset_manifest_sha256`, `embedding_source: "native_gguf_q4_k_m"`, and exactly 100 `observations`. Query digests must be unique across splits; candidate IDs must be unique per query; scores finite and between -1 and 1. Independently verify artifact, tokenizer and dataset lineage before passing this local deployment artifact to the calibrator. Metadata validation cannot prove labels or model origin by itself.

```bash
# Requires the pinned gguf-py and the matching tokenizer environment.
# Store all labeled cases and generated score observations outside Git.
umask 077
PYTHONPATH="/path/to/pinned/llama.cpp/gguf-py" python3 scripts/native_rag_scores.py \
  --model /private/local/keye-e2b-backbone-Q4_K_M.gguf \
  --tokenizer /private/local/tokenizer.json --tokenizer-sha256 <verified-tokenizer-sha256> \
  --snapshot /private/local/KEYE-reviewed-technical-dataset-v1.zip \
  --cases /private/local/reviewed-labels.json > /private/local/native-scores.json
python3 scripts/calibrate_optimize_rag.py /private/local/native-scores.json
```

Fit only the 80 calibration queries. Compute nearest-rank 95th percentile of the highest-scoring incorrect chunk (rank-2 when rank-1 is correct). Strictly greater scores qualify so ties at the cutoff cannot erode the 95% rejection guarantee. Require all correct chunks selected, all rank-1 labels correct and at least 95% incorrect chunks rejected before top-3 truncation. If that rule fails, evaluate the predeclared relative margin of 0.08 using the calibration set only. Margin selects at most the unique first chunk, requiring a real runner-up and sufficient gap. The separate 20-fixture holdout must accept all relevant chunks with zero accepted wrong chunks, without further fitting. On any failure the report status remains blocked; no threshold is silently lowered.

The loader recomputes evidence from raw labeled numeric observations and refuses mismatched model digest, invalid provenance or malformed JSON. An operator may set `KEYE_OPTIMIZE_RAG_CALIBRATION` to a trusted locally reviewed observation artifact, subject to independent native provenance verification. The branch's `config/rag.yaml` is the checked-in blocked-state declaration, not a mutable gate switch; do not edit it to manufacture a passing result.

## Measurements available

| Evidence | Queries | Correct at rank 1 | Accepted |
| --- | ---: | ---: | ---: |
| Previous native BF16 diagnostic, cosine 0.72 | 20 | 20 | 0 |
| Native Q4 calibration (reviewed 80 rows) | 0 verified | Unverified | Unverified |
| Native Q4 Colab diagnostic topics, cosine 0.72 | 20 | 20 | 0 |
| Native Q4 Colab diagnostic topics, margin 0.08 | 20 | 20 | 17 |
| Independent native Q4 frozen fixture after fitting | 0 verified | Unverified | Unverified |
| Live provider factual answer/evidence accuracy | 0 | Unverified | Unverified |

The actual private archive checksum and 25,267 train-record count were independently rechecked locally; a membership probe with 80 sampled train digests and 20 synthetic disjoint digests passed without exposing raw rows. These are not the reviewed native retrieval labels. The 2,070-record Colab training subset belongs to a separate expansion rather than the exact 26,787-record snapshot. No 80 independently labeled snapshot-member case set was present in the Colab runtime. GGUF and tokenizer dependencies/artifacts are not available on the Mac, so the new local scorer entry point has not been executed against the real model. The Q4 diagnostic above was executed separately in Colab using the exact artifact. The native tensor logical shape includes singleton ranks (1536 × 262144 × 1 × 1); its byte storage is (1, 1, 262144, 1260), tensor type 14 Q6_K. The local scorer handles that row shape via a verified no-copy reshape. Synthetic tests establish fitting, holdout separation, tie/margin failure and runtime fail-closed behavior only. They do not open the quality gate, prove provider access or establish relevance labels. Provider access remains disabled by default and credentials must stay local. Do not promote or lower the gate based on synthetic data.

## Residual risk

Mean-pooling a token embedding table is not contextual sentence retrieval. Technical vocabulary overlap can exaggerate ranking quality. English/other-language relevance, difficult negatives, provider freshness, evidence entailment, native latency and actual external provider permissions remain independent gates. Decomposition and bounded evidence selection never establish factual correctness by themselves.
