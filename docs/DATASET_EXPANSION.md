# Reviewed source staging and dataset expansion

**Current configuration:** The exact [critical analyst system prompt](CRITICAL_ANALYST_PROMPT.md) supersedes this historical prompt version. Rey branding stays in the UI; system text is identical in every active mode. Historical metrics and manifests below are unchanged.

## Change and motivation

This opt-in, CPU-only ingestion pipeline inventories all 20 requested Hugging
Face repositories at pinned revisions. It does not modify the frozen
25,248-record reviewed baseline or its 753 validation and 756 holdout rows.
The registry records license tags, access state and a reason for each
admission or exclusion. A public license tag is not a guarantee that
all upstream content is distributable or accurate.

Admitted for **quarantine staging**, not training:

| Source | License | Track | Target |
| --- | --- | --- | ---: |
| [UltraChat](https://huggingface.co/datasets/openbmb/UltraChat) | MIT | SFT | 40% |
| [SlimOrca](https://huggingface.co/datasets/Open-Orca/SlimOrca) | MIT | SFT | 15% |
| [HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) | CC BY 4.0 | Scored alignment | 20% |
| [OpenThoughts-114k](https://huggingface.co/datasets/open-thoughts/OpenThoughts-114k) | Apache 2.0 | Reasoning final answer | 5% |
| [Natural Questions](https://huggingface.co/datasets/google-research-datasets/natural_questions) | CC BY-SA 3.0 | Grounded RAG | 10% |
| [Glaive function calling v2](https://huggingface.co/datasets/glaiveai/glaive-function-calling-v2) | Apache 2.0 | Simulated tool trace | 10% |

The target mix is 55% chat, 25% reasoning/quality and 20% RAG/tool.
Targets are upper-bound quotas, not a guarantee of retained rows. See the
actual counts, rejection categories, split hashes and mix in the manifest.

OASST2 is already present in the frozen dataset, so use the separate pinned
tree review rather than reimporting overlapping paths. LMSYS-Chat-1M,
WildChat-nontoxic and xLAM are gated; the script neither requests access
nor uses credentials. OpenHermes lacks a clear aggregate license. Dolphin
is intentionally uncensored/refusal-filtered and is not blindly admitted.
MS MARCO terms and Nemotron per-row license restrictions require review;
SearchR1 returned 401. FineWeb/FineWeb-Edu/FineWeb-2 and Cosmopedia are
document corpora, not automatically chat examples. OpenThoughts2 overlaps
the earlier family and has not been admitted. These are intentional holds,
not claimed ingestions.

## Metrics and verification

Create a separate local environment. The generated files should stay in
the ignored `.cache/` directory, not Git history. No credentials are used.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r scripts/dataset-expansion-requirements.txt
export HF_HOME="$PWD/.cache/hf-expansion"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DISABLE_TELEMETRY=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python src/expand_dataset.py --snapshot "$GEMMA_SNAPSHOT" \
  --baseline .cache/datasets/production-editorial-oasst2-reviewed-v1 \
  --output .cache/datasets/expansion-quarantine-v1 \
  --target 900 --scan-per-source 2500 --max-tokens 1024
```

The baseline flag checks the previously verified manifest and all three
split hashes, and seeds both exact and approximate deduplication from
the old train, validation and holdout user histories. Because the cloud
pilot lacks the Mac's ignored baseline, its manifest explicitly reports
baseline_cross_checked=false. Run with the baseline before any review or merge.
Without the flag, the pilot still deduplicates new sources against one
another. The baseline is never rewritten, and it is never exported.

The pipeline streams pinned training splits with a per-source scan cap,
preserves complete user/assistant turns, replaces any old source system
prompt with the requested versioned Rey prompt, filters recognizable
PII, unsafe markers, obvious risk, malformed/truncated and repeated
outputs, preserves legitimate refusals, and applies the actual HelpSteer2
helpfulness, correctness and coherence thresholds (3/4 or higher).
Language labels are estimated with langid and not certified.

Exact normalized user-turn and whole-history matching precedes MinHash
(64 permutations, seed 42), LSH candidate lookup and verification using
the actual character 5-shingle Jaccard overlap of at least 0.85. Approximate
LSH can miss duplicates. All new source candidates share one index before
split assignment. Validation uses deterministic user-history hash bucketing.
The pinned Gemma tokenizer and native chat template enforce the 1,024-token
budget for chat, alignment, reasoning and grounded QA. Tool payloads are
measured as serialized structured traces, not training token sequences.

Each row contains absolute source provenance (repository, revision,
license and source row digest), language, quality scores where available,
the actual normalized messages and token metric. Every row is marked
training_eligible=false. JSONL and Parquet are generated for plain dialogue
train/validation plus separate RAG and tool splits; Parquet's record_json
column contains the same canonical JSON records. RAG uses bounded excerpts
and annotated short answers with the original citation URL, under CC BY-SA
3.0. Glaive parses the original role delimiters, checks declared JSON Schema,
argument validity, call/response ordering and mock observation presence.
It never executes functions. Keep all tool examples isolated from current
tool-less inference and SFT. OpenThoughts retains only the delimited final
answer; no hidden thought trace is exported.

```bash
python -m unittest discover -s tests -p 'test_expand_dataset.py' -v
python -m compileall -q src tests
```

The [verified aggregate pilot manifest](../reports/dataset-expansion-pilot.json)
contains 900 candidate records across all six admitted sources: 643 dialogue
train and 77 validation, 78 grounded RAG train and 12 validation, and 79
simulated tool train and 11 validation. There are 360 multi-turn dialogue
records plus 67 multi-turn simulated tool traces (not equivalent to dialogue).
Of 3,338 scanned rows, 149 were rejected as exact/near duplicate (4.46%).
All 900 groups and 2,386 normalized user keys are globally disjoint;
all six Parquet files match their JSONL records. Historical median rendered
length is 601 tokens, p95 981, maximum 1,024. The 90 tool traces use a
separate serialized token metric. No model weights were downloaded.
The Mac baseline was not available, so these are quarantine-only results.

## Residual risk and uncertainty

Heuristic rules are not a comprehensive PII detector or multilingual
toxicity classifier. Named entities, addresses in other languages, incorrect
facts, malicious examples, synthetic hallucinations and low-value content
can remain. Some useful content may be rejected (e.g. long numbers).
Source releases may overlap beyond recognized duplicates; scores are human
ratings for HelpSteer2 only, not a reward-model claim for all rows.
The language classifier can mislabel a brief prompt or code, and new chat
sources are predominantly English. Retain the existing multilingual mix.
No actual training is permitted until manual semantic/safety review,
cross-baseline duplicate checks and exact assistant-mask preflight are
complete. The existing trainer accepts alternating user/assistant messages
only and injects its own unchanged system prompt; do not hand it these
canonical system/tool-role JSONL files. A reviewed adapter and separate
training/prompt configuration must be validated before GPU work.

## Rollback path

Discard the new ignored staging directory; the previous verified dataset,
model, tokenizer preflight and existing default prompt remain unchanged.
Revert this PR if the optional ingestion scripts regress. No upload of
private conversations or model deployment.

## Decision and acceptance criteria

Accept reproducible code and aggregate source statistics once software
checks pass. Treat output as candidate quarantine, not a training dataset
or production quality result. Do not train, promote, or upload to Kaggle
until separately authorized after validated review.
