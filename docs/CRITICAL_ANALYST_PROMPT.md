# Critical analyst canonical system role

## Change and motivation

The application-owned `SYSTEM_PROMPT` in `src/prompt_system.py` is the
canonical KEYE V1 mentor role. Version `keye-mentor-v1`, 1636 UTF-8 bytes,
SHA-256 `5fc2cf4ed462723480252e55bdaf73fe8a01dec1a73d99aedee6f76bc040090a`.
The prompt defines KEYE V1 as an assistant built and fine-tuned by Reyansh
Dixit, uses a neutral professional Hinglish-capable tone, and contains no
vendor identity. All active general, coding, multilingual, KEYE, local
Ollama and private Space inference paths use this same constant. Existing
authorization, prompt guard, role validation and output checks remain
application controls. Selected skills alter ordinary user-level response
guidance, not the system role.
Historical alternate-system ablation entry points are explicitly retired
rather than producing misleading comparisons under identical prompts.

The new datasets are immutable versioned materializations, not rewrites of
frozen source or historical evaluation evidence. Existing flat SFT examples
gain explicit system/user/assistant messages, DPO rows get independent
chosen/rejected messages with the exact role, and prompt-only evaluation
rows remain prompt-only. Existing chat and tool traces replace only the
leading system role. All source text, assistant targets, split assignment,
record identity and provenance are preserved. No tool-use is granted.

## Metrics and verification

The original active corpus was independently reconstructed from pinned Aya,
OASST1 and OASST2 files, the historical curated versions and the existing
editorial review. The exact previous reviewed manifest
`5f7f7ea31645657fb64dd6c1741ab04a3d476f0bf1800f53366d4dfd3c28ec51`
and its three split SHA-256s match. The original OASST2 screened split bytes
were also verified before restoring their exact committed historical
provenance metadata; the screened manifest then matched the recorded
review binding. No source rows were fabricated.

The migration generated matching JSONL and Parquet records:

| Corpus | Records | Verified system roles |
| --- | ---: | ---: |
| Reviewed production train | 25,248 | 25,248 |
| Reviewed validation | 753 | 753 |
| Reviewed holdout | 756 | 756 |
| Tracked legacy/source/evaluation JSONL (22 files) | 1,831 | 1,891 |
| Quarantine expansion (6 separate splits) | 900 | 900 |
| Materialized total (includes legacy overlaps) | 29,488 | 29,548 |

DPO preferences contribute two system-role sequences per row. The counts
are records, not a claim of 29,488 distinct training examples. All 900
quarantine rows remain training_eligible=false, RAG/tool splits separate.
Prior quarantine token counts and distributions are explicitly historical,
not measurements under the new prompt; retokenize before any later use.
The independent [migration audit](../reports/critical-analyst-migration.json)
includes source/output hashes and confirms every system role in both
formats, exact source-row preservation, and active Qwen4B input validation.

Reproduce on the Mac using the prior frozen reviewed corpus:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pyarrow==21.0.0
python src/migrate_system_prompt.py \
  --source .cache/datasets/production-editorial-oasst2-reviewed-v1 \
  --expect-manifest 5f7f7ea31645657fb64dd6c1741ab04a3d476f0bf1800f53366d4dfd3c28ec51 \
  --output .cache/analyst-reviewed-v1
python src/train_qwen3_4b.py check-data --data .cache/analyst-reviewed-v1
# Use the tokenizer-only preflight, never start a training job without authorization:
python src/train_qwen3_4b.py check-tokenizer --data .cache/analyst-reviewed-v1 \
  --max-length 2048 --max-train-examples 2048
```

Migrate the tracked sources with `--source data --output .cache/analyst-tracked-final`.
Migrate any previously exported quarantine directory as a separate source
into a fresh path. Existing paired Parquet and JSONL are compared before
migration; regenerated paired output is verified afterward. The Qwen
trainer and tokenizer preflight fail closed on legacy manifest/prompt
identity and missing or mismatched explicit system roles. The legacy
integrity reader remains available for historical audit only.

The previous 1,024-token context failed its existing 85% per-language
retention gate (train). At 2,048 tokens, the [exact offline preflight](../reports/critical-analyst-tokenizer-preflight.json)
passed: all 25,248 train and 753 validation rows retained, all 71 language
labels at 100% retention. The 2,048-row pilot includes all 319 available
multi-turn training conversations; maximum selected length 1,401 and
242,646 supervised tokens. No weights loaded; GPU memory fit at this
context remains unverified. Training/evaluation CLI defaults now match
the validated 2,048-token context. Older model prompts are not retokenized
or measured here.

## Residual risk and uncertainty

Exact system text neither proves obedience nor establishes factual accuracy,
business judgment or security. It is longer than the previous runtime prompt
and can reduce effective context. The exact prompt no longer contains
the previous narrative tool/credential and multilingual rules, so external
guardrails are especially important and independent safety/language
regression evaluation is required. Old model weights have not learned this
new prompt, and old preflight, tuning and quality reports are not current
evidence. The Mac is offline, so no live model-generation test was performed.
Current inference is updated in the repository, not a running remote service.

## Rollback path

Revert the canonical prompt code PR and continue to use the prior unchanged
dataset/manifest; do not reinterpret historical checkpoints as trained
under the new prompt. The new materializations are separate local artifacts
and can be removed independently. No model weights, API keys or deployment
state were changed; no GPU was started.

## Decision and acceptance criteria

One exact system prompt in every migrated record and active inference path,
no alternate privileged skill prompt, verified counts/hash/roundtrip, and
software CI must pass. Tokenizer preflight and separate behavioral,
security and latency evaluation must pass before any claim of readiness.
Training and promotion remain on hold pending explicit authorization.
