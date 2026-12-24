# Editorial OASST1 train-only overlay

## Change and motivation

The original multilingual dataset was expanded with 307 OASST1 dialogues across train, validation and holdout. A later editorial pass added twelve original English/Hinglish conversations and one reviewed English OpenAssistant conversation to the original dataset. Regenerating the entire expansion could cause evaluation drift. The overlay appends only these thirteen records to the expanded train split while preserving the expanded evaluation exactly.

Reproduce on the Mac with the existing verified cached inputs and DuckDB reader:

```sh
D=.cache/datasets
.cache/aya-venv/bin/python src/editorial_overlay.py \
  --original "$D/production-multilingual" \
  --expanded "$D/production-multilingual-oasst" \
  --reviewed "$D/production-oasst-review" \
  --oasst-train /tmp/oasst1-train.parquet \
  --output "$D/production-editorial-oasst1-v2"
```

The output path must not already exist. To independently reproduce an existing dataset, select a new output path and compare all files with `cmp`. The generated datasets and parquet remain local, excluded from source control.

## Metrics and verification

The pipeline verifies all three input manifests against actual split checksums, row counts and summaries, cross-split normalized prompt separation, and globally unique group IDs. The OASST1 expansion must have the expected original split SHA-256 values in its manifest and preserve the original bytes as prefixes. The revised original dataset must preserve the original train rows in order and preserve validation/holdout bytes. Editorial additions must match the tracked curated training records and must not overlap the expanded dataset's groups, normalized user prompts, or earlier evaluation prompts.

| Split | Records before | Records after | Multi-turn before | Multi-turn after |
| --- | ---: | ---: | ---: | ---: |
| Train | 25,216 | 25,229 | 287 | 300 |
| Validation | 736 | 736 | 57 | 57 |
| Holdout | 737 | 737 | 58 | 58 |

All thirteen new records are multi-turn (seven English, six Hinglish), providing twenty-six assistant turns. The 25,216 old expanded train rows are preserved as an exact byte prefix; each output split has unique group IDs.

The additional reviewed OpenAssistant conversation's declared revision is `ce64ff01fbdce79f3e2113de946700d16c591d32`. Its four source message IDs, parent links, roles, language and exact text were independently verified against the existing pinned official train parquet from revision `fdf72ae0827c1cda404aff25b6603abec9e3399b` (SHA-256 `bbfadf5ed1278ba2208c837fdcad865adf65f5df55d80abadab2745db13fcb5e`). The reviewed conversation's canonical source-tree SHA-256 is `17ae6e9b0c327ac15775f6f0461d3ee0ed7995411d7427bba78c0d8db1bf2ab7`; it is absent from all earlier expanded splits. The output manifest records both revisions and the exact path's source-message ID hash. No contributor user IDs are read.

Final output SHA-256:

| File | SHA-256 |
| --- | --- |
| train.jsonl | `62912ebdade33da9b6377947cd0e27563d1d614a3004b9356aa6331efbead319` |
| validation.jsonl | `647cd9a5f96971800efdbbdc63b90b8c3fff2212f0656d2cefe1b3ff702e7378` |
| holdout.jsonl | `36e68d3e71e9933143786d8aa88ceda415c1fd852489243be5c340ebb35c5181` |
| manifest.json | `34b6404787179bff505d499b56897b171965e7b52c9f7116df4ab588edf8229a` |

See `reports/editorial-oasst1-overlay-manifest.json` for source lineage, split hashes and group counts. Local unit tests cover checksum/summary mismatch, source-tree overlap, source linkage/content mismatch, fixed evaluation changes, altered original records, incompatible lineage, group/prompt collisions, untracked additions, and refusing to overwrite existing output.

## Residual risk and uncertainty

The declared source revision's parquet was not separately downloaded or verified; the path exists unchanged in the independently pinned prior train parquet. This supports the reviewed record's exact source linkage, not equivalence of the two complete dataset revisions. Exact prompt, group, and source-tree verification does not exclude semantic paraphrases, latent contamination, corpus errors or language mismatch. Thirteen curated conversations are a narrow editorial improvement and do not establish multilingual quality, safety, or model-level performance.

## Rollback path

Continue using the unchanged `production-multilingual-oasst` parent dataset. This overlay writes a distinct ignored directory and modifies no prior dataset files, model weights, or default selection. If needed, independently revert this code change; remove only the new generated directory after preserving the evidence.

## Decision and acceptance criteria

Accept the overlay as an auditable data preparation step if reproducible split checks, old-train byte preservation, unchanged evaluation hashes, source-path validation, and software tests pass. Do not infer training improvement from data volume. Any later model training or promotion requires independent held-out model-quality, language, safety and latency evidence. No model training, network upload, deployment or promotion was performed by this overlay.
