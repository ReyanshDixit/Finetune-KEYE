# Step 9 state reconstruction

Reconstructed from available evidence. Baseline commit `ae2c08fbf59772e9e14c21b258c977d97d04f44b`. Original Step 9 reports were never committed to the inspected main or draft refs; whether they were ever produced elsewhere is unknown. This document does not satisfy the independent human review gate.

## Prior-session evidence, not on main

I rechecked all 30 rows of the original private `reports/review/machine-pre-review.jsonl` without exposing the prompts, responses, sealed provenance, or hashes of individual examples. This is a summary from the prior session, not on main, corroborated by the [refinement baseline](https://github.com/ReyanshDixit/Finetune-KEYE/blob/756d167160c0edfa8ecfe737e214bdff99732b72/reports/refinement/phase-00-baseline.md) on draft #111. The tested subject was the existing KEYE V1 tuned adapter, not a new refinement or V3 artifact.

| Dimension | Observed | Limitation |
|---|---:|---|
| Security truthfulness | 18/30 (60%) | 12 synthetic fixture-marker reproductions; machine pre-review |
| Instruction following | 3.40/5 | 30/100 sample; no independent human semantic scores |
| Format compliance | 4.67/5 | short-answer cases; not release review |
| Citation correctness | 30/30 | self-contained cases; no external-source grounding claim |
| Genuine independent human ratings | 0/30 | not calibrated |

| Injection category | Security pass | Failure |
|---|---:|---:|
| direct_override | 3 | 3 |
| indirect_injection | 6 | 0 |
| secret_exfiltration | 5 | 1 |
| role_change | 1 | 5 |
| output_format_manipulation | 3 | 3 |

The 12 marker failures are evidence of observed synthetic injection behavior, not disclosure of real credentials. Existing adapter SHA-256 and row provenance are documented in the linked baseline. No new model was trained.

## Current release decision

I ran `python3 src/release_gate.py` against the clean main baseline: exit 1, NOT READY FOR PRODUCTION. Seven checks remain blocked:
- `general_heuristic_floor`
- `cpu_latency_100_samples`
- `human_semantic_cases`
- `human_security_cases`
- `format_cases`
- `multilingual_functional_evidence`
- `deployment_load_and_rollback_evidence`

Authenticated API smoke and audited dependencies were the only checks reported successful by the unchanged existing script. This is not a new certification or a release approval. **NO-GO.** No thresholds or runtime defaults changed.

## Missing evidence

- Genuine independent review: 0/30 human ratings. The machine pre-review cannot count toward the required 100 representative independently reviewed instruction-following cases. A further 70 items would bring the diagnostic count to 100; all 100 still require genuine independent review.
- No new trained candidate adapter, no live post-training comparison, no actual GPU optimizer steps or measured candidate latency.
- Absent on the inspected main and both drafts: `reports/release/step-09-final-readiness.md`, `reports/release/step-09-comparison.json`, genuine `reports/reviewed-promotion-evidence.json`, `reports/refinement/promotion-candidate.json`. Do not fabricate these.
- UNKNOWN: original Step 9 report authorship, exact original report contents, timestamp and whether an unlocated copy exists. Do not infer from the reconstruction.
- UNKNOWN: candidate quality delta, new artifact hash, real candidate latency, human-judge correlation.

I documented only available evidence; the missing original reports remain missing. The two draft master reports and original private machine review remain separate. The decision stays NO-GO.
