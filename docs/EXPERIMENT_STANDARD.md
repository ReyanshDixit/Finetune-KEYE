# Required experiment report and merge standard

Every experiment must have a versioned report, including failed and inconclusive
runs. Complete the following **before** selecting or promoting any candidate.

## 1. Hypothesis and scope

Record the problem, a falsifiable hypothesis, baseline, changed variable,
fixed variables and pre-registered acceptance/stop conditions. Explain dataset
selection, provenance, licenses, language balance, split isolation, contamination
checks and limits. Include parent commit, model revision, and SHA-256 digests
for data, code and checkpoint weights. Never call synthetic teacher judgments
human gold labels.

## 2. Metrics and verification

Record exact commands, test results, hardware, environment, seed, elapsed time,
sample counts, loss, and latency p50/p95 (with sample limitations). For models,
include raw side-by-side outputs, per-scenario judgments for tone, context,
language, grounding, factual accuracy, output formatting and safety. Report
regressions separately; never infer model quality from CI or training loss.
Report skipped tests and why; mark unavailable measurements explicitly.

## 3. Residual risk and uncertainty

Document each remaining failure, severity, affected scope, evidence, mitigation,
owner or next step, and confidence. State which risks are not measured. A small
test suite is not a production or security guarantee. No unsupported factual,
privacy, security or latency claims. Record mixed results rather than hiding
them in an aggregate.

## 4. Rollback path

Preserve the checksum-verified parent and the independent candidate. Document
the exact previous adapter and code revision, restoring the previous runtime
selection and validating integrity; if deployed, include the steps to restore
last known-good service and verify health. Do not overwrite earlier reports or
adapters. Non-deployed experiments need no operational rollback: leave runtime
selection unchanged, retain the failed artifact, and close the experiment.

## 5. Decision and acceptance criteria

Record PASS, FAIL, or INCONCLUSIVE against each pre-set criterion and the next
hypothesis. A code merge records implementation, not model promotion. Production
remains blocked until quality, security and operational readiness gates pass;
public deployment additionally requires the owner's authorization.

## GitHub PR practice

Use a separate branch, open a PR with all required sections, run local tests and
wait for GitHub CI to pass. Merge immediately once verified; never push directly
to main. Preserve the PR and merge commit as the audit trail. Do not bypass
failed required checks. PR fields must contain actual evidence, including
"not applicable" with a reason for documentation-only work.
