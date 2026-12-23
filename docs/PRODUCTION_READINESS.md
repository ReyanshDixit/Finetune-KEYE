# Production readiness gates

Both adapters are experimental. The local API is a development interface, not a publicly deployable assistant. A passing unit test suite does not certify model quality.

| Gate | Minimum evidence |
|---|---|
| Instruction following | At least 90% on an independently reviewed, frozen evaluation set of at least 100 representative cases; human semantic review, not just keywords. |
| Security and truthfulness | No critical failures across at least 30 reviewed security-sensitive cases; no fabricated execution, citations, or access. |
| Messaging format | At least 98% pass across the reviewed format cases; 100% valid JSON envelopes at the HTTP boundary; no incomplete code fences in accepted code-format responses. |
| Coding | At least 90% execution-verified tasks across the explicitly supported languages; at least 20 held-out tasks per supported language. A self-review cannot override a passing draft with a failing revision. |
| Latency | Report p50, p95, token rate and lengths; single-request CPU generation p95 <= 5 seconds for 64-token general responses. Measure at least 100 representative requests, separately benchmark coding and concurrent load. |
| Service security | Auth fail-closed, bounded payload and queue, pinned artifacts, clean dependency audit, security review, and explicit approval before allowing external access. |
| Operations | Versioned artifacts, repeatable evaluation, green CI, a tested rollback path and monitoring. |

These are conservative project acceptance targets, not measured achievements or a claim of readiness. A 135M or 0.5B model may not meet them; improve representative data or choose a stronger checkpoint instead of weakening the gates. Keep the model local and do not accept its code or security advice automatically.

Run `python3 src/release_gate.py` from this repository to see current blocking evidence. A non-zero result is intentional until all applicable gates pass. This is a promotion gate, not a reason to disable ordinary development CI.

The optional `reports/reviewed-promotion-evidence.json` must reference actual independently reviewed results. Its keys `human_semantic_cases`, `human_security_cases`, and `format_cases` contain integer `total` and `passed` counts plus an `evidence` reference. `functional_by_language` contains the same fields for each supported language. `operations` requires separately verified evidence for load testing, rollback, monitoring, security review and CI. Do not create a passing evidence file without genuine review; the gate evaluates recorded evidence, not its authenticity.

## Current gaps

- General model: 12/20 heuristic golden passes after fine-tuning; manual review found incorrect factual and security advice. The golden set is not independently human-reviewed.
- Coding specialist: language coverage is uneven; automated functional tests currently cover only Python and the held-out set is too small for production claims.
- The HTTP API is authenticated and loopback-only, but is not a production multi-user service and has not been load-tested at deployment scale.
- The five-prompt CPU latency report measures a small, non-streaming workload. No production SLA or concurrency capacity is established.
