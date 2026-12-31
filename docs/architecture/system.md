# KEYE deployment and candidate architecture

Status: local optimization candidate, not approved production serving.

## Active and candidate lanes

- Live serving stays on the installed Qwen3-4B KEYE V1 through Ollama. The current model tag, default configuration, frozen prompts, and stream contract are not changed.
- The separate Gemma E2B exploratory candidate uses a pinned llama.cpp CPU profile, six physical cores, a 2,048-token context, a Q4_K_M or Q5_K_M backbone and a shared BF16 per-layer embedding file. Artifact checksum verification and actual model loading are distinct. See the runtime report for live-load and benchmark status.
- A conditional GPU configuration is disabled until hardware, checkpoint compatibility, exact calibration data and real deployment gates are met. Speculative decoding requires compatible target/draft tokenizers and independent timed comparison, not a promised gain.

## Candidate request path

```
HTTP request -> existing field validation and bounded budgets
             -> candidate-only input/history inspection
             -> allowed query routing and retrieval gate
             -> Tavily or bounded Serper fallback (opt-in credentials)
             -> raw evidence inspection, public HTTPS/source validation
             -> native tokenizer chunks and relevance scoring
             -> escaped untrusted user-role evidence
             -> isolated model invocation
             -> complete response safety/identity/source checks
             -> existing chat-stream v1 events
```

Candidate checks must not make external data privileged. They do not change the live Qwen fallback contract. Factual answers requiring current evidence fail closed when search is unavailable or retrieval quality is invalid. Procedural/conversational handling remains subject to independent routing and security tests. Model output is never authority for arbitrary tools or writes.

## Refinement and maintenance

The server's private, consent-gated metadata observer uses bounded windows. Trusted scoring labels, frozen holdouts, independently reviewed synthetic records, prompt provenance, compatible training hardware and actual regression tests are prerequisites for training; failed or interrupted candidates are rolled back and not promoted. The logs do not contain raw interactions. Neither synthetic loss nor generated fixtures alone establish general accuracy.

The branch coordination protocol assigns one owner per lane with independent verifier/critic; atomic private status, leases and bounded polling identify stale blockers. Monitoring must report honest health, evidence freshness, measured latency/throughput, gate state, and actual cost rather than fabricated success. Monitoring does not grant permission to spend money, publish private data, change model defaults, or merge the branch. Operational health checks differ from actual model/equipment readiness. Read the branch report and SWARM.md for current acceptance status and coordination limits.

## Release integrity

Pinned artifacts and source manifests, isolated benchmark results, dataset provenance, identity/security/coding/language regressions, source grounding, privacy checks, exact hosted CI, and independent review all contribute to the promotion decision. A testable helper or documented configuration does not demonstrate a working production deployment. Promotion requires the owner's explicit approval after all gates pass; main must not be modified by this candidate work.
