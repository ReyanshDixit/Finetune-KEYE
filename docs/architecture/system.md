# KeyE managed Gemma architecture

The supported release runs the verified fine-tuned Gemma E2B backbone with the pinned per-layer embedding shard. Native Q4 and Q5 profiles share one managed runtime and cannot silently fall back to another model. Model hashes, local process ownership, memory pressure, context budget and candidate security gates are checked before serving.

```mermaid
flowchart LR
  UI[React UI] --> API[Loopback Python API]
  API --> Guard[Privacy and policy checks]
  Guard --> RAG[Bounded local retrieval]
  RAG -->|Low calibrated confidence| Web[Bounded public search]
  RAG --> Context[Untrusted evidence and context budget]
  Web --> Context
  Context --> Runtime[Managed native Gemma]
  Runtime --> Verify[Buffered output and citations]
  Verify --> UI
```

Inference uses local pinned artifacts. Training and evaluation are separate; a successful fixture run is not a production model promotion. Historical alternate runtime experiments are available in the preceding Git history, not supported entry points. Vision and external model adapters are not enabled by this text runtime.
