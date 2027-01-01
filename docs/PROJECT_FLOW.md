# Project flow

1. Validate reviewed training data and freeze holdout hashes. Use only the appropriate verified Gemma tokenizer and chat template.
2. Train an explicitly identified Gemma candidate with assistant-only loss, pinned LoRA/QLoRA configuration and checksum-bound checkpoints. Do not silently substitute the base, precision or context.
3. Evaluate held-out data and security checks independently. Record measured results, never fixture scores as live model quality.
4. Verify quantized backbone and per-layer embedding artifacts. Launch the managed local API with the existing UI.
5. Use bounded retrieval and source validation to ground answers when necessary.
6. Run benchmark and release gates before promotion.

See [managed architecture](architecture/system.md), [training candidate](runtime/gemma4-candidate.md), [native inference tuning](runtime/native-tuning.md), and [agentic retrieval](runtime/agentic-retrieval.md).
