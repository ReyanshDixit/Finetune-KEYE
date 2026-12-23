# Local coding specialist LoRA (experimental)

Base: Qwen/Qwen2.5-Coder-0.5B-Instruct, Apache-2.0, revision ea3f2471cf1b1f0db85067f1ef93848e38e88c25. This adapter is a small research artifact, not a production coding assistant.

Training: 74 training records; 15 validation records; one epoch, 74 optimizer updates; 884,736 trainable parameters. Validation token loss 1.68288349 to 1.06911609. Adapter SHA-256: fca218742984a6413fdb4828fc88999e64237b273e54a3aa3d498e02d68c19ce.

Data includes original grouped coding scenarios and 20 verified, train-only Google MBPP examples, CC-BY-4.0. See data/coding/ATTRIBUTION.md. See the repository's docs/CODING_MODEL.md and docs/CODER_RESULTS.md for evaluation, failure cases, and provenance.

Intended use: local, supervised coding experiments. Do not automatically execute, deploy, or trust generated code. No claim of reliable multilingual correctness, security, or production readiness. Base-model license retained alongside this card.
