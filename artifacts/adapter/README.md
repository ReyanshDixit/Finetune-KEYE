---
base_model: HuggingFaceTB/SmolLM2-135M-Instruct
library_name: peft
license: apache-2.0
language:
- en
tags:
- lora
- instruction-tuning
- experimental
---
# Candid Assistant 135M LoRA adapter

This is an actual trained LoRA adapter for the Apache-2.0 SmolLM2-135M-Instruct base model by Hugging Face. It is not standalone model weights. The pinned base revision is `12fd25f77366fa6b3b4b768ec3050bf629380bac`; see the [original model card](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).

## Measured training result

- Hardware: Intel MacBook Pro, six-core CPU, 16 GB host RAM. Four CPU threads in a Linux Docker container.
- Frameworks: PyTorch 2.16.0+cpu, Transformers 5.27.1, PEFT 0.22.0.
- 118 original synthetic training examples, eight separate validation examples, 2 epochs, 118 optimizer updates.
- 460,800 trainable parameters, rank 8, alpha 16, query/value attention projections.
- Validation cross-entropy: 3.564282249 before, 2.855119435 after. This is lower teacher-forced loss on a small validation set, not a factuality or safety score.
- Elapsed training time: 114.83 seconds; adapter size: 1,858,776 bytes.
- SHA-256: `58a6bd7f32aa1b2d0b6a82fa6b9a2a2d0a68abc08f76b16f85c6f42aea23c8df`.

Full log-derived metrics are in [training.json](../../reports/training.json), [dataset card](../../docs/DATASET_CARD.md) and the staged evaluation reports when available.

## Intended use

Research and education: demonstrate local behavior adaptation, cautious correction, clarification and concise responses. Use only the verified base and safetensors adapter. This model is too small and the datasets too limited for high-stakes use. It may hallucinate, misunderstand instructions, or generate harmful or misleading outputs. Do not grant it tools or secrets. Actual API and evaluation results must be consulted separately.

The original base model is credited to Hugging Face under Apache-2.0. This adapter modifies its behavior using original synthetic training examples. No original base weight files are distributed in this repository.
