---
title: Assistant private evaluation
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12.12"
app_file: app.py
license: apache-2.0
---

# Private evaluation demo

Experimental general and coding LoRA adapters. Source retrieval is optional, plainly attributed Wikipedia extracts, not a guarantee of truth. The generated answers have documented factual and functional failures. Do not use in production or automatically execute generated code.

Create a **private** Gradio Space, select free CPU or eligible ZeroGPU (not paid hardware), set `ASSISTANT_DEMO_PASSWORD` as a Space secret (at least 16 characters); select `ASSISTANT_ZERO_GPU=1` only on ZeroGPU hardware. Set `ASSISTANT_WEB_SEARCH=1` only to allow explicit public search queries. Experimental text generation is disabled by default; enable `ASSISTANT_ENABLE_EXPERIMENTAL_GENERATION=1` only for supervised private evaluation. Do not publish private repository files or training data. Base weights download from pinned public revisions; the adapters and model metadata are included. No paid external API required. ZeroGPU is queued and quota-limited.

This bundle has not been deployed. CPU inference is locally testable; verify target CUDA, dependency resolution, authentication, and model quality before allowing any other users.
