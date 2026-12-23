# Free private deployment preparation

No hosting or account creation is performed by this repository. Both adapters remain learning prototypes. Run `python3 src/release_gate.py` before considering production; it currently blocks promotion. No small language model can guarantee zero hallucinations.

## Local development

The existing Docker CPU API uses the separately verified local base model and adapter, authentication and loopback binding. See [API](API.md) and [web search](WEB_SEARCH.md). Keep downstream search opt-in and never transmit private prompts.

## Export a private demo bundle

```bash
python3 src/export_deployment.py runs/private-space-bundle
```

The command requires a new destination and verifies pinned base provenance and both adapter checksums. The export contains only the Gradio entry point, inference runtime, public retrieval client, requirements, manifests, adapter weights/configs, model cards and licenses. No training datasets, raw logs, Git metadata, secrets or base weights are bundled. The runtime pulls only the allowlisted public checkpoint files and validates every hash before inference. Both model adapters are loaded with safetensors and no remote code; inputs and output tokens are bounded. The UI separates source extracts from unverified generated output and abstains if retrieval fails.

Local CPU inference of both exported adapters succeeded; see [CPU smoke evidence](../reports/deployment-cpu-smoke.json). This does not certify Gradio launch or CUDA.

## Later: deploy for supervised use (human action only)

1. Sign into [Hugging Face Spaces](https://huggingface.co/spaces), create a **private Gradio Space** if free eligibility permits; do not make this private project public.
2. Select only free CPU or eligible [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) hardware. Do not activate paid hardware or add credits. ZeroGPU requires verified email and account age eligibility, uses queued allocation, and free users have limited daily GPU quota. It is not always-on GPU hosting.
3. Upload only the exported bundle after reviewing exactly which files the Space will expose. Set `ASSISTANT_DEMO_PASSWORD` through the provider's secret settings; never commit it. Use `ASSISTANT_ZERO_GPU=1` only on ZeroGPU. Enable `ASSISTANT_WEB_SEARCH=1` only for intentional public queries. Experimental generation is disabled by default; enable `ASSISTANT_ENABLE_EXPERIMENTAL_GENERATION=1` solely for supervised private testing.
4. Verify the build, dependency audit, login boundary, quota behavior, both model responses and source-retrieval abstention. Test CUDA separately. The hosted Gradio SDK and GPU-specific Torch 2.13 environment have **not** been exercised locally; the existing local CPU image uses Torch 2.16.0+cpu. Treat target deployment as unverified until tested. Do not enable public access.
5. If free GPU hosting is unavailable, continue running the authenticated CPU API locally. Kaggle or Colab can be used for temporary training sessions, not permanent serving. See [Kaggle notebooks](https://www.kaggle.com/docs/notebooks) and [Colab limits](https://research.google.com/colaboratory/faq.html). Do not upload private training data without explicit permission.

The app's hidden API endpoints are not an authentication control; the Space visibility and app password are required as independent boundaries. The UI is a supervised experiment only. Do not publish or rely on any output as a verified factual answer. Future commercial use requires meeting the production gates and actual deployment testing.

## Local interactive testing

Run `./run.sh interactive` in the repository terminal. Type a prompt and press Enter; use `/model general`, `/model candidate` or `/model coding` to compare models, and `/quit` to exit. The first request loads the selected verified checkpoint. Each reply includes elapsed generation time and the termination reason. Prompts are independent (no conversation history), no network or tools are available, and output is experimental, not trusted. No deployment is performed.
