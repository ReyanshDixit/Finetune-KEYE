# KEYE V1 — explicit GPU pilot and chat

I keep this experimental Qwen3-4B candidate separate from the default local base model. The launcher uses the pinned QLoRA settings and held-out evaluation in [the training guide](QWEN3_4B_QLORA.md). Nothing is promoted to the default runtime.

## One command on an authorized CUDA host

First provision Python 3.11 and the exact pinned CUDA environment in the training guide, verify the visible NVIDIA device has at least 14 GiB VRAM, and materialize the reviewed private `analyst-tech-merged-v1` dataset and pinned tokenizer cache. These are prerequisites, not optional downloads of an arbitrary replacement dataset. If the tokenizer cache has not been populated, use the documented tokenizer-only check with the pinned model identity before the offline batch check. No credential or dataset is uploaded by this launcher.

```bash
./run.sh keye-gpu
```

The command verifies CUDA availability and data identity; runs the documented offline batch check, 2,048-example pilot, and full held-out generation; checks the adapter, data, model, prompt and report hashes and finite losses; then opens an experimental KEYE V1 terminal chat if standard input is a terminal. Any failed stage stops the pipeline. It will never overwrite a previous run, switch to a CPU/paid training fallback, or alter the selected model. GPU memory fit, training duration and model quality remain unverified until executed on a compatible device.

## Temporary GPU notebook (for example Kaggle)

Use a **private** notebook with the free accelerator actually enabled, subject to the provider's quota and session limits. Mount only the explicitly approved reviewed dataset (not private messages or the whole local repository) and place it and the tokenizer cache at the documented paths within a working checkout. Install the pinned environment from the training guide. Run the same command in a notebook shell with batch mode:

```bash
./run.sh keye-gpu --batch
```

This produces an adapter and reports only when training and evaluation succeed. Save the resulting run directory privately as notebook output or download it. Keep `training-report.json`, `adapter/`, `dialogues.json`, reviewed data and the matching pinned base cache intact. A diagnostic evaluation using `--per-language` is not accepted as full evaluation. Review the output according to the release gate before any promotion. Kaggle free compute is for ML training/evaluation, not public or permanent hosted LLM endpoints. See [Kaggle GPU usage guidance](https://www.kaggle.com/docs/efficient-gpu-usage) and [Notebook specifications](https://www.kaggle.com/docs/notebooks).

## Chat after producing a complete, verified run

From the same CUDA host with the matching dataset and cached pinned model files:

```bash
./run.sh keye-chat
```

For one notebook test reply without an interactive terminal:

```bash
./run.sh keye-chat --prompt 'Explain a variable in three short sentences.'
```

Both commands explicitly select the experimental verified adapter; the regular `./run.sh interactive --model qwen3-4b` command remains the unadapted Ollama base. The new chat mode does not serve a remote HTTP endpoint, uses no network fetch for model weights, retains bounded in-memory history, and reuses existing privacy/injection guards and safe terminal output. The candidate stays **NOT PROMOTED** and semantic review is required. Local Intel Mac execution of the CUDA candidate remains blocked; importing a compatible quantized adapter into the local browser runtime requires a separately verified conversion and integration. No such conversion or deployment is claimed here.
