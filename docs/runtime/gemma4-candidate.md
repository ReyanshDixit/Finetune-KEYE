# Gemma 4 E4B candidate migration (not promoted)

## Change and motivation

The installed Ollama tag `gemma4:e4b` is a 6.6 GB Q4_K_M package, with
7.5B parameters reported by Ollama, a 131072-token advertised context and
text/vision/audio/tools/thinking capabilities. This is an inference artifact,
not a high-precision training checkpoint. The existing tuned KeyE artifact
is 2.5 GB; I have not measured a speed advantage for Gemma on this Mac.

I identified the upstream [Google Gemma 4 E4B instruction checkpoint](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c)
at revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`. The
[model card](https://huggingface.co/google/gemma-4-E4B-it) distinguishes
effective parameters from the embedding-inclusive count and describes
the multimodal model. The pinned [official file metadata](https://huggingface.co/api/models/google/gemma-4-E4B-it/revision/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c?blobs=true)
provides the 15,992,595,884-byte safetensors file and its SHA-256. I pinned
the native chat template, model metadata and tokenizer, including Git blob
hashes for small metadata files and SHA-256 for large LFS files. No weight
download occurred.

The separate candidate runner preserves checkpoint integrity helpers. The
Gemma path checks the native prompt template before offset-based assistant-only
loss, including turn-closing tokens; it uses local-only, checksum-verified
model files, text-attention LoRA targets only, NF4 + native BF16, rank 16,
alpha 32, batch 1, accumulation 16, max 2048, seed 42 and one epoch.
The 24 GiB floor is a conservative candidate preflight requirement, not a
measured guarantee that the model fits. The existing pinned dependencies in
`scripts/gemma4-e4b-cuda-requirements.txt` extends the existing CUDA pins with Torchvision 0.28.0 (matches Torch 2.13.0 per PyPI metadata) and Pillow 13.0.0, required by the native Gemma image/video processor. The full stack must still be resolved and tested on the authorized GPU. Text LoRA does not itself
train the image/audio encoder or establish multimodal regression quality.

## Metrics and verification

Local reviewed expansion: 2,070 immutable training rows and 20 held-out
rows; both SHA-256 values match the existing reviewed manifest. Exact
normalized turn overlap is zero. This is the reviewed expansion, not the
complete 31,487-row private V3 train split. No private content is checked in
or uploaded; before a full migration, independently validate the original
private V3 split, external holdout and all other admitted data using the
existing leakage checks.

The expansion has zero exact `keye-choice`, `keye-flow` or Python
fences. I created a small original format quarantine: 24 candidates
(8 each for poll, flowchart and Python), and nine separate held-out cases
(3 each). The actual existing UI parser tests cover all 33; all eleven
authored Python snippets execute with their expected output. The examples
are machine pre-review, not independently rated or automatically admitted.
No holdout row enters the optimizer. Explicit owner-controlled admission
must match the exact candidate SHA and all approved case IDs; the resulting
adapter manifest remains manual-only. Dataset hashes, training config,
system prompt and admission hashes bind the checkpoint identity.

Local preflight:

```sh
python3 -B training/gemma4_candidate.py --dataset "$EXPANSION"
python3 -B -m unittest training.test_gemma4_candidate -v
cd apps/web && npm test -- --run tests/gemma-format-candidate.test.mjs
```

All three passed. Actual training on this x86_64 16 GiB Intel Mac is
**BLOCKED**: PyTorch, Transformers, PEFT, bitsandbytes, and CUDA are not
installed. No optimizer step, adapter, generated-model format score,
quantization export, or live Gemma speed result was produced. Native text tokenizer alignment has since passed the offline audit below. The actual multimodal processor, model-specific GPU target discovery, and live single-step preflight are still required.

## Residual risk and uncertainty

The candidate is a new architecture with a different tokenizer/turn protocol.
Do not load adapters trained on another model family onto Gemma. Fine-tuning must use a compatible
owner-controlled CUDA host; a free T4 does not provide native BF16. Do not
upload the private data to a shared service without explicit permission.
No latency gain is assumed from changing the base model. The previous Intel
Mac cache test was blocked by swap growth, and Gemma is substantially larger
than the existing pinned KeyE artifact. Advertised context is not a measured
usable context on this machine. Keep the current production gate, prompt guard,
model identity and system defaults unchanged.

## Rollback path

This branch only adds a candidate trainer, synthetic format examples and
tests. Remove the candidate branch/files to discard it. The existing serving
model and its GGUF remain untouched; no new Ollama tag is registered.

## Decision and acceptance criteria

**Not ready to replace the active model.** On an authorized compatible GPU,
first materialize the public upstream snapshot directly from the pinned
revision into a local directory; materialize only the exact pinned files (README, LICENSE and .gitattributes may be present), and verify every configured file hash. Then,
after separate candidate review, create a local approval JSON with
`approved: true`, the exact `candidate_sha256` from the quarantine
manifest, and the list of approved `case_id` values. This is training
admission, not a human release rating. Keep the dataset and approval private.

```sh
python3 -B training/gemma4_candidate.py --dataset "$EXPANSION" --train \
  --snapshot "$GEMMA_SNAPSHOT" --system src/prompts/keye_system_v1.md \
  --format-approval "$FORMAT_APPROVAL" --output "$PRIVATE_RUN_DIR"
```

The GPU run must check native template alignment for all rows, verify
the text LoRA targets and finite gradients, persist checksummed resumable
checkpoints and atomically publish `completed/adapter` and `completed/training_report.json` together. Record real loss, token throughput, wall time and peak VRAM.
After a completed and reviewed adapter, merge into the **same pinned upstream
high-precision checkpoint** in an isolated output directory. Use an explicitly
versioned llama.cpp converter supporting Gemma 4 and its multimodal projector;
preserve the native tokenizer, processor, and template. Convert to a
high-precision GGUF, then use the [upstream quantize tool](https://github.com/ggml-org/llama.cpp/blob/master/tools/quantize/README.md)
to produce a fresh Q4_K_M candidate and optionally a separately evaluated
smaller variant. Do not re-quantize the already Q4_K_M Ollama artifact or claim
that merely reducing bits improves speed.

Compare the existing tuned KeyE, unadapted Gemma and trained Gemma candidate
on the same frozen instruction, security, multilingual, code and output format
corpora, vision/OCR smoke and matched CPU latency workload. Use the existing
release thresholds and independent human approval. Only then propose an
explicitly pinned, reversible runtime model switch; retain the current model
as rollback.

### Local verification record

| Command | Exit | Result |
|---|---:|---|
| `python3 -B training/gemma4_candidate.py --dataset "$EXPANSION"` | 0 | 2070 / 20 existing rows, 24 / 9 format quarantine / holdout, zero exact overlap |
| Same command with `--train` | 1 | PyTorch/CUDA training stack absent; zero optimizer steps |
| `python3 -B -m unittest training.test_gemma4_candidate -v` | 0 | 8 tests; 11 authored Python programs checked |
| `python3 -B -m unittest discover -s training -v` | 0 | 33 tests |
| `python3 -B -m unittest discover -s tests -v` | 0 | 851 total, 3 skipped |
| `python3 -B -m unittest discover -s eval -v` | 0 | 124 tests |
| `python3 -m compileall -q training src tests scripts` | 0 | Syntax compilation |
| `bash -n run.sh && bash -n scripts/smoke-api.sh` | 0 | Shell syntax |
| `npm ci --offline --ignore-scripts --no-audit --no-fund` | 0 | Existing locked frontend dependencies, no new dependency |
| `npm test -- --run tests/gemma-format-candidate.test.mjs` | 0 | 33 actual frontend parser/format fixtures; initial jsdom file-URL error corrected |
| `npm run typecheck && npm run lint && npm run build` | 0 | Frontend typecheck, lint and build |

The tests validate preparation, not trained model quality. No new live model generation, quantized artifact, or production promotion occurred.

Independent review confirmed the pinned simple-string template structure and rejected model promotion pending native processor/forward-backward evidence. The candidate now rejects unpinned files, probes required training dependencies and available VRAM, and publishes final artifacts as one directory; a failure-injection regression checks recovery before publication. Layer coverage and nonzero gradient checks on the actual model, full private V3 dataset admission, GGUF export and speed/quality comparison remain unresolved. Hosted CI covers Python checks, not the locally verified UI fixtures.

### Native tokenizer audit (actual upstream metadata, CPU only)

The pinned public tokenizer metadata was downloaded without weights. The initial checksum guard caught a one-character transcription error in `tokenizer_config.json`; the [exact upstream revision metadata](https://huggingface.co/api/models/google/gemma-4-E4B-it/revision/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c?blobs=true) independently confirms blob `6068e357379d36f823c377e30efb101fa2c67fe4`. All six tokenizer metadata files now match their pins. Transformers 5.27.1 / tokenizers 0.23.3 in an isolated Python 3.12 environment, offline, fast native GemmaTokenizer, closing token ID 106; p95 uses nearest rank. Run with a directory containing only the six pinned metadata files (no weights):

```sh
python -B training/gemma4_tokenizer_preflight.py --dataset "$EXPANSION" --snapshot "$TOKENIZER_SNAPSHOT" --system src/prompts/keye_system_v1.md
```

| Split | Encoded / total | Rejected |  Max tokens | p95 tokens |
|---|---:|---:|---:|---:|
| Reviewed expansion train | 2070 / 2070 | 0 | 831 | 529 |
| Existing holdout | 20 / 20 | 0 | 435 | 414 |
| Format quarantine | 24 / 24 | 0 | 487 | 481 |
| Format holdout | 9 / 9 | 0 | 495 | 495 |

The text template and assistant-only offsets passed for all 2,123 local rows without truncation. No private content was printed or uploaded. `AutoProcessor.from_pretrained` without a Torch/Torchvision stack failed at Gemma4VideoProcessor initialization even after Pillow was installed. The additional requirements address the missing dependencies, not a successful processor initialization. The Dot cloud computer also has no NVIDIA device/CUDA and 9.8 GiB RAM. No compatible free GPU session or private dataset transfer is authorized/verified; no training or new speed claim.
