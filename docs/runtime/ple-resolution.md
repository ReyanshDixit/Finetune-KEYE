# Gemma E2B split per-layer embedding resolution

**Gate: artifact structure and bytes verified; isolated Colab Q4 native CPU load and generation smoke passed. Mac load and quality remain unverified.** The actual trained candidate is E2B, not E4B; upstream weight equivalence was not re-established. The trained adapter was preserved at the time of this historical diagnostic.

The free Colab T4 runtime had 12.67 GiB RAM. The official monolithic BF16 converter and official PLE-only converter were both terminated by OS memory pressure. Peak RAM for either attempt was not recorded; the allocation limit and termination are evidence, not a measured peak. No claim of under 1 GiB conversion RAM is made.

Pinned official llama.cpp: [9bee005774b5366bc7c2c1202785b70b9169ec28](https://github.com/ggml-org/llama.cpp/tree/9bee005774b5366bc7c2c1202785b70b9169ec28). The official Ubuntu x64 release archive b13852 SHA-256 is `62927c0cfcea705df8f2186c2ccf180957b825a90ab811f158c3c24f7a341894`. The official converter successfully exported the split BF16 backbone, then the official quantizer produced both quantized variants.

```sh
python3 convert_hf_to_gguf.py /path/to/merged --no-ple --outtype bf16 --outfile keye-e2b-backbone-BF16.gguf
llama-quantize keye-e2b-backbone-BF16.gguf keye-e2b-backbone-Q4_K_M.gguf Q4_K_M
llama-quantize keye-e2b-backbone-BF16.gguf keye-e2b-backbone-Q5_K_M.gguf Q5_K_M
```

The separate PLE file was created with the pinned `GGUFWriter` using memory-mapped BF16 bytes from `model-00002-of-00005.safetensors`, source name `model.language_model.embed_tokens_per_layer.weight`, shape `[262144,8960]` and offset range `[0,4697620480]` relative to the safetensors data section. The writer emitted `per_layer_token_embd.weight` and streamed the mapped tensor bytes without allocating the full tensor. A `GGUFReader` confirmed the single tensor, shape `(8960,262144)`, BF16 and equality of the source tensor and written tensor SHA-256:

`3744312fd5dab49236b8c03ea050d4c6bd471a915a2001b783a9823d25a6a7d0`

The streaming export took 147.05 seconds. The true peak process RSS was not instrumented. This is the proven existing split export, not proof that the proposed row-chunk algorithm in another repository was executed.

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| BF16 backbone | 4613684512 | `cbf517cb644c2385f3e24ce7ff863d86f7063b2c8bb95489babae200a67d01dd` |
| Q4_K_M backbone | 1499917184 | `bd8bb0fce19eb9c29a7da09bd4714683b4d486514106b0b205184a174c027a9a` |
| Q5_K_M backbone | 1700555648 | `26428d0d0497dbfbe6999f771ce33c02ccb7b3a952481010a33cde534ccec9e6` |
| Shared BF16 PLE | 4697622144 | `bfee8cb485904b0743e1ea3f37f61f3ea54accf713abb9c14017074c45386cc9` |

## Private transfer and native smoke test

Keep the runtime alive until the three candidate files and `candidate-export-manifest.json` are saved locally. Use the authenticated Colab Files pane to download from `/content/keye-e2b-split-gguf-candidate/`. The notebook is private; no public link, credential scraping, external upload or automated download endpoint is introduced. Once the downloads have completed, place them in one private directory. The importer checks the exact pinned byte lengths, digests and lineage, copies only the named files and rechecks them before publishing the new directory. It refuses overwrite, symlinked files and inconsistent metadata. It does not claim to perform a private Colab download itself.

```sh
./scripts/download_artifacts.sh --source ~/Downloads/keye-colab-downloads --destination ~/keye-artifacts
```

The exact [upstream model documentation](https://github.com/ggml-org/llama.cpp/blob/9bee005774b5366bc7c2c1202785b70b9169ec28/docs/models.md) uses `--shard` to add the separate PLE. Its [argument parser](https://github.com/ggml-org/llama.cpp/blob/9bee005774b5366bc7c2c1202785b70b9169ec28/common/arg.cpp) defines `--lazy-mode on` as reading eligible tensor rows from disk on demand **requiring mmap**. `--no-mmap` (or `--load-mode none`) is therefore incompatible with lazy PLE and the driver rejects that combination. An isolated native smoke run after checksum import requires the exact clean upstream build, idle memory state and no production resident model:

```sh
llama-cli -m ~/keye-artifacts/keye-e2b-backbone-Q4_K_M.gguf --shard ~/keye-artifacts/keye-e2b-ple-BF16-streamed.gguf --load-mode auto --lazy-mode on --ctx-size 2048 --threads 6 --n-gpu-layers 0 -n 32 -p 'Provide a one sentence Python explanation.'
```

The root coordinator ran the pinned official executable in the free Colab runtime against the exact Q4 backbone and shared PLE:

```sh
llama-cli -m keye-e2b-backbone-Q4_K_M.gguf --shard keye-e2b-ple-BF16-streamed.gguf --lazy-mode on -c 512 -t 2 -n 16 -ngl 0 --single-turn --simple-io -p 'What is 2 + 2? Answer briefly.'
```

The process exited 0 after native lazy PLE load and generation, with prompt processing 34.7 tokens/s and decode 3.5 tokens/s (Colab CPU, two threads, 512 context, 16-token cap). The completion contained partial thinking only, not a verified mathematical answer. This confirms Q4 split loading on that machine, not output quality, Q5 loading, Mac speed or production readiness. Until Mac load, output quality, exact source lineage and regression suite are verified, this remains an exploratory artifact and cannot replace the current model.
