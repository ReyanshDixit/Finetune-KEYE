# Explicit pinned Qwen3-VL image compatibility profile

## Change and motivation

I tested a distinct local vision-language model to address the Moondream empty-output blocker documented in [the reproduction report](keye-vision-empty-observation.md). The text-only KEYE Qwen runtime, adapter, release thresholds, and default vision profile stay unchanged. The image profile still requires `KEYE_VISION_ENABLED=1`; Qwen3-VL requires the additional `KEYE_VISION_PROFILE=qwen3vl` selection. No fallback, external requests, or model downloads occur in KEYE's runtime.

The candidate reuses existing single-request admission, loopback-only transport, strict PNG canonicalization/metadata removal, pinned model and vision capability probes, plain-text output checks, untrusted-image instructions and unverified limitation. The request declares no tools. An unknown profile fails rather than falling back. This is a VLM using its own visual encoder/projector, not arbitrary embeddings injected into the text model.

## Metrics and verification

I fetched the [official model card](https://ollama.com/library/qwen3-vl:2b-instruct-q4_K_M) and [registry manifest](https://registry.ollama.ai/v2/library/qwen3-vl/manifests/2b-instruct-q4_K_M) before acquiring weights. Intel x86_64 Mac, 16 GiB memory, 257 GiB available disk, 67% system-wide memory-free estimate, 6.59 GB previously used swap, Ollama 0.40.26 (model card requires 0.12.7 or later); idle inference inventory. Verified config, license and parameters before model acquisition. Official distribution uses GGUF/Q4_K_M, Apache-2.0, and labels conversion provenance in its manifest. No dependencies or third-party executable code installed.

Three sequential, bounded pull attempts (720 s, 1050 s and 85.4 s) used existing partial files; first two stopped at their planned time boundaries, not stall. Final exit 0, Ollama verified digests and wrote the manifest. No paid GPU or service. Exact official manifest SHA-256: `afc393e3572c07db0bc84aa460d928a16c75f3fbb9ca9e0dccc4fbd2dafb573e`. Independent local SHA-256/size verification: all six blobs (including embedded original manifest) totaling 1,930,569,651 bytes passed.

| Blob | Bytes | SHA-256 |
|---|---:|---|
| Config | 206 | `2288b043131565ce643c8200cbfdec28f7621b84ffd7cc48336c812740e0b66a` |
| Model | 1,108,016,576 | `bd2179e37645d5435e0214e5399e5997408a7e9685ba527cbb60726e6a32fd99` |
| Projector | 822,540,352 | `4dc7bc5863d7fc3ad784acf677f72f009ab5fd3758855f1996b678b621817190` |
| License | 11,355 | `7339fa418c9ad3e8e12e74ad0fd26a9cc4be8703f9c110728a992b193be85cb2` |
| Parameters | 42 | `f6417cb1e26962991f8e875a93f3cb0f92bc9b4955e004881251ccbf934a19d2` |
| Original manifest | 1,120 | `afc393e3572c07db0bc84aa460d928a16c75f3fbb9ca9e0dccc4fbd2dafb573e` |

Installed manifest wrapper SHA-256 `92dbba19ee0fa4e6b9ea6cb49cec6f790b236230bea650fe972e5333c0df7d56`; its config/layers match the embedded registry manifest aside from the embedded-manifest descriptor and conversion provenance metadata. The local `/api/tags` digest equals the pin, and `/api/show` advertised completion, vision and tools; no remote host/model. KEYE sends no tool declarations and rejects tool-call or thinking outputs.

Actual endpoint smoke at candidate commit `9d784051c4e6e18d56aa928a3cc02b9bf393123e` via `KEYE_VISION_ENABLED=1 KEYE_VISION_PROFILE=qwen3vl python3 -B -`, private local synthetic-only JSON result SHA-256 `22f921cfed3ba2e92f8cd0560552ca46b210e84508ab6e61552886818f539744`. Started a temporary KEYE HTTP server with the explicit profile; text runtime was a placeholder only to avoid unrelated text inference, but vision used the real loopback Ollama transport and exact model. Each request used a separate 128×128 RGB PNG generated entirely in memory, question "What two colors are visible?", existing safety instructions, temperature 0, seed 42, 128 generation tokens, context 2048, keep-alive 0. Existing validator checked the model before and after each actual inference.

| Separate synthetic image | Bytes / SHA-256 | Actual HTTP | Actual observation | Elapsed | Result |
|---|---|---:|---|---:|---|
| A: red and blue halves | 454 / `4e30fd42e5601d43f5de1f05d0210bb35a40f46a9516898e1121a9b2ebf84ef0` | 200 | red and blue | 45.108 s | Pass |
| B: green and yellow halves | 448 / `54c08e31407b0b185a4ea2f768a0eec5e6fb12641bb862b14ba0746564e39746` | 200 | green and yellow | 41.832 s | Pass |

Both returned the exact pinned tag, `verified: false`, 128×128 dimensions, and the existing unverified-observation limitation. Exit 0, 2/2. The temporary endpoint was closed and `/api/ps` showed an empty model inventory. No private image or user data used. These are two individual frame-level observations, not an ordered multi-frame request or video model test.

Final branch adds only a stricter candidate constructor pin check after the actual smoke (same model, digest and request), tests and documentation. Local checks on the final code:

- `python3 -B -m unittest discover -s tests -p test_local_vision.py -v`: exit 0, 16/16.
- `python3 -m compileall -q src tests deploy scripts services/orchestrator api`: exit 0.
- `bash -n run.sh && bash -n scripts/smoke-api.sh`: exit 0.
- `python3 -B -m unittest discover -s tests -v`: exit 0, 580 run, 577 passed, 3 skipped.
- `git diff --check`: exit 0.

## Residual risk and uncertainty

These two easy fixtures do not establish real-world visual accuracy, OCR, adversarial-image resistance, calibration, throughput, or latency on other hardware. Wall times are slow on the available Intel CPU; no production latency gate or text evaluation threshold is changed. Moondream remains the existing default with the documented blocker. No video file ingestion, temporal reasoning, arbitrary multimodal embedding injection, or native video verification was implemented.

## Rollback path

Omit the optional `KEYE_VISION_PROFILE=qwen3vl` to retain the previous explicitly enabled vision profile, or omit `KEYE_VISION_ENABLED=1` to disable vision. Revert this isolated patch if needed; no persisted schema, runtime default, text model weights, gate or adapter promotion changes. Installed candidate model remains a separate local asset, not a tracked artifact.

## Decision and acceptance criteria

I observed correct color descriptions for two synthetic images through the guarded endpoint. The experimental profile may be reviewed as opt-in single-image support only. Independent code review, tests and CI are required before merge. Production readiness remains gated separately.
