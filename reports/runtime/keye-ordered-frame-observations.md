# Bounded ordered still-frame observations

## Change and motivation

I added an explicit local two-frame endpoint `POST /v1/vision/frames` behind all three opt-ins: `KEYE_VISION_ENABLED=1`, `KEYE_VISION_PROFILE=qwen3vl`, and `KEYE_VISION_FRAMES_ENABLED=1`. It accepts exactly two canonical PNGs in array order, not video files. Each frame is at most 256×256 and 512 KiB, aggregate encoded body cap 1,406,296 bytes. It uses existing loopback/same-origin checks, metadata stripping, a 10-second absolute body deadline, one shared model admission slot and request rate limit across text/images/frames, the VLM's fixed digest and capability checks before/after model use, and the strict existing response validator. No model fallback, tools, retrieval, image storage, or change to text defaults.

The Qwen3-VL VLM consumes its own projected image tokens; this is not arbitrary embedding injection into KEYE's text-only Qwen model. Output is always unverified and explicitly disclaims proof of events between frames.

## Metrics and verification

The prior direct provider test on exactly the same synthetic input showed HTTP 400 at 2048 context: request of 2117 tokens exceeded the available 2048. With separately fixed 3072 context, direct provider check passed in 87.148 seconds; its recorded response SHA-256 was `6798d66bd3a2b8b2a8251e58fc586f4524a64aaa1d62010e95ca2a29aa0ba2fb`. That provider-only check was not an HTTP KEYE endpoint test.

The new route uses 3072 context and a 120-second socket timeout for the frame path only; single-image context 2048 and timeout 90 seconds remain unchanged. Provider reads have bounded socket timeouts, not absolute daemon-processing deadlines. Existing generation cap 128, temperature 0, seed 42, keep-alive 0. Same pinned model `qwen3-vl:2b-instruct-q4_K_M` official manifest SHA-256 `afc393e3572c07db0bc84aa460d928a16c75f3fbb9ca9e0dccc4fbd2dafb573e`, independently verified local manifest/blob checks in [the compatibility report](keye-qwen3vl-compatibility.md).

I ran the actual temporary KEYE server with the three opt-ins and a placeholder text runtime to avoid unrelated text inference; the frames endpoint used the real local Ollama transport. The two 128×128 RGB PNGs were generated entirely in memory, with no real video, user data, or remote call:

| Order | Synthetic fixture | SHA-256 |
|---|---|---|
| 1 | Left red, right blue | `4e30fd42e5601d43f5de1f05d0210bb35a40f46a9516898e1121a9b2ebf84ef0` |
| 2 | Left green, right yellow | `54c08e31407b0b185a4ea2f768a0eec5e6fb12641bb862b14ba0746564e39746` |

Question: "What are the left and right colors in the FIRST image and SECOND image? Answer the two pairs in order." The real same-origin endpoint response was HTTP 200, `Cache-Control: no-store`, `verified: false`, exact pinned model name, ordered 1-based frame indices and dimensions matching both fixtures, and the frame-specific limitation. The observation was:

> The left color in the first image is red, and the right color is blue.
> The left color in the second image is green, and the right color is yellow.

Elapsed wall time 90.676 seconds including server shutdown. Process exit 0, order/expected synthetic colors checked, owner-only local JSON result SHA-256 `5eeb65576db7e2dfe0fe26f95d32e82d1ab58e8f223c2ee609dd0f19b8dc0e12`. Temporary server shut down; active model count after request 0. No spending or downloads.

Focused tests passed at the live candidate. The final narrow adjustment preserves the legacy single-image malformed-header checks exactly; the frame path, limits and actual inference payload remain unchanged. Final local checks, all exit 0:

- `python3 -B -m unittest discover -s tests -p test_local_vision.py -v`: 24/24 passed.
- `python3 -B -m unittest discover -s tests -p test_stream_admission.py -v`: 6/6 passed.
- `python3 -m compileall -q src tests deploy scripts services/orchestrator api`: passed.
- `bash -n run.sh && bash -n scripts/smoke-api.sh`: passed.
- `python3 -B -m unittest discover -s tests -v`: 588 run, 585 passed, 3 skipped.
- `git diff --check` and staged diff check: passed.

## Residual risk and uncertainty

One two-frame synthetic request is not production-quality video understanding, continuous time, audio, event chronology, motion, forgery detection, OCR, or authenticity verification. Even two easy color frames take approximately 91 seconds on this Intel CPU; larger token demands can fail closed. The model's responses remain untrusted text. The frame route is an API only, does not decode raw video or extract frames, and is disabled unless explicitly opted in. The text model and production release gate are unchanged.

## Rollback path

Omit `KEYE_VISION_FRAMES_ENABLED=1` to disable frames (HTTP 404) while preserving existing single-image behavior; omit the vision feature opt-in to disable both. Revert this isolated patch if required. No persistent content schema, model weights or thresholds changed.

## Decision and acceptance criteria

One actual ordered two-frame endpoint request passed all fixture expectations and transport/response checks. Offline bounds, default-disabled profile, canonicalization, shared admission and rate limiting, malformed input, cross-origin, no-store and fail-closed response tests are required before merging. Independent review and hosted checks remain required. Native video ingestion and production readiness remain separate gaps.
