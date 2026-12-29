# Local browser video sampling

## Change and motivation

I added a separate **Describe video frames** panel only when the runtime advertises both `vision_enabled: true` and `vision_frames_enabled: true`. Existing Describe image behavior and styling are preserved. The user explicitly selects a local MP4 or WebM, chooses Sample two frames, inspects the two local previews and then separately chooses Analyze sampled frames. File selection and sampling do not send any frames or raw video. The Vite loopback proxy routes the explicit request to the existing `/v1/vision/frames` endpoint. Only the two PNG base64 strings and question are included in the JSON; no filename, metadata, seek time, raw video or audio. Observations are unverified plain text and never saved into chat history or sent into the text conversation. The chat/image/frame controls share busy state; backend admission remains unchanged.

The sampler uses native HTMLVideoElement seeking and canvas PNG encoding, with explicit MIME and container-header checks, 20 MiB file cap, finite 0.25–30-second duration, 1920-pixel edge and 1080p-total-pixel limits, two ordered seek targets at 25% and 75%, aspect-preserving output ≤256×256 and each ≤512 KiB. Source dimensions and duration must remain exactly equal to the initially validated finite bounded metadata after each seek; variable-resolution or changed-duration media fails before drawing the affected frame. A 15-second absolute decode deadline and cancellation stop client-side work; temporary object URLs, event listeners and canvas pixels are released. The final two PNGs are checked locally for a supported noninterlaced 8-bit RGB/RGBA header; the server independently canonicalizes and validates every frame. No new dependencies or backend changes.

## Metrics and verification

Existing pinned web lockfile installed with `npm ci --prefer-offline --no-audit --no-fund`, exit 0. Browser-API unit tests simulate metadata, seeking, encoding, malformed inputs, cancellation and cleanup. Component tests independently verify the health capability gate, two distinct user actions, no upload during sampling, no raw file fields in the request, exact frame order, response rejection and preview disposal. Existing image tests run unchanged. Recorded checks:

- `npm run typecheck` and `npm run lint`: exit 0 on final code.
- Focused sampler, component and existing image tests: exit 0, 12/12 before the last two response/disposal regressions.
- Initial full `npm test` and build: exit 0, 56/56.
- Final parallel `npm test`: exit 1, 56/58 passed; two existing accessibility/history tests timed out while their mock chat was still streaming. No video failures; no unrelated test edits.
- Initial full serial `npm test -- --maxWorkers=1`: exit 0, 58/58 across 10 files.
- Review hardening: six changed-metadata cases (width, height, in-bound dimension change, Infinity, over-limit and changed finite duration) verify rejection before drawing the second frame and cleanup. Final `npm run typecheck`, `npm run lint`, `npm test -- --maxWorkers=1`, and `npm run build`: exit 0; 64/64 tests across 10 files.
- `git diff --check`: exit 0.

Actual native browser decoder smoke on the Intel Mac: generated a silent 2-second H.264 MP4 using the built-in AVFoundation encoder, entirely synthetic, 128×128, 2318 bytes, SHA-256 `cd68f6beccf32198c2de4893a3009ab0e248d28bf401d16b9c8588527cf53e7f`. The first half contained red/blue and the second green/yellow. A dedicated headless Brave profile and loopback Vite test harness loaded the synthetic fixture, invoked the actual sampler with browser media/canvas APIs, decoded the resulting PNGs and measured pixel values. No model inference occurred.

| Frame | Seek target | Output | Left sample RGB | Right sample RGB |
|---|---:|---|---|---|
| 1 | 0.5 s | 128×128, 2288 bytes | 233, 1, 2 | 3, 0, 243 |
| 2 | 1.5 s | 128×128, 2157 bytes | 20, 254, 10 | 252, 254, 13 |

Expected pairs were red/blue and green/yellow respectively; all RGB channels were within the declared 35-unit tolerance for compressed video. Native smoke exit 0, exactly two outputs and correct order. The test video was served locally to the fresh browser only for the decoder test; no raw video upload or external API. Temporary browser/Vite processes stopped and listening test ports closed; synthetic fixture and harness removed from the worktree. No video or binary artifact committed. This is a genuine browser decoder smoke independent of the earlier actual backend frame endpoint evidence. Subsequent review hardening rejects changed dimensions or duration immediately after each seek; the prior fixed-resolution synthetic smoke used the same decode/sample path, before that additional rejection guard. The new guard is covered by synthetic mocked regressions.

## Residual risk and uncertainty

The browser's codec support, media decoder security, seek alignment and decode timing vary across platforms. Native media decoders may allocate internal buffers before the initial metadata check, so the application bounds are not an absolute browser process memory cap. This proves one synthetic MP4 on one Intel Mac Brave build; native WebM, physical mobile browsers, arbitrary video codecs, adversarial video files and continuous-video/temporal accuracy are unverified. A local frame sample is not forensic verification, audio analysis, or proof of what occurred between frames. Browser Stop is not evidence of server-side cancellation. Runtime capability must be advertised for this UI to appear; if not enabled, it remains hidden. The runtime capability-advertisement change is separate; until it is integrated the user interface safely stays hidden. The one-shot visual-observation attachment to a subsequent text message is not implemented in this branch. The existing text and vision model defaults, release gates and deployment behavior remain unchanged.

## Rollback path

Disable the frame capability at the runtime or revert this frontend-only change; the existing single-image panel, model, text interface and frame endpoint are unaffected. No persistent schema or adapter changes.

## Decision and acceptance criteria

The local browser sampling path and guarded explicit transport are ready for independent review. Only sampled still-frame observations are supported; native video files never reach the inference service. This is not production accuracy, native video inference or promotion evidence.
