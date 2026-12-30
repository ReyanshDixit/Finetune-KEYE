# Opt-in local image observations

KEYE remains a text-only Qwen model. The optional **Describe image** tool asks a distinct, pinned vision-language model through the existing local Ollama installation. Moondream 2 remains the default profile; the Qwen3-VL compatibility profile must be chosen explicitly. It does not modify the text adapter, default runtime model, training configuration or production gates. A visual observation is not forensic verification or a factual finding; authenticity, origin, identity and truth cannot be established from image pixels alone. Results always carry `verified: false` and are not included in chat history.

## Setup and use

The reviewed `moondream:1.8b` model is available in the [official Ollama library](https://ollama.com/library/moondream%3A1.8b) (Apache-2.0, 1,738,450,635 bytes of manifest layers). The SHA-256 of the [official registry manifest](https://registry.ollama.ai/v2/library/moondream/manifests/1.8b) is `55fc3abd386771e5b5d1bbcc732f3c3f4df6e9f9f08f1131f9cc27ba2d1eec5b`. The model is not automatically downloaded; explicitly install it if desired, then opt in when launching the runtime:

```sh
ollama pull moondream:1.8b
KEYE_VISION_ENABLED=1 python3 -m api.keye_chat
```

The separate experimental Qwen3-VL profile is available only with both feature and profile opt-ins:

```sh
ollama pull qwen3-vl:2b-instruct-q4_K_M
KEYE_VISION_ENABLED=1 KEYE_VISION_PROFILE=qwen3vl python3 -m api.keye_chat
```

The [official Ollama model](https://ollama.com/library/qwen3-vl:2b-instruct-q4_K_M) is Apache-2.0, 1.9 GB, pinned to the [registry manifest](https://registry.ollama.ai/v2/library/qwen3-vl/manifests/2b-instruct-q4_K_M) SHA-256 `afc393e3572c07db0bc84aa460d928a16c75f3fbb9ca9e0dccc4fbd2dafb573e`. There is no automatic fallback, tag override, or download in the runtime. Unknown enabled profiles fail at startup. Two actual synthetic color observations on an Intel Mac passed through KEYE with the Qwen3-VL profile: see the [compatibility report](../../reports/runtime/keye-qwen3vl-compatibility.md). This is not a quality or performance benchmark. Only a VLM consumes its own projected multimodal tokens; the text-only KEYE weights and token embeddings are not modified or extended. The image route accepts a single image per request. The separate ordered-frame API below is not native video ingestion or temporal embeddings.

Open the existing local KEYE web UI and use **Describe image**. Choose a non-interlaced RGB/RGBA 8-bit PNG up to 2 MiB and 1024×1024 pixels; JPEG, SVG, URLs, animation, palettes, private metadata and unsupported image types are rejected or stripped before inference. Color-profile metadata is stripped; this path is not suitable for calibrated color measurement. Images with unusual encodings should be exported to a standard RGB PNG offline. Image questions are limited to 500 plain-text characters. Disable the feature by omitting the opt-in environment variable at launch.

The [Ollama vision API](https://docs.ollama.com/capabilities/vision) accepts base64 image bytes inside a chat message. The runtime verifies the exact local model manifest and advertised vision capability before and after each inference. It never downloads a model, follows a redirect, forwards to a cloud endpoint, emits tools, stores image bytes in history or fetches remote image URLs. Trust still depends on the installed local Ollama service and host; daemon debug logging and OS caches are outside this application's control. The optional endpoint is loopback/same-origin only, accepts bounded JSON, admits at most one vision request before buffering its body, rejects concurrent attempts with HTTP 429, applies a 10-second absolute body-read deadline and returns plain-text results. Browser cancellation is not a guarantee of server-side cancellation. Provider reads use bounded socket timeouts, not an absolute daemon-processing deadline; tag checks before and after generation are not atomic cryptographic attestation of the inference process. Calls are never promotion evidence.

## Synthetic checks

```sh
python3 -B -m unittest discover -s tests -p test_local_vision.py -v
(cd apps/web && npm test -- --run tests/vision.test.tsx)
```

These checks exercise real PNG bytes through the actual endpoint using an injected local transport, and separately exercise the web control. They do not prove physical model quality. For an explicitly authorized live synthetic-only test, once the pinned model is installed, the following constructs a 128×128 RGB image containing red and blue halves entirely in memory and asks the pinned model a color question:

```sh
python3 -B - <<'PY'
import base64, struct, zlib
from services.orchestrator.vision import LocalVision, PINNED_DIGEST, PNG, _chunk
w = h = 128
row = b'\0' + b'\xff\0\0' * 64 + b'\0\0\xff' * 64
raw = PNG + _chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0)) + _chunk(b'IDAT', zlib.compress(row*h)) + _chunk(b'IEND', b'')
result = LocalVision(PINNED_DIGEST).analyze({'image': base64.b64encode(raw).decode(), 'question': 'What two colors are visible?'})
print(result)
PY
```

Report actual output and whether both colors were observed; retain `verified: false`. A single synthetic example is not a vision benchmark, human validation, or evidence of improved text-model reasoning.

## Known live inference blocker

A local synthetic color smoke on 2026-12-29 returned an empty observation from the pinned provider, even with successful HTTP transport and a normal stop. KEYE correctly rejects it with HTTP 503 rather than reporting a visual finding. Removing the reserved prompt delimiter and testing the native generation route did not resolve the empty output. This Moondream profile remains opt-in and blocked for functional use; see the [live reproduction report](../../reports/runtime/keye-vision-empty-observation.md).


## Experimental ordered-frame observations

A third explicit opt-in enables the two-frame endpoint only with the reviewed Qwen3-VL profile:

```sh
KEYE_VISION_ENABLED=1 KEYE_VISION_PROFILE=qwen3vl KEYE_VISION_FRAMES_ENABLED=1 python3 -m api.keye_chat
```

Send a local same-origin JSON `POST /v1/vision/frames` with exactly `{"frames": ["<base64 PNG 1>", "<base64 PNG 2>"], "question": "Describe the first frame and second frame in order."}`. Both entries must be non-interlaced 8-bit RGB/RGBA PNGs, each at most 512 KiB and 256×256 pixels. The aggregate encoded JSON body limit is 1,406,296 bytes; the existing 10-second absolute body deadline applies before model inference. The server strips metadata and forwards the canonical images in the original array order in one request to the pinned VLM. The new path uses a fixed 3072-token provider context and 120-second socket timeout, with the same single-image generation cap of 128 tokens; larger token demands fail closed. The single-image route keeps its 2048 context and 90-second timeout. Frames, images and text share the existing model admission slot and request rate limit.

The response contains plain-text `observation`, exact model tag, ordered `frames` metadata with 1-based indices and dimensions, `verified: false`, and an explicit limitation that still frames do not establish timing or events between them. It uses `Cache-Control: no-store`, is not added to chat history, and does not accept file paths, timestamps, URLs, raw video, or tools. The web UI displays **Describe video frames** only when the runtime advertises the additional `vision_frames_enabled` capability. It offers bounded browser-native decoding of a local MP4 or WebM file (20 MiB maximum, 0.25–30 seconds, 1920-pixel maximum edge and 1080p total pixel count). Selecting a file never sends it. Choose **Sample two frames** to decode exactly two local still frames at 25% and 75% of duration, scaled to 256-pixel maximum edge; browser seek targets may align to available decoded frames. Review the local PNG previews and explicitly choose **Analyze sampled frames** to submit only the two base64 PNG strings and the question. Raw video, audio, filename, seek timestamps, and previews never enter the request or chat history. The decoder has a 15-second deadline, checks the same bounded dimensions and duration after each seek, rejects a media stream whose metadata changes, and revokes its temporary object URL on completion, failure or cancellation. Native browser decoders can allocate internal buffers before metadata is inspected; these limits are not an absolute browser memory bound. Stop cancels the client operation; server-side inference may finish separately. Unsupported containers, metadata, codecs, decode errors, and oversized or invalid PNGs fail closed. Revoke this additional opt-in to return HTTP 404 without changing single-image or text behavior.

The real endpoint successfully identified the left/right colors in two synthetic still images (one request). See the [ordered-frame report](../../reports/runtime/keye-ordered-frame-observations.md). This is a narrow compatibility check, not video accuracy, temporal reasoning, forgery detection, or production readiness.

The [browser sampling report](../../reports/runtime/keye-browser-video-sampling.md) records the actual synthetic native-browser decode and mocked transport checks. Continuous video reasoning and audio analysis are not provided.


## Explicit visual follow-up in chat

When the runtime advertises both vision and the separately opted-in `visual_chat_enabled` capability (see [visual chat bridge](local-visual-chat.md)), an eligible local image or frame observation offers **Attach observation**. The button does not send a message. Only the next explicit new Send submits a bounded unverified text observation with the prompt; the web search selector is Off for this turn and the previous mode is restored afterwards. Remove attachment, changing sessions, Home, Edit, Retry, history clearing, capability loss or unmount clears the one-shot context. If capability loss or a transport switch races a visible pending attachment, the send is blocked and the draft remains; review the notice before explicitly sending again without the context. Raw pixels, file data, base64 and the attachment itself never enter persisted conversation history. The model's answer may mention its contents and follows normal chat history settings. No attachment is sent automatically or re-sent on retry.

The browser accepts the same 2048 UTF-8-byte, plain-text, non-base64-like bounds as the validated backend. It sends only to the existing local same-origin chat route; the backend independently validates capability, local request and observation schema, and fails closed if unavailable. See [the web attachment report](../../reports/runtime/keye-visual-chat-web-attachment.md).

## Native macOS text recognition (optional)

For printed or screenshot text, macOS Vision OCR is a separate local path, not an LLM or an image-understanding model. It requires a Mac with the native Vision framework and the Apple Swift command-line toolchain installed. Explicitly enable it alongside the already-pinned Qwen3-VL vision profile:

```sh
KEYE_NATIVE_OCR=1 KEYE_VISION_ENABLED=1 KEYE_VISION_PROFILE=qwen3vl KEYE_VISUAL_CHAT=1 python3 -m api.keye_chat
```

At the **loopback-only** local UI, `Read image text` performs OCR and `Describe image` asks the pinned VLM for visible objects and context. OCR uses the existing PNG validation (1024×1024, 2 MiB, checked pixel data, metadata stripped) and the same shared inference admission and local same-origin requirements. Only canonical PNG bytes enter the fixed Apple Swift helper through stdin; the application does not send images to the web, write them to disk, pass file paths, spawn a shell or execute text recognized from images. The helper returns bounded UTF-8 text (8 KiB maximum); no detected text is reported as such. Timeout is 30 seconds, including Swift startup. The initial recognition may be slower than warm executions. This is not forensic evidence, handwriting coverage, guaranteed reading order, arbitrary image-format support or verified transcription. The optional one-shot follow-up attaches the recognized text as unverified evidence, never raw pixels.

When keeping the existing private mobile launcher's 4288 frontend and 8191 API, enable the above environment flags only for that existing service as the owner chooses (retain its exact `--private-mobile-host` and HTTPS port). The private HTTPS preview intentionally continues to reject **all** `/v1/vision/*` requests; it must not proxy the local image tools. A second **localhost-only frontend** can share the existing loopback-only API and its single inference admission rather than starting another Ollama-backed runtime:

```sh
npm --prefix apps/web run dev -- --mode keye --port 4388 --strictPort
```

Open `http://127.0.0.1:4388/` and use the composer tools. Do not bind this dev UI to a LAN/public address or add it to Tailscale Serve. The API's `ocr_enabled` health flag represents configured availability, not guaranteed recognition quality. Omit `KEYE_NATIVE_OCR` to disable OCR, without changing pinned model identity, visual profile, or other routes. Existing private mobile chat remains unaffected.

### Live synthetic check (2026-12-30)

On the Intel Mac, I constructed a 512×256 RGB PNG containing a red square and the fictional text `ORANGE 314`, with no private image or external service. The reviewed `qwen3-vl:2b-instruct-q4_K_M` tag/digest matched local inventory and passed the full before/after verification. The actual local adapter replied: `A red square is visible on the left. The text on the right is "ORANGE 314".` in 51.909 s, with `verified: false`. The independently isolated native OCR HTTP route returned 200, `ORANGE 314`, `verified: false`, dimensions 512×256 and `Cache-Control: no-store` in 6.851 s; the same payload with a foreign Origin returned 403 in 0.002 s. This was one synthetic fixture, not a statistically valid speed or accuracy benchmark, and startup/model-load differences affect the comparison. No new model was downloaded or promoted.
