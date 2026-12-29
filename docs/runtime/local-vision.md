# Opt-in local image observations

KEYE remains a text-only Qwen model. The optional **Describe image** tool asks a distinct, pinned Moondream 2 vision-language model through the existing local Ollama installation. It does not modify the text adapter, default runtime model, training configuration or production gates. A visual observation is not forensic verification or a factual finding; authenticity, origin, identity and truth cannot be established from image pixels alone. Results always carry `verified: false` and are not included in chat history.

## Setup and use

The reviewed `moondream:1.8b` model is available in the [official Ollama library](https://ollama.com/library/moondream%3A1.8b) (Apache-2.0, 1,738,450,635 bytes of manifest layers). The SHA-256 of the [official registry manifest](https://registry.ollama.ai/v2/library/moondream/manifests/1.8b) is `55fc3abd386771e5b5d1bbcc732f3c3f4df6e9f9f08f1131f9cc27ba2d1eec5b`. The model is not automatically downloaded; explicitly install it if desired, then opt in when launching the runtime:

```sh
ollama pull moondream:1.8b
KEYE_VISION_ENABLED=1 python3 -m api.keye_chat
```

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

A local synthetic color smoke on 2026-12-29 returned an empty observation from the pinned provider, even with successful HTTP transport and a normal stop. KEYE correctly rejects it with HTTP 503 rather than reporting a visual finding. Removing the reserved prompt delimiter and testing the native generation route did not resolve the empty output. The feature remains opt-in and is not ready for use; see the [live reproduction report](../../reports/runtime/keye-vision-empty-observation.md).
