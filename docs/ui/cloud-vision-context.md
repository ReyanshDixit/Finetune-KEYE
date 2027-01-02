# Sky-cloud chat, local photo observation and conversation memory

The existing chat interface is restyled with the locally vendored [Inter v4.1](https://github.com/rsms/inter/tree/v4.1) variable font (SIL OFL included), high-contrast ink, sky-blue accents, 28 px panel/control corners, and brief transitions with reduced-motion support. Code remains monospaced for readability. The existing source, poll and diagram parsers and schemas remain the security boundary; diagrams use rounded nodes and maintain an accessible textual description. Poll selections still submit a single answer through the existing guarded chat transport.

## Image observations

On a Mac with the Swift toolchain and Vision framework, opt in on a verified KeyE setup:

```sh
KEYE_NATIVE_IMAGE_VISION=1 ./run.sh start --profile full-q4
```

An available local observer is advertised by `/healthz`. The plus button opens the browser's native photo picker synchronously; the separate tools button retains web controls. iOS and Android decide whether their picker offers Photos, Files, or Camera. The application cannot force the operating system into one gallery. Only explicit selection and analysis submit a photo. The browser converts supported formats (including JPEG and browser-decodable HEIC) to a bounded PNG, scales to 1024 px and enforces input and output size bounds; the server independently canonicalizes and strips metadata. Invalid/unsupported inputs fail closed.

Apple Vision generates local image category predictions and visible-text OCR. The user may attach the unverified observation to the next local-only chat message. Gemma receives bounded text evidence, not pixels. This is not a trained multimodal LLM, arbitrary visual question answering, identity recognition, or proof of authenticity. No remote model, raw attachment persistence, external image upload or new dependency is introduced. The image path shares inference admission/rate limits and loopback same-origin checks, the existing prompt-injection audit, and no web search on attachment turns. Network-exposed/Tailscale preview still rejects vision routes; remote image support needs a separately authenticated transport and security review.

## Memory and context

Saved conversation history remains opt-in and session-scoped; there is no model self-training or cross-chat memory. For native Gemma, the client sends no more than eight prior complete turns (the existing security check permits 16 historical messages), always includes the current user message, and ranks older relevant pairs against query words while retaining recent turns. An exact UTF-8 wire bound is enforced; history is never modified by context selection. A 500,000-character synthetic conversation exercises recall of an older relevant fact. This does not mean the model processes 500,000 tokens or characters at once.

The default model window remains 2,048 tokens. Existing hardware-gated `--tuning chat` (32,768 tokens) and `--tuning agent` (65,536 tokens) permit 128 KiB and 256 KiB assembled request bodies for local same-origin connections, respectively. The API derives those limits from the actual configured native provider, never a client-supplied claim; the context builder removes less relevant complete historical pairs under word-budget pressure, and the provider repeats exact tokenizer preflight with at most eight additional pair-removal attempts. The pinned system prompt and final user turn remain intact, and the request is rejected if they alone exceed the verified window. When server-side selection removes earlier history, the browser displays a separate notice. Each message still has the 32,768-character security limit; the model's output allowance, prompt, and other context consume the same token budget. A long transcript is a retrieval problem rather than unlimited attention. No new context training or context-window accuracy claim is made.

Existing agentic web retrieval and source citations remain in place. Property questions may use the configured public search/knowledge sources; no verified real-estate listing feed is configured or claimed. No static answer corpus is added.

## Verification

Run `python -m unittest discover -s tests -v` and from `apps/web`, `npm ci`, `npm run typecheck`, `npm run lint`, `npm test`, `npm run build`. New fixture tests check image canonicalization, opt-in provider scope, no web calls with image observations, input injection blocking, native picker invocation, and a 500k-character archive recall with bounded selected history. Swift Vision requires an unlocked supported Mac; real photo classification, HEIC decoding on device, physical iOS picker, and matched large-context model tests remain hardware acceptance gates. Do not enable remote vision or call this release production-qualified without those checks.

Local verification on the Linux build host: 994 backend tests (986 passed, 8 skipped), 131 eval tests, 254 frontend tests, TypeScript typecheck, unused-symbol lint, production build, compile and diff checks passed. The additional local-same-origin extended-body HTTP regression was also run successfully; the five native-image/context tests pass together. A full concurrent frontend pass initially exposed a timing-sensitive lazy-render test; the focused rerun and bounded two-worker full rerun passed without loosening the test. Actual browser preview was blocked by loopback connection refusal and the unavailable Chromium executable/download. No target Mac/iPhone visual or performance result is claimed.
