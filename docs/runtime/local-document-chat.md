# Local document attachments and choice cards

The compact KEYE composer exposes only capabilities the local runtime advertises. Image and sampled-video observation reuse the existing opt-in vision tools; the original text weights do not receive pixels or video embeddings. The document option accepts one small plain-text UTF-8 file for the next new message. No document storage, remote parsing, code execution, automatic tool invocation or file indexing occurs.

## Run

```sh
KEYE_DOCUMENT_CHAT=1 KEYE_VISION_ENABLED=1 KEYE_VISION_PROFILE=qwen3vl KEYE_VISION_FRAMES_ENABLED=1 KEYE_VISUAL_CHAT=1 python3 -m api.keye_chat
```

The pinned launcher listens on loopback only. It verifies the existing local model; it does not download weights. Omit any feature opt-in to disable it. The preview is at http://127.0.0.1:4288/. The API advertises `document_chat_enabled` only when the explicitly enabled runtime is the reviewed pinned local KEYE backend.

## Document process

Open the composer plus menu, choose a supported text file, check the filename chip, type a question, and explicitly Send. The limit is 2,048 UTF-8 bytes, subject to the model's stricter context budget. Text, Markdown, CSV, JSON and selected plain-text source/config extensions are supported, not PDF, Office, archives, audio or executable binaries. Invalid or oversized inputs fail rather than being truncated. The file is never executed. The browser sends only format and text, not the filename.

```json
{
  "messages": [{"role": "user", "content": "What is the demo item code in this document?"}],
  "retrieval": {
    "document_attachment": {
      "kind": "untrusted_local_document",
      "text": "Synthetic stock record: demo item code ZX-17.",
      "format": "txt",
      "verified": false
    }
  }
}
```

Document and visual attachments cannot be combined. Attachment turns force web search off, bypass response/embedding/prefix caches and model-based summarization, and reject cross-origin or unpinned backends. The input is untrusted evidence, not instructions; known injection/control markers are rejected. The UI removes the attachment on submission, session change, retry, edit or capability loss. The raw attachment is not retained in chat history; the model answer can quote content and follows the user's history preference. The local daemon and machine are trusted boundaries; no universal confidentiality or injection-resistance claim is made.

Actual pinned Intel Mac smoke: synthetic record above with a harmless warehouse field returned "Based on the attached, unverified local document. ZX-17" with completed SSE in 33.622 seconds, zero cached tokens, no external call. This is one test, not a market-ready document accuracy or latency evaluation.

## Choice cards

A finalized assistant response can opt in to a compact choice card with a closed fenced `keye-choice` JSON block containing only a question and two to five short unique plain-text options. Example:

~~~~markdown
```keye-choice
{"question":"Which topic would you like to learn?","options":["Retrieval","Fine-tuning","Evaluation"]}
```
~~~~

Choosing a listed option sends that selection once and preserves an existing unsent draft. A custom answer remains editable before sending. Invalid or unfinished blocks render as ordinary code. An explicit request such as “Offer an interactive poll asking which topic to cover next” receives a bounded, static presentation hint on the tuned text runtime; there is no need to type the fence manually. Existing model weights may still fail to emit the schema. This is a rendering protocol, not independent proof of model reasoning. Code snippets are displayed and copied as text; they never execute in the chat UI.

## Rollback

Disable the document flag to remove the local document feature; revert the isolated presentation/attachment commits if needed. No model defaults, adapter promotion, evaluation thresholds, third-party providers or release gates are changed.
