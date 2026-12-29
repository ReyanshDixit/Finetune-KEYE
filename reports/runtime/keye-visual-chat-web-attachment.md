# Explicit one-shot local visual attachment

## Change and motivation

I wired the already reviewed local visual-chat bridge into the web composer. On a runtime with both vision and the separate `visual_chat_enabled` health capability, eligible unverified image or sampled-frame results offer an explicit Attach observation button. Nothing is submitted on observation, sample, attach or remove. The pending notice explains the next-new-message scope, local-only web setting, and retention caveat. The attachment is held only in ephemeral component/ref state; it is not a conversation message, draft, local history record, image, frame, video, or file.

The next explicit new Send (not edit/retry) consumes the attachment immediately, keeps the web mode visually Off during that turn and sends only the existing chat request with the validated nested retrieval field:

```json
{"messages":[{"role":"user","content":"What is visible?"}],"retrieval":{"visual_observation":{"kind":"unverified_visual_observation","text":"Synthetic red square on a blue background.","verified":false}}}
```

The browser matches the backend 2048 UTF-8-byte/plain-text bound, rejects long base64-like sequences, image data URLs, unsafe controls and invalid surrogate code points, and reconstructs the exact three-field observation. The runtime transport refuses visual attachments to a non-local/custom endpoint. The existing Vite proxy already accommodates `/v1/chat/stream`; no proxy or backend changes were needed. The backend independently checks the explicit capability and loopback same-origin request and disables web retrieval on attached turns. No client retry/fallback infers a new attachment.

## Metrics and verification

Tested synthetic browser responses and fetch/SSE fixtures; no additional model, GPU, network calls or new dependencies. Tests verify capability gating, explicit action, exact nested request, no raw filename/data, temporary Web Off and restoration, next-request non-reuse, no attachment in saved chat history, Remove/new session/feature-disable/edit/retry/history-clear behavior, rejected over-limit or encoded input and custom endpoint, and explicit video observation attach without sending another request. The existing browser sampler and single-image tests remain intact. Recorded local checks from the existing pinned web environment:

- `npm run typecheck` and `npm run lint`: exit 0.
- Initial focused attachment/vision/frame tests: 14/14 exit 0.
- Initial full `npm test -- --maxWorkers=1`: exit 0, 71/71 across 11 files.
- Review race regressions: first focused run 7/8, transport-switch blocked the request but its notice was cleared by passive cleanup. Preserved the blocking notice and reran final `npm run typecheck`, `npm run lint`, `npm test -- --maxWorkers=1` (73/73 across 11 files) and `npm run build`: all exit 0.
- `git diff --check`: exit 0.

The separately merged [backend bridge](../../docs/runtime/local-visual-chat.md) and [ordered-frame endpoint](keye-ordered-frame-observations.md) provide their own actual model evidence; this change is the frontend wiring, not a new live-model benchmark.

## Residual risk and uncertainty

The attachment is an unverified text claim, not image pixels, native video, a trusted source or proof of authenticity. The local text model's answer can include or paraphrase the observation and is retained according to normal chat history settings; later turns may have that ordinary conversation context. No claim that responses are factually correct or that a browser/UI path proves production model quality. A health advertisement can be stale; both callback render/attachment and send synchronously require the actual local runtime transport, and a pending render/ref mismatch or invalidated capability blocks the send, clears the attachment, preserves the draft and displays an explicit notice. The backend remains the final fail-closed gate and no automatic web fallback or retry is used. A review regression switches the transport and invokes Send before passive cleanup; another invokes Send while a stale pending UI remains after capability loss. Both must make no request and retain the draft. The visual functionality is disabled unless explicitly enabled.

## Rollback path

Disable the local visual-chat runtime capability or revert this frontend-only PR. The existing chat transport for normal boolean/automatic web mode, single-image and video-frame analysis remain unchanged. No persisted schema, model default or release-gate changes.

## Decision and acceptance criteria

Explicitly attached, bounded unverified text can enter exactly one new local chat request. It is not automatically submitted, re-used, or persisted as an attachment. Backend validation, independent review, frontend lint/typecheck/tests/build and hosted checks are required before merge.
