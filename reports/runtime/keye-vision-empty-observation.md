# Pinned local vision: empty observation reproduction

## Change and motivation

I reproduced the adapter error (HTTP status 503, matching the previously observed live endpoint error) on baseline `865803bd8d0d657739a633fe5715ac2ebb9f6766` before changing any runtime code. The validator correctly rejected a provider response that stopped normally but contained no answer. I added targeted regression coverage so an empty completed response cannot become a successful visual observation.

## Metrics and verification

Existing loopback Ollama 0.40.26 advertised `moondream:1.8b` with vision/completion capabilities and manifest digest `55fc3abd386771e5b5d1bbcc732f3c3f4df6e9f9f08f1131f9cc27ba2d1eec5b`. Its template is `{{ if .Prompt }} Question: {{ .Prompt }}\n\n{{ end }} Answer: {{ .Response }}\n\n`, with stop strings `<|endoftext|>` and `Question:`. I observed those metadata values locally; they do not establish the cause of the empty result.

All three requests used the same in-memory 128×128 red/blue RGB PNG (454 bytes, SHA-256 `4e30fd42e5601d43f5de1f05d0210bb35a40f46a9516898e1121a9b2ebf84ef0`), the question "What colors are visible?", temperature 0, seed 42, 128 output tokens, 2048 context, keep-alive 0, local identity/capability verification before and after, and the visible-evidence/untrusted-image instructions. No real image was loaded.

| Attempt | Request | Provider output | Result | Wall time |
|---|---|---|---|---:|
| 1 | Existing `/api/chat` through actual LocalVision adapter | `message.content=""`, done true, stop, eval_count 1 | Rejected: Invalid local vision observation (503) | 31.94 s |
| 2 | Same adapter and safety text, changed only `Question:` to `Requested observation:` in injected transport | `message.content=""`, done true, stop, eval_count 1 | Same rejection | 21.17 s |
| 3 | Diagnostic-only native `/api/generate` with same safety text and question (no explicit question delimiter) | `response=""`, done true, stop, eval_count 1 | No observation to validate | 18.22 s |

The provider HTTP requests succeeded; no result was a valid visual observation. Attempt 3 was a diagnostic, not an endpoint success. Raw synthetic response snapshots are local, owner-readable only; their JSON serialization hashes are respectively `f6151fe515b7d94317556225f6eb0ec7fb33d4e7ac2005c3245baee515f92f75`, `ed7d867e540b4abefd4b0a0c56add374246b713d3dc91892d7705778bf6864b7`, and `e0c8387ac987cf7ed091ce41e64e62aeb98601d0436729cc47f8435d4e30c991`. These are diagnostic hashes, not promotion evidence.

Local checks (exit 0 each):

- `python3 -B -m unittest discover -s tests -p test_local_vision.py -v`: 14 passed.
- `python3 -m compileall -q src tests deploy scripts services/orchestrator api`: passed.
- `bash -n run.sh && bash -n scripts/smoke-api.sh`: passed.
- `python3 -B -m unittest discover -s tests -v`: 556 run, 553 passed, 3 skipped.
- `git diff --check`: passed.

## Residual risk and uncertainty

A one-token stop shows the provider did not produce usable text, not why. The isolated delimiter change and alternate native route did not fix it; the tested model/prompt pairing remains unusable on this fixture. A further separate diagnostic should test the model's shortest documented color query and inspect its local runtime/tokenizer compatibility, then evaluate an independently approved pinned vision alternative if necessary. Do not deploy a prompt lacking the existing safety constraints or switch the production model on this evidence. No vision-quality claim is warranted.

## Rollback path

Revert this documentation/test-only commit; no runtime behavior, threshold, model default, schema, or release gate was changed.

## Decision and acceptance criteria

The observed endpoint rejection is expected fail-closed behavior. Production vision is blocked; no successful inference is claimed. Candidate tests must confirm empty, whitespace-only, non-string, control-character, surrogate and oversized observations are rejected, including the HTTP endpoint. I left the existing Ollama daemon untouched and requested immediate model unload after each inference; no GPU spending or remote data transfer occurred.
