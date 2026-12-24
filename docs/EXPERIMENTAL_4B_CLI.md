# Explicit experimental Qwen3 4B chat

## Change and motivation

Expose the stronger already-downloaded local package through the terminal
without switching the default model or granting tools, external network
access or model-controlled actions. Use the shared multilingual system
prompt, bounded histories and validated response metadata. Pin the package
tag, digest and size before and after each generation request.

## Metrics and verification

```bash
printf '%s\n' /quit | ./run.sh interactive --model qwen3-4b
python3 -m unittest discover -s tests -v
bash -n run.sh
```

Choose a session title and run directly in the terminal:

```bash
./run.sh interactive --model qwen3-4b --title "My Assistant"
```

Use `/title New Name` in chat (or `/title` to inspect the current title).
Titles are bounded to 80 safe, single-line Unicode characters, remain local
and nonpersistent, and never enter model prompts or change a global terminal
or editor setting. The title appears in the prompt. Use `/reset` to clear
conversation history and `/quit` to exit.

In VS Code, open the repository and choose **Terminal > Run Task >
Local Assistant: Experimental Qwen3 4B Chat**. The repository's
`.vscode/tasks.json` starts a dedicated terminal task explicitly; there is
no automatic execution or change to global VS Code preferences. Rename the
session in chat as above.

CLI starts without PyTorch or Docker for this local-only mode. The tests
exercise pinned inventory, untrusted messages, incomplete output, unexpected
tool actions and auto-selection rejection. The separate generation pilot
records actual model outputs. CLI startup and fixture transport tests do
not establish semantic quality.

A prior live CLI greeting produced a polite English response in 17.79 seconds,
then an otherwise completed Hinglish follow-up was rejected. The identical raw
replay ended with U+1F60A, 26 generated tokens and finish reason `stop`.
The deterministic regression now exercises that exact replay through the
terminal presentation validator. It preserves the original awkward wording
("Main bahut naya hai") and removes only the standalone decorative suffix
from display, with the normalization flag. Raw strict validation continues to
fail. This is evidence of the previous rendering failure and a presentation
fix, not an improvement in language generation, grammar, latency or semantic
quality. The system prompt and model weights are unchanged.

## Residual risk and uncertainty

This is an unpromoted 4B quantized model, not the future trained adapter.
The local daemon's inventory is trusted; it is not independent attestation
of model bytes. The conservative byte limit is not exact tokenization.
The model may hallucinate, emit disallowed formatting, truncate answers,
or respond slowly. The terminal reports a reason for invalid output and explicitly
labels partial responses as incomplete; they do not enter the conversation history.
Only in the experimental 4B terminal display, a small allowlist of standalone
decorative greeting faces/waves can be removed with an explicit
`display_normalized=true` notice. Raw model content is unchanged and retained
in bounded session history; strict raw-output validation and evaluation
remain unchanged. Unsupported symbols, unsafe control tokens, malformed fences,
quoted/code content requiring removal, and emoji-related prompts are not normalized.
The normalization is presentation only, not proof the underlying model met
formatting, language or accuracy gates.
No universal language fluency, security or speed guarantee.

## Rollback path

Exit the experimental session and use the unchanged default selection or
revert the merge. No model file, running session or production endpoint is
replaced.

## Decision and acceptance criteria

All code checks must pass; experimental mode requires explicit selection.
No production promotion or public deployment.

### Visible synthetic-only VS Code dialogue test

Run `Local Assistant: Live Synthetic Dialogue Test` in VS Code using
Terminal > Run Task. The separately named task sends three fixed synthetic
prompts through the actual CLI and shows replies as they arrive. It writes
only these synthetic test results to a unique ignored local log; ordinary
interactive chats are not recorded. The separate experimental interactive
task remains available to the user. A successful task execution does not
mean its generated answers are correct.
