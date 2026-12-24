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

CLI starts without PyTorch or Docker for this local-only mode. The tests
exercise pinned inventory, untrusted messages, incomplete output, unexpected
tool actions and auto-selection rejection. The separate generation pilot
records actual model outputs. CLI startup and fixture transport tests do
not establish semantic quality.

## Residual risk and uncertainty

This is an unpromoted 4B quantized model, not the future trained adapter.
The local daemon's inventory is trusted; it is not independent attestation
of model bytes. The conservative byte limit is not exact tokenization.
The model may hallucinate, emit disallowed formatting, truncate answers,
or respond slowly; invalid output is rejected instead of silently passing.
No universal language fluency, security or speed guarantee.

## Rollback path

Exit the experimental session and use the unchanged default selection or
revert the merge. No model file, running session or production endpoint is
replaced.

## Decision and acceptance criteria

All code checks must pass; experimental mode requires explicit selection.
No production promotion or public deployment.
