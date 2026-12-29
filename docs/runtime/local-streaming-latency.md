# Local response latency

The pinned KeyE text model runs on the Intel MacBook Pro (six physical cores, twelve logical cores, 16 GiB RAM, 0 bytes of VRAM reported by Ollama). CPU decoding remains the main cost for longer answers. The earlier [CPU preflight](../../reports/runtime/keye-live-cpu-preflight.md) measured warm first tokens around 0.6 seconds but total times of 4.07–9.72 seconds. Its cold first token took 14.79 seconds. The 100-request production latency gate is still unverified.

## Thread setting comparison

On December 30, 2026, local time, I ran two matched short-prompt pairs, sequentially, with the pinned `keye-v1-tuned:latest` model digest `c4b1e02e01361532fd9c22d3e99296adcb61536c6040206b57154d0c2a4c2244`, pinned system prompt hash `80fd54f002209ac3aa729de233f2bc1a86290755474ddef989cea684efdead63`, temperature 0, seed 42, 2048 context and a 24-token cap. Each pair had identical response hashes. No paid compute or model changes.

| Pair | Thread setting | First content (s) | Total (s) | Load (s) | Output tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Existing default, warm | 0.704 | 1.171 | 0.001 | 4 |
| 1 | Explicit 6, reload | 16.541 | 17.074 | 8.739 | 4 |
| 2 | Explicit 6, warm | 0.754 | 4.928 | 0.001 | 24 |
| 2 | Existing default, reload | 13.018 | 17.452 | 5.111 | 24 |

This is a small diagnostic, not a valid production benchmark or controlled warm/warm comparison. Pair 2 hit the output cap in both arms. Changing runtime options forced a model reload, and the explicit thread setting has no demonstrated advantage; the existing model and inference defaults remain unchanged.

## Streaming behavior

The text-model transport used to buffer its entire response when it began with a recognized assistant response wrapper. It now delivers the ordinary answer body as it arrives, withholding potentially incomplete markers. Closing markers are not displayed. Reasoning markers and invalid completions continue to fail closed. Search and local attachment answers still require their existing final verification before delivery.

The web renderer now opens a fenced code box as soon as the opening fence and newline arrive. It displays the body incrementally without an extra language heading; language information is retained for accessibility and syntax highlighting. Copy is enabled after completion. This improves time to visible content, not model decode throughput. No evaluation threshold, security gate, model digest or runtime default changed.

Live browser smoke test: the prompt "Write a Python function to count vowels in a string. Code only in a fenced code block." produced a visible headerless code region while streaming within 5.27 seconds of the click, visible partially generated highlighted code by 8.54 seconds, and completed by 13.43 seconds (50 reported completion tokens). These are browser observation upper bounds, not instrumented time-to-first-token or a matched before/after benchmark. The code-copy icon was disabled during the partial answer and enabled on completion. The user-facing preview remained open.
