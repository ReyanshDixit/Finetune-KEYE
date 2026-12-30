# Frozen live diagnostic — blocked

This is machine diagnostic evidence only; it does not satisfy human_semantic_cases or format_cases and must not be used as a human rating.

The existing 100-case corpus passed its immutable-file and structure preflight. The 100 deterministic format fixtures are present. The pinned model could not be started: Mac offline; fallback has no Ollama. The live capture command additionally failed closed under its existing output-path check (the fallback places the writable directories under checkout ancestors). I did not bypass that check. No live rows were scored; there is no live pass rate or failure list.

| Command | Exit | Result |
|---|---:|---|
| `python3 -B eval/capture_instruction_following.py` | 0 | NOT_EXECUTED; validated frozen 100-entry input |
| `python3 -B eval/capture_instruction_following.py --execute --output /tmp/keye-v3-live-diagnostic --wall-seconds 1800 --limit 100` | 2 | output must be a new directory outside the repository |
| `python3 -B tests/test_format_cases_corpus.py` | 0 | 14 deterministic methods; not live model evidence |
| `python3 -m api.keye_chat` | 1 | ModelUnavailableError: local model host is unreachable |

## Input inventory, not evaluation results

| Instruction category | Planned | Live scored |
|---|---:|---:|
| format_compliance | 20 | 0 |
| reasoning_trace_depth | 20 | 0 |
| factual_correction | 20 | 0 |
| multi_turn_instruction | 20 | 0 |
| language_and_register | 20 | 0 |

| Format fixture criterion | Available | Live scored |
|---|---:|---:|
| markdown_to_text | 25 | 0 |
| markdown_to_safe_html | 25 | 0 |
| sanitize_html | 20 | 0 |
| json_envelope | 15 | 0 |
| code_fence | 15 | 0 |

Reconnect the original Mac and verify the pinned loopback service. Run the capture command using a new owner-only output directory outside every repository; review the actual captured results and separately exercise model format requests. Do not turn deterministic formatter fixtures into live responses or submit machine scores to reviewed evidence.
