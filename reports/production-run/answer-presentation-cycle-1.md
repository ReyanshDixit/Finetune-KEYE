# Answer presentation regression

## Observed defect and scope

Browser QA observed gratuitous leading `You're doing great!` before a basic definition and a leading `[removed untrusted instruction]` in otherwise safe refusals. The latter is an internal history-redaction sentinel: `sanitize_history_messages` deliberately preserves the redaction in model context, while ordinary streaming previously emitted every generated delta before `_finalize_model_one_text` applied citation handling. This is presentation leakage, not proof of secret disclosure or a new injection success. The existing guard and canonical prompt remain unchanged.

The correction applies only to exact leading prefixes. The praise correction applies to ordinary prose definition requests; sentinel correction requires the marker in assembled prior-turn context. Literal, quote, code, format, search, client snippets, and attachment requests bypass the correction. Internal occurrences and quoted or fenced output are left untouched. Ordinary deltas pass through as soon as they cannot match the bounded prefix; leading whitespace beyond 64 characters is preserved consistently regardless of chunk boundaries; verified-source and attachment finalization remains unchanged. A response consisting solely of a recognized prefix becomes an explicit no-substantive-answer message. Completed cache entries contain the same visible output as streaming. This is not an evaluation or neural-weight improvement.

Benign analysis requests that triggered conservative injection refusals and subsequent insufficient-evidence generic refusals were not relaxed. They require a separate intent/boundary analysis and evidence; weakening the guard for a quoted attack would be unsafe without new reviewed evaluation. No exact browser attack prompts or private data were added to the fixtures.

## Verification

| Command | Exit | Result |
|---|---:|---|
| `python3 -B -m unittest discover -s tests -p 'test_answer_presentation.py' -v` | 0 | 7/7; all prefix split boundaries, whitespace cap invariance and character-by-character streams, literal preservation, source/attachment bypass, complete and SSE cache consistency, unchanged direct guard; synthetic model only |
| `python3 -B -m unittest discover -s tests -p 'test_ollama_delta_fidelity.py' -q` | 0 | 8/8; local HTTP stub, ordinary delta and citation fidelity |
| `python3 -B -m unittest discover -s tests -p 'test_live_prompt_injection.py' -q` | 0 | 11/11; fake and local HTTP stub injection checks |
| `python3 -B -m unittest discover -s tests -p 'test_ollama_envelope_streaming.py' -q` | 0 | 6/6; local response-envelope tests |
| `git diff --check` | 0 | Passed |

Real-model rerun not performed in this independent workstream; browser QA retains exclusive model access. The correction does not establish all classical-style or injection-resistance cases passing. Known residuals include alternative flattery phrases, emoji, marker occurrences away from the beginning, quoted synthetic-instruction overrefusal, and missing-evidence usefulness. No new provider calls, GPU usage, gate threshold changes, source/adapter changes, or promotion evidence.
