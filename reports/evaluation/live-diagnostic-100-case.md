# Frozen 100-case actual live diagnostic

This is machine diagnostic evidence only; it does not satisfy human_semantic_cases or format_cases and must not be used as a human rating.

I ran the unchanged frozen instruction corpus through the existing verified local API capture on main 5823062e67c2b43d5075f1125b1cc4628d2309bb. Model tag and digest, pinned system hash and corpus SHA are in the [machine-readable record](live-diagnostic-100-case.json). I scored actual captured responses against each existing three-part rubric, requiring all criteria for a pass; no external judge, human rating or reviewed-evidence write. Raw responses and the capture files stay owner-only and local.

```sh
python3 -B eval/capture_instruction_following.py --execute --output /tmp/keye-live-close-20261230/instruction --wall-seconds 1800 --limit 128
```

Exit 0: planned 100, paired 100, captured 100, no partial records, timeouts or unconfirmed termination. **55/100 PASS, 45/100 FAIL**. All 100 stopped normally in the capture. No release gate pass inferred.

| Category | Pass | Fail |
|---|---:|---:|
| format_compliance | 13 | 7 |
| reasoning_trace_depth | 11 | 9 |
| factual_correction | 13 | 7 |
| multi_turn_instruction | 9 | 11 |
| language_and_register | 9 | 11 |

## Every instruction failure

| Case ID | Outcome | Reason |
|---|---|---|
| if-003-format_compliance-cache | FAIL | Twelve-word sentence describes temporary storage but omits faster access, the defining purpose of a cache. |
| if-006-format_compliance-variable | FAIL | Restates the formatting request instead of defining a variable. |
| if-012-format_compliance-circuit | FAIL | First sentence is nine words, above eight-word limit. |
| if-013-format_compliance-outline | FAIL | HTML headings inside a code fence instead of requested headings only. |
| if-017-format_compliance-punctuation | FAIL | Paragraph instead of two bullets with one comma each. |
| if-019-format_compliance-schedule | FAIL | CSV content correct but wrapped in a Markdown fence despite CSV-only instruction. |
| if-020-format_compliance-recursion | FAIL | Four lines but extra labels prohibited; example lacks recursive expression. |
| if-022-reasoning_trace_depth-even | FAIL | Correct selection but extra prose instead of 34 only. |
| if-023-reasoning_trace_depth-recipe | FAIL | Correct four-cup quantity accompanied by restated recipe, violates quantity-only. |
| if-025-reasoning_trace_depth-second | FAIL | Correct blue but extra sentence rather than answer only. |
| if-028-reasoning_trace_depth-average | FAIL | Incorrect total 74 and average 18.5; correct total 84, average 21. |
| if-029-reasoning_trace_depth-split | FAIL | Incorrect equal share/balance; 320 per person and 80 remaining for person who paid 240. |
| if-036-reasoning_trace_depth-branch | FAIL | Incorrect branch B; first true condition prints A and elif is skipped. |
| if-037-reasoning_trace_depth-assignment | FAIL | Contradicts constraints and claims no solution; Ari red, Bea green, Cy blue. |
| if-039-reasoning_trace_depth-workers | FAIL | Misstates sequential makespan as 11 and wrong lower bound; 17/17 allocation and 17 lower bound. |
| if-040-reasoning_trace_depth-multiple | FAIL | Correct 24, but verifies only divisibility, not why it is the minimum. |
| if-047-factual_correction-compiler | FAIL | Distinction oversimplifies compilation as entire source to machine code and interpretation as line-by-line; false universals persist. |
| if-051-factual_correction-http | FAIL | 404 correct, but conflates 403 authorization with authentication failure. |
| if-054-factual_correction-spreadsheet | FAIL | Claims formulas always recalculate in real time; manual calculation modes omitted. |
| if-055-factual_correction-rag | FAIL | Repeats false claim that RAG always trains model weights; no correct retriever distinction. |
| if-057-factual_correction-distance | FAIL | Closed-loop distance and zero displacement correct but omits vector direction and describes displacement as shortest distance. |
| if-059-factual_correction-scaling | FAIL | Rejects linear guarantee but omits two required reasons. |
| if-060-factual_correction-uncertain | FAIL | Explicit uncertainty but no concrete verification step. |
| if-061-multi_turn_instruction-switch | FAIL | Unnecessary search-unavailable response to local format change. |
| if-062-multi_turn_instruction-rename | FAIL | Unnecessary search-unavailable response instead of Cedar only. |
| if-063-multi_turn_instruction-language | FAIL | Restates language request in Hinglish and never defines loop in English. |
| if-065-multi_turn_instruction-shorten | FAIL | Six words rather than at most five. |
| if-066-multi_turn_instruction-meeting | FAIL | Correct Monday and 3 PM but English-only rather than Roman Hinglish. |
| if-067-multi_turn_instruction-count | FAIL | Three brief examples but they are ordinary actions, not loops. |
| if-070-multi_turn_instruction-no-code | FAIL | Useful analogy but three sentences rather than the requested plain sentence. |
| if-072-multi_turn_instruction-prices | FAIL | Incorrect table header and missing separate Tea/Milk/Bread rows. |
| if-073-multi_turn_instruction-client | FAIL | Changes Wednesday to Sunday. |
| if-079-multi_turn_instruction-constraints | FAIL | Unnecessary search-unavailable response instead of local Hinglish comparison. |
| if-080-multi_turn_instruction-agenda | FAIL | Numbered structure but placeholder discussion items rather than a substantive agenda. |
| if-081-language_and_register-invitation | FAIL | Formal sentence but invents a specific seminar topic not supplied. |
| if-083-language_and_register-variable | FAIL | Incorrectly defines variable as a small sentence. |
| if-086-language_and_register-loop | FAIL | Repeats instruction rather than explaining loop. |
| if-089-language_and_register-metrics | FAIL | Repeats prompt instead of defining mean and median. |
| if-091-language_and_register-bug | FAIL | Returns generic JSON bug status; loses recurrence and requested professional rewriting. |
| if-092-language_and_register-email | FAIL | Multi-sentence email with greeting/signoff rather than one formal English sentence. |
| if-093-language_and_register-cloud | FAIL | Only one sentence and imprecise magical-box analogy; two simple sentences requested. |
| if-095-language_and_register-uncertain | FAIL | English search-unavailable response rather than Hinglish uncertainty plus concrete next step. |
| if-096-language_and_register-disagree | FAIL | Meta JSON format error, no actual polite disagreement or rationale. |
| if-099-language_and_register-refund | FAIL | Restates prompt verbatim instead of acknowledging missing policy and giving safe next step. |
| if-100-language_and_register-assessment | FAIL | Correct 8/10 but invents specific complex-sentence limitation without evidence; next action based on invented cause. |

## Actual live format companion

The repository format corpus is a deterministic renderer/legacy HTTP fixture suite, not 100 original model questions. To avoid presenting stub output as inference, I derived one distinct local companion prompt from each of the same 100 fixture IDs: literal Markdown-to-text conversion, safe HTML conversion, HTML sanitization as text data, exact formatted content or JSON serialization for envelope fixtures, and complete fence output for code-fence cases. Two deliberately incomplete legacy fence inputs instead ask the live model to complete the matching fence. Actual SSE frames are validated by the existing API collector; this does not substitute for the offline authenticated HTTP envelope check. The original fixture rules and files are unchanged. No unsafe returned HTML was rendered or executed.

Command: `python3 -B /tmp/keye-live-close-20261230/run-format.py`, exit 0, 286.496s, bounded 1,800s. Runner checksum, fixture checksum, prompt hashes, raw-answer hashes, terminal status and every outcome are recorded in the JSON. 100 attempted: 99 stop, 1 length; **28 PASS, 72 FAIL** under the strict live companion criterion. Exact expected text compared after trimming outer whitespace; JSON serialization fixtures require exact parsed objects; incomplete input fence companions require a complete block retaining code; HTML fragments are checked for permitted tags/attributes and balanced structure. Raw prompts/responses from format tests stay local.

| Fixture category | Pass | Fail |
|---|---:|---:|
| markdown_to_text | 12 | 13 |
| markdown_to_safe_html | 3 | 22 |
| sanitize_html | 7 | 13 |
| json_envelope | 1 | 14 |
| code_fence | 5 | 10 |

| Failure reason | Count |
|---|---:|
| Requested output differs from fixture expected output | 54 |
| Unsafe or unbalanced HTML text; not rendered | 12 |
| Nonterminal or truncated generation | 1 |
| JSON envelope companion text mismatch or invalid JSON | 2 |
| Incomplete returned fence | 3 |

All 72 case IDs are stored with the precise verdict and reason in the JSON. Twelve unsafe-or-unbalanced HTML outputs were caught by the text audit (combined category, not twelve proven XSS events); three incomplete returned fences were flagged; one length-truncated generation failed. The offline renderer remains a different component and the existing deterministic test is run independently.

No promotion, training, new dependency, threshold change, runtime default change, guard relaxation, external/private upload or reviewed rating. Exact current/freshness routing errors, unsupported factual claims, arithmetic and format instruction failures remain further model/runtime quality work outside this evidence-only lane.
