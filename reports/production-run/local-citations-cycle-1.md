# Local response citation integrity regression

## Evidence and cause

Browser QA observed an ordinary local turn following prior web searches produce a `Sources:` footer containing an unrelated URL and an impossible retrieval timestamp when the current turn had zero retrieval tokens. The response streamed before validation and completed. No live database access was demonstrated. Prior assistant citations remain in conversational context; their presence is not proof of current request retrieval, and the exact neural cause of the echo is not established.

Previously `_verify_source_urls` covered responses with retrieved sources and local attachments, but ordinary no-source responses streamed directly; `_cached_completion` and `_store_cached_completion` did not reject the false retrieval claim. The new narrow runtime check rejects a generated `Sources:` URL plus `(retrieved ...)` assertion when no current source is retained. Existing source-verification and attachment rules remain intact. Ordinary URLs, quoted or fenced code/literal text, and an explicitly requested exact literal copied from the prompt are preserved. This is membership/provenance protection, not semantic entailment verification or new model capability.

## Behavior and latency

- If the actual retained assistant history contains a structured citation, an ordinary local answer is buffered before emission; an unsupported footer causes the existing citation-unverified refusal rather than any generated citation. This trades first-delta latency for fail-closed integrity only on the relevant retained history. Explicit literal/code requests bypass the full-history buffer.
- Otherwise ordinary deltas continue immediately except a bounded partial `Sources:` marker; only the possible suffix is held. If the suffix is unsupported after prior deltas were emitted, the stream terminates with `citation_unverified` (not `message.completed`) and never exposes the suffix. This does not retroactively verify earlier prose. Valid literal suffixes are emitted unchanged.
- Invalid output is not cached, and an exact invalid cached entry is evicted before regeneration. A valid regenerated response remains cacheable. Length-capped completions receive the same output check.
- This check deliberately targets structured English retrieval assertions. Unstructured source claims, alternative languages/labels, and factual claims without citations remain separate evaluation gaps. It does not assert all hallucinations have been solved. No latency measurements or live model reruns were performed in this workstream.

## Offline verification

| Command | Exit | Evidence |
|---|---:|---|
| `python3 -B -m unittest discover -s tests -p 'test_local_citations.py' -v` | 0 | 7/7; synthetic model, history/no-history, stop/length, impossible and stale timestamp, all split boundaries, Unicode, safe URL/quote/code preservation, cache rejection and eviction |
| `python3 -B -m unittest discover -s tests -p 'test_response_cache_keys.py' -q` | 0 | 7/7 |
| `python3 -B -m unittest discover -s tests -p 'test_grounded_reasoning.py' -q` | 0 | 14/14 |
| `python3 -B -m unittest discover -s tests -p 'test_ollama_delta_fidelity.py' -q` | 0 | 8/8 |
| `python3 -B -m unittest discover -s tests -p 'test_answer_presentation.py' -q` | 0 | 7/7 |
| `python3 -B -m unittest discover -s tests -p 'test_lossless_deltas.py' -q` | 0 | 7/7 |
| `python3 -B -m unittest discover -s tests -p 'test_live_prompt_injection.py' -q` | 0 | 11/11 |
| `git diff --check` | 0 | Passed |

No real attack prompts, private data, source/adapter changes, runtime model defaults, canonical system prompts, release gate thresholds, or promotion evidence modified. Real-model confirmation is pending independent browser QA.

## Independent correction and verification

The optional Markdown blockquote/indented-code exemption was rejected after two corrections still allowed an unquoted continuation source to bypass validation. I removed the exemption, preserving ordinary quoted/fenced literals; ambiguous Markdown source claims fail closed. Added regression for mixed quoted/unquoted source entries. Final citation 8/8, action 4/4, presentation 7/7, grounded reasoning 14/14 (33/33) independently accepted. The actual false-action case Q54 matched the narrowly limited truthful-response rule; different explicitly named objects and fiction are unchanged.

Full Python unit suite 722 run, 3 skipped, exit 0; eval suite 104/104, exit 0; compileall, shell syntax, git diff check and protected file diff exit 0. These are deterministic checks, not model release evidence.
