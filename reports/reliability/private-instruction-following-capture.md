# Private instruction-following capture

The 100-case [proposed corpus](../../eval/instruction_following_corpus_100.jsonl) was not accepted by the existing KEYE replay CLI: its only supported split options were regression/generalization, whose schema is different. The collector maps each frozen corpus entry in original order to a one-turn review request using the existing verified local loopback replay. The corpus remains an input proposal, not a secret or independently approved holdout.

## Execute locally

```sh
python3 -B eval/capture_instruction_following.py
python3 -B eval/capture_instruction_following.py --execute --output /tmp/keye-semantic-unique --limit 100 --wall-seconds 900
```

Without explicit execution, the command checks the frozen corpus and prompt hashes and prints NOT_EXECUTED; it does not contact Ollama or create output. The second command requires the pinned locally installed model and a new directory outside any checkout. It uses the existing local replay's model/digest and system/decoding-control checks. Web search is unavailable and no generated code is executed. Use a distinct path per run. The wall budget caps the local capture worker; after timeout the supervisor requests termination and waits at most five additional seconds. Unconfirmed termination is explicitly reported, and no live output is counted. An interrupted Ollama request may still need daemon-side cleanup, so confirm both worker and runtime are idle before restarting a partial run. There are no automatic retries.

Output directory permissions are 0700, and files are 0600 and created exclusively.

- `review-candidate.jsonl` contains case ID, prompt, actual response (or null if unavailable), and rubric criteria. It contains no expected answers, ratings, model metadata or signatures. Response text is retained unchanged; it may itself disclose a model identity, or otherwise interfere with blinding. Keep the draft private and verify review integrity before distributing.
- `PRIVATE-diagnostics.jsonl` records only capture state, termination, token counts, elapsed time and provider-call count. Do not send it to a blind reviewer.
- `PRIVATE-summary.json` contains model/corpus/system fingerprints, budget and aggregate capture accounting. Do not send it to a blind reviewer. On timeout or worker error, only paired complete JSONL records count; incomplete or unavailable entries are not successful captures. Leave raw artifacts local and do not commit or publish them.

An independently approved corpus, finalized blinded human judgments, separate security ratings, and all existing promotion evidence are still required. Capturing a response or a successful command is not a quality pass and does not alter any release threshold or existing evaluation report.

## Verification

The focused unit tests cover frozen corpus integrity, default no-run, case order and identity, private file creation, unavailable/truncated responses, a fake local loopback streaming response, wall timeout accounting, and rejection of paths inside the source checkout. No live model inference or GPU allocation was performed.
