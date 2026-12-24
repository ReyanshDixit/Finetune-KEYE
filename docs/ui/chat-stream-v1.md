# Chat stream v1

The JSON Schema validates decoded Server-Sent Events (SSE) frames. The wire
uses `event: <name>` and `data: <JSON object>`, followed by a blank line. The
schema represents those separately as `event` and `data`, not as extra wire
JSON fields. Undeclared payload keys are rejected.

`message.usage` carries `message_id` and a `usage` value that resolves the
sibling Ray-owned `usage.schema.json`; it must not be duplicated in UI code.
The contract validates individual frames, not stream ordering, reconnect or
abort behavior. Those are Phase 1 and Phase 2 client responsibilities.

## Offline fixture

The mock fixture server is loopback-only and never invokes an LLM. The
fixture routes are `/success` and `/error`; they are not runtime endpoints.

```bash
python3 apps/web/e2e/mock_sse.py --port 8080
python3 -m unittest discover -s apps/web/e2e -p 'test_chat_stream_contract.py' -v
```

The test uses the existing pinned `jsonschema` package in
`scripts/dataset-expansion-requirements.txt`. The usage-reference test fails
closed if Ray's actual schema is missing. No placeholder usage contract is
accepted. Do not start UI integration before both contracts merge.
