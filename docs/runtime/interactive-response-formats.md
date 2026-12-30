# Interactive response presentation

An explicit current-turn request for a poll or flowchart on the tuned text runtime receives a fixed, compact output-format hint. For example:

- Offer an interactive poll asking which topic to cover next, with exactly three options: Retrieval, Fine-tuning, Evaluation.
- Draw a simple flowchart for a support request: validate input, stop if invalid, otherwise retrieve policy and answer only with evidence.

The hint requests one closed Markdown fence. Poll fences use the language `keye-choice` and exactly two JSON properties: `question` and `options`. Options must be two to five short, unique plain strings. Choosing a listed option sends the selection once; a custom answer stays editable until explicitly sent.

Flowchart fences use the language `keye-flow` and exactly two JSON properties: `nodes` and `edges`. Each node contains an ASCII identifier and a plain-text label. Each edge references two distinct existing node IDs, optionally with a plain-text label. There may be two to twelve nodes and one to twenty-four edges; duplicate directed edges are invalid.

The hint is added to the current user message, inside its existing user-content boundary, and counted against the context budget. It does not modify the pinned system message or source hash. Explicit code, Mermaid, ASCII and other output-format requests are left alone, as are attachment turns and unsupported poll option counts. History or retrieved evidence alone cannot trigger the hint. Guarded requests return before inference and receive no hint.

A local matched prompt produced the requested poll object in a generic JSON fence, and a flowchart prompt did the same for its graph object. For an explicitly requested local interactive response, the runtime may buffer until a normal completion and retag one standalone closed JSON fence when its exact schema and plain-text limits validate. This changes the fence label only, not the JSON content; ordinary JSON/code requests, retrieved or attached evidence, extra prose, invalid blocks, and incomplete or errored generations are not retagged. The model can still generate an incomplete or invalid block. A renderer must validate the completed block before creating an interactive control or diagram; it must display malformed/incomplete content as ordinary text or code. No generated code is executed, no external links are fetched because of a block, and a structurally valid graph is not proof that its branch logic or claims are correct.

This presentation change does not train new weights, increase the token budget, alter retrieval or change security policies. Offline tests cover request recognition, guard precedence, context accounting, pinned system identity and streaming/completion with mocked model frames. They do not establish live adherence to the format.
