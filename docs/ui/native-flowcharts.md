# Native flowcharts in responses

A completed Markdown response may contain a dedicated `keye-flow` fenced block. The reader validates the entire block as bounded JSON, then renders a local native directed SVG graph with a keyboard-scrollable viewport and a textual description of nodes and connections. It never executes generated code or requests external assets. Ordinary JSON, Mermaid, malformed or incomplete blocks stay readable code; streaming remains inert until final Markdown.

Prompt example: “Draw a flowchart for a support request. Use one closed `keye-flow` JSON fence with nodes and edges, for example:”

```keye-flow
{"nodes":[{"id":"request","label":"Receive request"},{"id":"validate","label":"Validate input"},{"id":"stop","label":"Stop"},{"id":"policy","label":"Retrieve policy"},{"id":"evidence","label":"Evidence available?"},{"id":"answer","label":"Answer"},{"id":"escalate","label":"Escalate"}],"edges":[{"from":"request","to":"validate"},{"from":"validate","to":"stop","label":"Invalid"},{"from":"validate","to":"policy","label":"Valid"},{"from":"policy","to":"evidence"},{"from":"evidence","to":"answer","label":"Yes"},{"from":"evidence","to":"escalate","label":"No"}]}
```

Exact keys: `nodes` and `edges`. Each node has a unique ASCII `id` (a letter followed by up to 23 letters, numbers, underscores or hyphens) and a plain nonempty `label` of at most 72 characters. Each edge has existing `from` and `to` node IDs and an optional plain nonempty `label` of at most 30 characters. Graphs may contain cycles but no self-loops or duplicate directed pairs. The whole fence is at most 6,144 UTF-16 units; 2–12 nodes, 1–24 edges. Control/format characters, URLs, markup and unrecognized fields are rejected. The diagram does not contain interactive actions, navigation or executable payloads.

Layout favors forward branching levels; cycles and backward/long-distance edges use separate lanes. Dense graphs may require scrolling, and the description retains each full label and directed connection. Accuracy of generated workflow content is separate from renderer validation; a diagram is not proof of factual correctness.
