"""Reproduce frozen synthetic HTML reference checks without rendering or executing a program."""

import json
from html.parser import HTMLParser
from pathlib import Path
import re
import sys

if __package__:
    from .validate_functional_v2 import ROOT, Invalid, MAX_REFERENCE_BYTES, fixture_key, read_jsonl, validate
else:
    from validate_functional_v2 import ROOT, Invalid, MAX_REFERENCE_BYTES, fixture_key, read_jsonl, validate


TAGS = set("""a abbr article blockquote button caption cite code dd details dl dt fieldset figcaption
figure form h1 h2 img input kbd label legend li main meter nav ol optgroup option p pre progress section
select summary table tbody td textarea th thead time tr ul""".split())
ATTRIBUTES = set("""alt aria-describedby aria-label cols datetime for high href id label low max min name
optimum role rows scope src start step title type value""".split())
VOID = {"img", "input"}
ID = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")
ASSET = re.compile(r"[A-Za-z0-9_-]{1,64}\.png\Z")
MAX_NODES = 512
MAX_DEPTH = 32


class Node:
    def __init__(self, tag=None, attrs=None):
        self.tag = tag
        self.attrs = attrs or {}
        self.contents = []

    def children(self):
        return [item for item in self.contents if isinstance(item, Node)]

    def descendants(self):
        for child in self.children():
            yield child
            yield from child.descendants()

    def text(self):
        return "".join(item.text() if isinstance(item, Node) else item for item in self.contents)


class Fragment(HTMLParser):
    """Strict subset of the authored fixtures, not a browser parser or sanitizer."""

    def __init__(self, source):
        super().__init__(convert_charrefs=True)
        if not isinstance(source, str) or len(source.encode("utf-8")) > MAX_REFERENCE_BYTES or "\x00" in source:
            raise Invalid("invalid or oversized HTML reference")
        self.root = Node()
        self.stack = [self.root]
        self.ids = set()
        self.nodes = 0
        self.feed(source)
        self.close()
        if len(self.stack) != 1 or not self.nodes:
            raise Invalid("unclosed or empty HTML reference")

    def handle_starttag(self, tag, attrs):
        if tag not in TAGS or len(attrs) > len(ATTRIBUTES):
            raise Invalid("unsupported static element")
        values = {}
        for key, value in attrs:
            if key not in ATTRIBUTES or key in values or value is None:
                raise Invalid("unsupported or duplicate static attribute")
            values[key] = value
        if "id" in values:
            value = values["id"]
            if not ID.fullmatch(value) or value in self.ids:
                raise Invalid("invalid or duplicate ID")
            self.ids.add(value)
        if "href" in values and (tag != "a" or not values["href"].startswith("#")
                                 or not ID.fullmatch(values["href"][1:])):
            raise Invalid("unsupported static href")
        if "src" in values and (tag != "img" or not ASSET.fullmatch(values["src"])):
            raise Invalid("unsupported static src")
        self.nodes += 1
        if self.nodes > MAX_NODES or len(self.stack) > MAX_DEPTH:
            raise Invalid("HTML node/depth budget exceeded")
        node = Node(tag, values)
        self.stack[-1].contents.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        if tag not in VOID:
            raise Invalid("unsupported nonvoid self-closing element")
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if len(self.stack) == 1 or self.stack[-1].tag != tag:
            raise Invalid("unmatched closing element")
        self.stack.pop()

    def handle_data(self, data):
        if len(self.stack) == 1 and data.strip():
            raise Invalid("unexpected top-level text")
        self.stack[-1].contents.append(data)

    def unsupported(self, *args):
        raise Invalid("unsupported markup declaration or comment")

    handle_comment = handle_decl = unknown_decl = handle_pi = unsupported


def matches(node, selector):
    tag, separator, identifier = selector.partition("#")
    return node.tag == tag and (not separator or node.attrs.get("id") == identifier)


def evaluate(fragment, case):
    fixture_key("html", case)
    operation, selector, *rest = case["check"].split(":")
    selected = [node for node in fragment.root.descendants() if matches(node, selector)]
    if operation == "count":
        return str(len(selected))
    if len(selected) != 1:
        raise Invalid("nonunique or missing selector")
    node = selected[0]
    if operation == "text":
        return node.text().strip()
    if operation == "attr":
        if rest[0] not in node.attrs:
            raise Invalid("missing attribute")
        return node.attrs[rest[0]]
    children = node.children() if operation == "child" else node.descendants()
    return str(sum(matches(child, rest[0]) for child in children))


def verify(candidates, canonical, snapshot):
    actual = validate(candidates, canonical)
    if actual != snapshot:
        raise Invalid("candidate corpus differs from recorded structural snapshot")
    rows, digest = read_jsonl(Path(candidates) / "html.jsonl")
    record = snapshot["files"]["html.jsonl"]
    if digest != record["sha256"]:
        raise Invalid("HTML references changed after structural validation")
    failures = []
    checked = 0
    for row in rows:
        fragment = Fragment(row["reference"])
        for case in row["cases"]:
            checked += 1
            try:
                observed = evaluate(fragment, case)
                if observed != case["expected"]:
                    failures.append({"case_id": row["case_id"], "check": case["check"], "reason": "value_mismatch"})
            except Invalid as exc:
                failures.append({"case_id": row["case_id"], "check": case["check"], "reason": str(exc)})
    if len(rows) != record["rows"] or checked != record["fixtures"]:
        raise Invalid("HTML reference counts mismatch")
    return {"classification": "STATIC_CANDIDATE_REFERENCES_ONLY_NOT_RELEASE_EVIDENCE",
            "html_sha256": digest, "groups": len(rows), "checks": checked,
            "passed_checks": checked - len(failures), "failures": failures}


def main():
    try:
        snapshot = json.loads((ROOT / "reports/eval/functional-v2-structure.json").read_text(encoding="utf-8"))
        result = verify(ROOT / "eval/functional-v2/candidates", ROOT / "data/coding/scenarios.jsonl", snapshot)
    except (Invalid, OSError, ValueError, UnicodeError, RecursionError) as exc:
        print(f"HTML reference verification failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, indent=2))
    return bool(result["failures"])


if __name__ == "__main__":
    raise SystemExit(main())
