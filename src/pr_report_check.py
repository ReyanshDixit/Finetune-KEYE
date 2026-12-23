"""Reject PRs missing explicit verification, uncertainty, and rollback sections."""
import re
import sys

REQUIRED = (
    "Change and motivation",
    "Metrics and verification",
    "Residual risk and uncertainty",
    "Rollback path",
    "Decision and acceptance criteria",
)

def missing_sections(body):
    headings = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", body))
    sections = {}
    for index, heading in enumerate(headings):
        end = headings[index+1].start() if index+1 < len(headings) else len(body)
        text = re.sub(r"<!--.*?-->", "", body[heading.end():end], flags=re.S).strip()
        sections.setdefault(heading.group(1), []).append(text)
    return [name for name in REQUIRED if len(sections.get(name,[]))!=1 or
            not sections[name][0] or len(sections[name][0].split())<3]

if __name__ == "__main__":
    import os
    missing = missing_sections(os.environ.get("PR_REPORT_BODY",""))
    if missing:
        print("Missing or incomplete PR sections:", ", ".join(missing))
        sys.exit(1)
    print("Required PR report sections present; content still requires review.")
