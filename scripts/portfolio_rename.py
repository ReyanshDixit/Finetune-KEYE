from __future__ import annotations

import argparse
import difflib
import json
import os
import subprocess
import tempfile
from pathlib import Path

OWNER = "ReyanshDixit"
OLD_SLUG = "assistant-finetune"
NEW_SLUG = "finetune-keye"
OLD_URL = f"https://github.com/{OWNER}/{OLD_SLUG}"
NEW_URL = f"https://github.com/{OWNER}/Finetune-KEYE"
TEXT_SUFFIXES = {".ts", ".tsx", ".js", ".jsx", ".mjs", ".json", ".html", ".md", ".css", ".svg", ".xml", ".csv", ".txt"}
ROOTS = ("src/", "public/", "scripts/", "README.md")


def command(*args: str, cwd: Path | None = None) -> str:
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)
    if result.returncode:
        raise ValueError(f"{args[0]} {args[1]} exited {result.returncode}: {result.stderr.strip()}")
    return result.stdout


def discover() -> str:
    explicit = os.environ.get("PORTFOLIO_REPO")
    if explicit:
        if not explicit.startswith(OWNER + "/") or len(explicit.split("/")) != 2:
            raise ValueError("PORTFOLIO_REPO must identify one ReyanshDixit repository")
        return explicit
    candidates = json.loads(command("gh", "repo", "list", OWNER, "--limit", "100", "--json", "nameWithOwner,description"))
    matches = [row["nameWithOwner"] for row in candidates
               if "portfolio" in (row["nameWithOwner"] + " " + (row.get("description") or "")).lower()]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one portfolio repository; found {matches}. Set PORTFOLIO_REPO.")
    return matches[0]


def replace_text(text: str) -> str:
    return (text.replace(OLD_URL, NEW_URL)
            .replace(f"{OWNER}%2F{OLD_SLUG}", f"{OWNER}%2FFinetune-KEYE")
            .replace(f"{OWNER}/{OLD_SLUG}", f"{OWNER}/Finetune-KEYE")
            .replace("Assistant Fine-Tune", "Finetune-KEYE")
            .replace(OLD_SLUG, NEW_SLUG))


def plan(root: Path, tracked: list[str]) -> tuple[list[tuple[Path, str]], list[tuple[Path, Path]], list[str]]:
    edits, moves, external = [], [], []
    for name in tracked:
        path = root / name
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()) or not any(name.startswith(prefix) for prefix in ROOTS):
            continue
        if path.suffix in TEXT_SUFFIXES:
            try:
                text = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            updated = replace_text(text)
            if updated != text:
                edits.append((path, updated))
        if name.startswith("public/media/case-studies/") and OLD_SLUG in path.name:
            target = path.with_name(path.name.replace(OLD_SLUG, NEW_SLUG))
            if target.exists():
                raise ValueError(f"Rename collision: {target}")
            moves.append((path, target))
    external.extend([OLD_URL, f"/case-studies/{OLD_SLUG}", f"/media/case-studies/{OLD_SLUG}-architecture.svg",
                     f"/media/case-studies/{OLD_SLUG}-results.svg"])
    return edits, moves, external


def inspect(root: Path, apply: bool) -> dict:
    git = (root / ".git").exists()
    if apply and not git:
        raise ValueError("Apply requires a clean, full Git checkout, not a partial snapshot")
    if git:
        tracked = command("git", "ls-files", cwd=root).splitlines()
        if apply and command("git", "status", "--porcelain", cwd=root).strip():
            raise ValueError("Apply requires a clean checkout")
    else:
        tracked = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
    edits, moves, external = plan(root, tracked)
    result = {
        "mode": "apply" if apply else "dry-run",
        "full_git_checkout": git,
        "edits": [str(path.relative_to(root)) for path, _ in edits],
        "patches": {str(path.relative_to(root)): "".join(difflib.unified_diff(
            path.read_text(encoding="utf-8").splitlines(keepends=True), updated.splitlines(keepends=True),
            fromfile=str(path.relative_to(root)), tofile=str(path.relative_to(root)))) for path, updated in edits},
        "moves": [[str(a.relative_to(root)), str(b.relative_to(root))] for a, b in moves],
        "redirect_plan": [
            {"from": f"/case-studies/{OLD_SLUG}", "to": f"/case-studies/{NEW_SLUG}", "status": 301},
            *[{"from": f"/media/case-studies/{OLD_SLUG}-{kind}.svg",
               "to": f"/media/case-studies/{NEW_SLUG}-{kind}.svg", "status": 301} for kind in ("architecture", "results")],
        ],
        "external_links_to_review": external,
        "requires_review": ["Verify router, generated canonical/sitemap, locale routes and host redirects before PR.",
                            "Review inbound links, cached image URLs and badges; do not rewrite historical evidence.",
                            "No repository rename or remote push is performed."],
    }
    if apply:
        for path, updated in edits:
            path.write_text(updated, encoding="utf-8")
        for old, new in moves:
            old.rename(new)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--checkout", type=Path)
    args = parser.parse_args()
    if args.dry_run and args.apply:
        parser.error("choose dry-run or apply")
    if args.checkout is None and not args.apply and os.environ.get("PORTFOLIO_CHECKOUT"):
        args.checkout = Path(os.environ["PORTFOLIO_CHECKOUT"])
    try:
        if args.checkout is not None:
            result = inspect(args.checkout.resolve(), args.apply)
        else:
            if args.apply:
                raise ValueError("Apply requires explicit --checkout")
            repo = discover()
            with tempfile.TemporaryDirectory(prefix="keye-portfolio-") as folder:
                command("gh", "repo", "clone", repo, folder, "--", "--depth", "1")
                result = inspect(Path(folder), False)
                result["repository"] = repo
        print(json.dumps(result, indent=2))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"Portfolio rename blocked: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
