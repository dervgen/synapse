#!/usr/bin/env python3
"""Scan all Markdown files for broken relative links."""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

_IGNORED_PARTS = {"bazel-", "node_modules", ".git", "venv", ".pytest_cache"}
_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]+)\)")


def scan_broken_doc_links(root: pathlib.Path) -> tuple[int, list[str]]:
    """Return ``(scanned_file_count, broken_entries)`` for Markdown files under *root*."""
    md_files = [
        f
        for f in sorted(root.rglob("*.md"))
        if not any(any(ign in p for ign in _IGNORED_PARTS) for p in f.parts)
    ]
    broken: list[str] = []

    for md in md_files:
        text = md.read_text(encoding="utf-8", errors="replace")
        for match in _LINK_RE.finditer(text):
            target = match.group(2).strip()
            if target.startswith(("http://", "https://", "#", "mailto:", "javascript:")):
                continue
            target_path = target.split("#")[0]
            if not target_path:
                continue
            resolved = (md.parent / target_path).resolve()
            if not resolved.exists():
                broken.append(f"{md.relative_to(root)}: {target}")

    return len(md_files), broken


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent.parent,
        help="Repository root directory to scan (default: repo root).",
    )
    args = parser.parse_args(argv)
    scanned_count, broken = scan_broken_doc_links(args.root.resolve())

    if broken:
        print(f"Found {len(broken)} broken local link(s):")
        for entry in broken[:30]:
            print(f"  {entry}")
        if len(broken) > 30:
            print(f"  ... and {len(broken) - 30} more")
        return 1

    print(f"Scanned {scanned_count} markdown files, all local links OK (0 broken).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
