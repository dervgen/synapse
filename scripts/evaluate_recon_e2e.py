#!/usr/bin/env python3
"""Standalone runner for PLAN-0141 PR-141-06 E2E-ReconRig-Bench evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.cli._app import main_synapse  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    return int(main_synapse(["recon", "eval-e2e", *raw]))


if __name__ == "__main__":
    raise SystemExit(main())
