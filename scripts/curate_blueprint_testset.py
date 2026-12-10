#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Thin standalone CLI wrapper for BlueprintBench-v1 testset curation (SYN-RFC-0077 PR-BP13A).

Delegates directly to ``synapse.cli.main_synapse(["recon", "blueprint", "curate", ...])`` so
every exit code (0/10/20) and ``--json`` contract remains 100% identical to the main CLI.
"""

from __future__ import annotations

import sys

from synapse.cli import main_synapse


def main(argv: list[str] | None = None) -> int:
    raw = sys.argv[1:] if argv is None else list(argv)
    return int(main_synapse(["recon", "blueprint", "curate", *raw]))


if __name__ == "__main__":
    raise SystemExit(main())
