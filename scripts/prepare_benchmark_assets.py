#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Thin CLI wrapper for ``synapse.bench.dataset_staging`` (sunk from ``scripts/`` in PR-M95-05)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "python"))

import synapse.bench.dataset_staging as _impl
from synapse.bench.dataset_staging import _load_assets_manifest, main

__all__ = ["_load_assets_manifest", "main"]


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(dir(_impl)))


if __name__ == "__main__":
    sys.exit(main())
