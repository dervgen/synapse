# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical SHA-256 streaming file & buffer hashing helpers (Tier-1 SSOT)."""

from __future__ import annotations

import hashlib
from pathlib import Path

__all__ = ["sha256_bytes", "sha256_file"]


def sha256_bytes(data: bytes) -> str:
    """Return lowercase hexadecimal SHA-256 digest for in-memory *data*."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, *, chunk_size: int = 65536) -> str:
    """Stream-compute lowercase hexadecimal SHA-256 digest of *path*."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
