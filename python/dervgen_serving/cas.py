"""Read-only Foundry CAS and wheelhouse resolution utilities.

Designed for deployment on unmodified official NVIDIA PyTorch base images
with ``/var/lib/foundry/cas`` mounted read-only (zero custom ``Dockerfile``).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

DEFAULT_CAS_DIR = "/var/lib/foundry/cas"
_CHUNK_BYTES = 1024 * 1024


def resolve_cas_dir(explicit: str | Path | None = None) -> Path:
    """Resolve the active CAS directory from explicit path or env vars."""
    if explicit is not None and str(explicit).strip():
        return Path(explicit)
    for env_key in ("FOUNDRY_CAS_DIR", "DERVGEN_CAS_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw)
    return Path(DEFAULT_CAS_DIR)


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of *path* in bounded chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(_CHUNK_BYTES)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_blob_sha256(path: Path, expected_sha256: str) -> bool:
    """Return ``True`` when *path* exists and matches *expected_sha256*."""
    cleaned = expected_sha256.removeprefix("sha256:").strip().lower()
    if len(cleaned) != 64 or not path.is_file():
        return False
    return compute_sha256(path).lower() == cleaned


def resolve_cas_blob(
    cas_dir: Path,
    ref_or_digest: str,
    *,
    verify_digest: bool = False,
) -> Path | None:
    """Locate a CAS blob under *cas_dir* without traversing outside it."""
    token = ref_or_digest.removeprefix("sha256:").strip()
    if not token or "/" in token or "\\" in token or ".." in token:
        return None
    root = cas_dir.resolve()
    candidates = [
        root / token,
        root / "blobs" / token,
        root / "models" / token,
    ]
    for cand in candidates:
        resolved = cand.resolve()
        try:
            resolved.relative_to(root)
        except ValueError:
            continue
        if resolved.is_file():
            if verify_digest and len(token) == 64:
                return resolved if verify_blob_sha256(resolved, token) else None
            return resolved
    return None
