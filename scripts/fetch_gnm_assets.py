#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Fetch and SHA-256 verify official Google GNM v3.0 head weights (Apache-2.0, NEG-FT10).

Storage separation policy (R-ENV-03 / NEG-FT10):
- Never store ``gnm_head.npz`` (~53 MB) inside Git.
- Materializes into ``~/.cache/dervgen/cas/face_gnm_fit/gnm_head.npz`` (or ``--dest`` /
  ``$DERVGEN_CAS_ROOT/face_gnm_fit/gnm_head.npz``).
- Supports optional Google Drive mirror via ``rclone`` with automatic fallback to
  official HuggingFace ``google/gnm-v3/resolve/main/v3_0/gnm_head.npz``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from synapse.errors import ExitCode
from synapse.recon.face_tex.gnm_model import (
    GNM_HEAD_DRIVE_RELPATH,
    GNM_HEAD_FILENAME,
    GNM_HEAD_LICENSE,
    GNM_HEAD_SHA256,
    GNM_HEAD_URL,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _default_dest_path() -> Path:
    cas_root = os.environ.get("DERVGEN_CAS_ROOT", "").strip()
    if cas_root:
        return Path(cas_root).expanduser() / "face_gnm_fit" / GNM_HEAD_FILENAME
    return Path.home() / ".cache" / "dervgen" / "cas" / "face_gnm_fit" / GNM_HEAD_FILENAME


def _download_from_drive(drive_uri: str, dest: Path) -> bool:
    if not drive_uri or shutil.which("rclone") is None:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".npz.part")
    proc = subprocess.run(
        ["rclone", "copyto", drive_uri, str(tmp)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 1024:
        tmp.replace(dest)
        return True
    if tmp.exists():
        tmp.unlink()
    return False


def _download_from_url(url: str, dest: Path) -> None:
    if not url.startswith("https://"):
        raise ValueError(f"Only https:// URLs are permitted for GNM downloads, got: {url!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".npz.part")
    try:
        from synapse.bridge.http_security import safe_urlopen

        req = urllib.request.Request(url, headers={"User-Agent": "dervgen-synapse/7.2"})  # noqa: S310
        with safe_urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        status = payload.get("status", "unknown")
        print(f"[fetch_gnm_assets] status={status} path={payload.get('path', '')}")
        if payload.get("error"):
            print(f"  error: {payload['error']}")
        if payload.get("agent_fix_hint"):
            print(f"  hint:  {payload['agent_fix_hint']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and SHA-256 verify official Google GNM v3.0 head weights (Apache-2.0)."
    )
    parser.add_argument("--dest", default="", help="Destination path for gnm_head.npz")
    parser.add_argument(
        "--drive-uri",
        default="",
        help=(
            "Optional rclone Drive mirror URI "
            f"(e.g. gdrive:dervgen/data/models/{GNM_HEAD_DRIVE_RELPATH})"
        ),
    )
    parser.add_argument("--url", default=GNM_HEAD_URL, help="Fallback HTTP URL for gnm_head.npz")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify local file existence and SHA-256 without downloading.",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    parser.add_argument("--json", action="store_true", help="Emit pure JSON output to stdout.")
    args = parser.parse_args(argv)

    dest = Path(args.dest).expanduser() if args.dest else _default_dest_path()

    if args.verify:
        if not dest.is_file():
            _emit(
                {
                    "status": "missing",
                    "path": str(dest),
                    "expected_sha256": GNM_HEAD_SHA256,
                    "license": GNM_HEAD_LICENSE,
                    "error": f"GNM weights not found at '{dest}'.",
                    "agent_fix_hint": (
                        f"Run 'python scripts/fetch_gnm_assets.py --dest {dest}' to download "
                        "official Apache-2.0 google/gnm-v3/v3_0/gnm_head.npz."
                    ),
                },
                args.json,
            )
            return int(ExitCode.RESOURCE_MISSING)
        actual = _sha256_file(dest)
        if actual.lower() != GNM_HEAD_SHA256.lower():
            _emit(
                {
                    "status": "sha256_mismatch",
                    "path": str(dest),
                    "expected_sha256": GNM_HEAD_SHA256,
                    "actual_sha256": actual,
                    "license": GNM_HEAD_LICENSE,
                    "error": f"SHA-256 mismatch for '{dest}' (NEG-FT10).",
                    "agent_fix_hint": (
                        f"Re-download with 'python scripts/fetch_gnm_assets.py --force --dest {dest}'."
                    ),
                },
                args.json,
            )
            return int(ExitCode.RESOURCE_MISSING)
        _emit(
            {
                "status": "verified",
                "path": str(dest.resolve()),
                "sha256": actual,
                "size_bytes": dest.stat().st_size,
                "license": GNM_HEAD_LICENSE,
            },
            args.json,
        )
        return int(ExitCode.OK)

    source_used = "cache"
    if not dest.is_file() or args.force:
        if _download_from_drive(args.drive_uri, dest):
            source_used = "gdrive_rclone"
        else:
            try:
                _download_from_url(args.url, dest)
                source_used = "huggingface"
            except Exception as exc:
                _emit(
                    {
                        "status": "download_failed",
                        "path": str(dest),
                        "error": str(exc),
                        "agent_fix_hint": (
                            "Check network access to HuggingFace or pass --drive-uri for Drive mirror."
                        ),
                    },
                    args.json,
                )
                return int(ExitCode.RESOURCE_MISSING)

    actual = _sha256_file(dest)
    if actual.lower() != GNM_HEAD_SHA256.lower():
        dest.unlink(missing_ok=True)
        _emit(
            {
                "status": "sha256_mismatch",
                "path": str(dest),
                "expected_sha256": GNM_HEAD_SHA256,
                "actual_sha256": actual,
                "error": "Downloaded GNM weights failed SHA-256 verification and were removed.",
                "agent_fix_hint": "Verify network integrity and retry fetch_gnm_assets.py.",
            },
            args.json,
        )
        return int(ExitCode.RESOURCE_MISSING)

    _emit(
        {
            "status": "ok",
            "source": source_used,
            "path": str(dest.resolve()),
            "sha256": actual,
            "size_bytes": dest.stat().st_size,
            "license": GNM_HEAD_LICENSE,
        },
        args.json,
    )
    return int(ExitCode.OK)


if __name__ == "__main__":
    sys.exit(main())
