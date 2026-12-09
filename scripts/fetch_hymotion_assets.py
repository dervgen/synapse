#!/usr/bin/env python3
"""Read-only CAS verifier & asset staging helper for HY-Motion 1.0 (SYN-RFC-0075 / PR-HM04).

Verifies the three-artifact offline CAS layout required by ``USE_HF_MODELS=0``:
- ``$DERVGEN_CAS_DIR/hy_motion_1_0/stats/{Mean.npy, Std.npy}``
- ``$DERVGEN_CAS_DIR/hy_motion_1_0/HY-Motion-1.0[-Lite]/``
- ``$DERVGEN_CAS_DIR/qwen3_8b/``
- ``$DERVGEN_CAS_DIR/clip_vit_large_patch14/``

In ``--verify`` mode, performs ZERO network requests and exits ``20`` if any required
directory, file, or SHA-256 entry is missing or mismatched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

EXIT_OK = 0
EXIT_ASSET_MISSING = 20


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1 << 16)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_hymotion_cas(cas_dir: Path, *, variant: str = "lite") -> dict[str, Any]:
    """Verify HY-Motion 1.0 CAS assets offline without any network I/O."""
    sub = "HY-Motion-1.0-Lite" if variant == "lite" else "HY-Motion-1.0"
    required_dirs = {
        "stats_dir": cas_dir / "hy_motion_1_0" / "stats",
        "dit_dir": cas_dir / "hy_motion_1_0" / sub,
        "qwen3_dir": cas_dir / "qwen3_8b",
        "clip_dir": cas_dir / "clip_vit_large_patch14",
    }
    required_files = {
        "mean_npy": required_dirs["stats_dir"] / "Mean.npy",
        "std_npy": required_dirs["stats_dir"] / "Std.npy",
    }

    missing: list[str] = []
    sha_mismatches: list[str] = []

    for label, dpath in required_dirs.items():
        if not dpath.is_dir() or not any(dpath.iterdir()):
            missing.append(f"{label}:{dpath}")

    for label, fpath in required_files.items():
        if not fpath.is_file() or fpath.stat().st_size == 0:
            missing.append(f"{label}:{fpath}")

    sha_manifest = required_dirs["stats_dir"] / "sha256.json"
    verified_hashes: dict[str, str] = {}
    if sha_manifest.is_file():
        expected_map = json.loads(sha_manifest.read_text(encoding="utf-8"))
        if isinstance(expected_map, dict):
            for fname, expected_hex in expected_map.items():
                target = required_dirs["stats_dir"] / str(fname)
                if not target.is_file():
                    missing.append(f"sha_target:{target}")
                    continue
                actual = _sha256_file(target).lower()
                if actual != str(expected_hex).lower():
                    sha_mismatches.append(f"{fname}:expected={expected_hex},actual={actual}")
                else:
                    verified_hashes[str(fname)] = actual

    ok = not missing and not sha_mismatches
    return {
        "ok": ok,
        "variant": variant,
        "cas_dir": str(cas_dir),
        "missing": missing,
        "sha_mismatches": sha_mismatches,
        "verified_hashes": verified_hashes,
        "agent_fix_hint": (
            ""
            if ok
            else (
                "Stage HY-Motion-1.0[-Lite], stats/{Mean,Std}.npy, qwen3_8b, and "
                "clip_vit_large_patch14 under DERVGEN_CAS_DIR via rclone from Drive SSOT."
            )
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify or report staging layout for HY-Motion 1.0 CAS assets"
    )
    parser.add_argument(
        "--cas-dir",
        type=Path,
        default=Path(
            os.environ.get("DERVGEN_CAS_DIR", str(Path.home() / ".cache" / "dervgen" / "cas"))
        ),
    )
    parser.add_argument("--variant", choices=["lite", "full"], default="lite")
    parser.add_argument("--verify", action="store_true", default=True)
    parser.add_argument("--json", dest="json_mode", action="store_true", default=False)
    args = parser.parse_args(argv)

    report = verify_hymotion_cas(args.cas_dir, variant=args.variant)
    if args.json_mode:
        print(json.dumps(report, indent=2))
    elif report["ok"]:
        print(f"OK: HY-Motion ({args.variant}) CAS verified at {args.cas_dir}")
    else:
        print(f"FAIL: missing={report['missing']} sha_mismatches={report['sha_mismatches']}")
    return EXIT_OK if report["ok"] else EXIT_ASSET_MISSING


if __name__ == "__main__":
    raise SystemExit(main())
