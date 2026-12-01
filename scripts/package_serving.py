#!/usr/bin/env python3
"""Build and verify the versioned ``dervgen-serving`` wheel + ``SHA256SUMS``."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SRC_DIR = _REPO_ROOT / "python"
_DEFAULT_OUT_DIR = _REPO_ROOT / "dist" / "serving"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def write_sha256sums(out_dir: Path) -> Path:
    """Write ``SHA256SUMS`` covering all distribution artifacts in *out_dir*."""
    entries: list[str] = []
    for item in sorted(out_dir.iterdir(), key=lambda p: p.name):
        if (
            not item.is_file()
            or item.name == "SHA256SUMS"
            or item.name.startswith("._")
            or item.name == ".DS_Store"
        ):
            continue
        entries.append(f"{_sha256_file(item)}  {item.name}")
    sums_path = out_dir / "SHA256SUMS"
    sums_path.write_text("\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return sums_path


def verify_sha256sums(out_dir: Path) -> list[str]:
    """Verify ``SHA256SUMS`` integrity; return list of errors (empty = OK)."""
    sums_path = out_dir / "SHA256SUMS"
    if not sums_path.is_file():
        return [f"Missing SHA256SUMS in {out_dir}"]
    errors: list[str] = []
    lines = [ln.strip() for ln in sums_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return [f"Empty SHA256SUMS in {out_dir}"]
    for line in lines:
        parts = line.split(None, 1)
        if len(parts) != 2:
            errors.append(f"Malformed SHA256SUMS line: {line!r}")
            continue
        digest, fname = parts[0].lower(), parts[1].strip()
        target = out_dir / fname
        if not target.is_file():
            errors.append(f"Missing referenced artifact: {fname}")
            continue
        actual = _sha256_file(target).lower()
        if actual != digest:
            errors.append(f"SHA256 mismatch for {fname}: expected {digest}, got {actual}")
    return errors


def build_serving_artifacts(
    *,
    src_dir: Path = _DEFAULT_SRC_DIR,
    out_dir: Path = _DEFAULT_OUT_DIR,
    no_isolation: bool = False,
) -> Path:
    """Build wheel + sdist for ``dervgen-serving`` and emit ``SHA256SUMS``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in list(out_dir.iterdir()):
        if old.is_file() and (old.suffix in (".whl", ".gz") or old.name == "SHA256SUMS"):
            old.unlink()
    egg_info = src_dir / "dervgen_serving.egg-info"
    if egg_info.exists():
        shutil.rmtree(egg_info)

    cmd = [sys.executable, "-m", "build", "--wheel", "--sdist", "--outdir", str(out_dir)]
    if no_isolation or os.environ.get("DERVGEN_NO_ISOLATION", "") == "1":
        cmd.insert(3, "--no-isolation")
    cmd.append(str(src_dir))
    subprocess.run(cmd, check=True)
    return write_sha256sums(out_dir)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for building and checking ``dervgen-serving`` artifacts."""
    parser = argparse.ArgumentParser(description="Build dervgen-serving wheel and SHA256SUMS")
    parser.add_argument("--src-dir", type=Path, default=_DEFAULT_SRC_DIR)
    parser.add_argument("--out-dir", type=Path, default=_DEFAULT_OUT_DIR)
    parser.add_argument("--no-isolation", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args(argv)

    if not args.verify_only:
        sums_path = build_serving_artifacts(
            src_dir=args.src_dir,
            out_dir=args.out_dir,
            no_isolation=bool(args.no_isolation),
        )
        print(f"Wrote {sums_path}")
    errors = verify_sha256sums(args.out_dir)
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    print(f"Verified SHA256SUMS in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
