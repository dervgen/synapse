#!/usr/bin/env python3
"""Validate and optionally fetch declared research assets for avatar-stage.

Enforces R-GOV-04 license tier isolation:
  - `permissive` assets (CC0 / CC-BY / MIT / Apache-2.0) may be fetched by default.
  - `research-nc` assets require explicit `--allow-nc` opt-in and MUST reside only
    under the gitignored `assets/research/` directory.
  - `--verify` ensures `.gitignore` excludes `assets/research/`, zero files under
    `assets/research/` are tracked in Git, and all declared SHA-256 values are valid.
  - `--check-dist` fails closed if any `research-nc` artifact leaks into build
    output directories (`dist/`, `dist-web/`, `out/`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

_SYNAPSE_PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"
if _SYNAPSE_PYTHON_DIR.is_dir() and str(_SYNAPSE_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_SYNAPSE_PYTHON_DIR))

from synapse.bridge.http_security import read_bounded_response, safe_urlopen  # noqa: E402

GIT_REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = REPO_ROOT / "assets" / "manifests" / "research_assets.manifest.json"
RESEARCH_DIR = REPO_ROOT / "assets" / "research"
DEFAULT_DIST_DIRS = ("dist", "dist-web", "out")
VALID_TIERS = frozenset({"permissive", "research-nc"})
VALID_FETCH_MODES = frozenset({"http", "manual", "gdrive"})
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_FIELDS = (
    "id",
    "category",
    "title",
    "license",
    "license_tier",
    "fetch_mode",
    "source_url",
    "target_relpath",
)

logger = logging.getLogger("research_assets")


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load and parse the research asset manifest JSON."""
    raw = manifest_path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict) or not isinstance(data.get("assets"), list):
        raise TypeError(f"Invalid manifest structure in {manifest_path}")
    return data


def _resolve_target(relpath: str, research_dir: Path = RESEARCH_DIR) -> Path:
    candidate = (research_dir / relpath).resolve()
    research_root = research_dir.resolve()
    if candidate != research_root and research_root not in candidate.parents:
        raise ValueError(f"target_relpath escapes assets/research/: {relpath!r}")
    return candidate


def _sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_git_isolation(repo_root: Path = GIT_REPO_ROOT) -> list[str]:
    """Ensure zero files under assets/research/ are tracked in Git (R-GOV-04)."""
    if not (repo_root / ".git").exists():
        return [
            f"Missing .git metadata at {repo_root}; cannot verify research asset Git isolation."
        ]
    try:
        proc = subprocess.run(  # noqa: S603
            [
                "git",
                "-C",
                str(repo_root),
                "ls-files",
                "--",
                "tools/avatar_assets/assets/research",
                "assets/research",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return [f"Failed to execute git ls-files for isolation check: {exc}"]
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        return [f"git ls-files failed (rc={proc.returncode}): {err}"]
    tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if tracked:
        return [
            f"Git tracks forbidden research asset path(s) under assets/research/: {', '.join(tracked)}"
        ]
    return []


def check_dist_isolation(
    manifest_path: Path,
    repo_root: Path = REPO_ROOT,
    dist_dirs: tuple[str, ...] = DEFAULT_DIST_DIRS,
) -> list[str]:
    """Fail-closed check ensuring no research-nc artifacts leaked into dist outputs (NEG-164-02)."""
    errors: list[str] = []
    try:
        data = load_manifest(manifest_path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return [f"Failed to read manifest for dist scan: {exc}"]

    nc_markers: list[tuple[str, str]] = []
    for entry in data["assets"]:
        if isinstance(entry, dict) and entry.get("license_tier") == "research-nc":
            rel = str(entry.get("target_relpath", "")).strip().strip("/")
            if rel:
                nc_markers.append((str(entry.get("id", rel)), rel))

    for rel_dist in dist_dirs:
        dist_path = repo_root / rel_dist
        if not dist_path.exists():
            continue
        for candidate in dist_path.rglob("*"):
            if not candidate.is_file():
                continue
            rel_posix = candidate.relative_to(dist_path).as_posix()
            if "assets/research/" in rel_posix or rel_posix.startswith("research/"):
                errors.append(
                    f"Build output {rel_dist}/{rel_posix} contains forbidden research asset directory"
                )
                continue
            for asset_id, marker in nc_markers:
                leaf = Path(marker).name
                if marker in rel_posix or (
                    leaf
                    and (
                        rel_posix == leaf
                        or f"/{leaf}/" in f"/{rel_posix}/"
                        or rel_posix.endswith(f"/{leaf}")
                    )
                ):
                    errors.append(
                        f"Build output {rel_dist}/{rel_posix} matches Research-NC asset {asset_id!r} ({marker})"
                    )
                    break
    return errors


def verify_manifest(
    manifest_path: Path,
    repo_root: Path = REPO_ROOT,
    research_dir: Path | None = None,
) -> list[str]:
    """Return a list of validation errors; empty list means compliant."""
    resolved_research_dir = research_dir or (repo_root / "assets" / "research")
    errors: list[str] = []
    try:
        data = load_manifest(manifest_path)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        return [f"Failed to read manifest: {exc}"]

    gitignore_path = repo_root / ".gitignore"
    if not gitignore_path.is_file():
        errors.append("Missing .gitignore at repository root")
    else:
        gi_text = gitignore_path.read_text(encoding="utf-8")
        if "assets/research/" not in gi_text:
            errors.append(
                ".gitignore must exclude 'assets/research/' to isolate Research-NC assets"
            )

    errors.extend(check_git_isolation(GIT_REPO_ROOT if repo_root == REPO_ROOT else repo_root))

    seen_ids: set[str] = set()
    for idx, entry in enumerate(data["assets"]):
        if not isinstance(entry, dict):
            errors.append(f"assets[{idx}] must be a JSON object")
            continue
        for field in REQUIRED_FIELDS:
            val = entry.get(field)
            if not isinstance(val, str) or not val.strip():
                errors.append(f"assets[{idx}] missing non-empty required field {field!r}")
        asset_id = str(entry.get("id", f"index-{idx}"))
        if asset_id in seen_ids:
            errors.append(f"Duplicate asset id: {asset_id!r}")
        seen_ids.add(asset_id)

        tier = entry.get("license_tier")
        if tier not in VALID_TIERS:
            errors.append(
                f"{asset_id}: invalid license_tier {tier!r}; expected {sorted(VALID_TIERS)}"
            )

        mode = entry.get("fetch_mode")
        if mode not in VALID_FETCH_MODES:
            errors.append(
                f"{asset_id}: invalid fetch_mode {mode!r}; expected {sorted(VALID_FETCH_MODES)}"
            )

        gdrive_rel = entry.get("gdrive_relpath")
        if mode == "gdrive" and (not isinstance(gdrive_rel, str) or not gdrive_rel.strip()):
            errors.append(f"{asset_id}: fetch_mode='gdrive' requires non-empty gdrive_relpath")
        elif gdrive_rel is not None:
            if not isinstance(gdrive_rel, str) or not gdrive_rel.strip():
                errors.append(
                    f"{asset_id}: gdrive_relpath must be a non-empty string when provided"
                )
            elif Path(gdrive_rel).is_absolute() or ".." in Path(gdrive_rel).parts:
                errors.append(
                    f"{asset_id}: gdrive_relpath must be a safe relative path: {gdrive_rel!r}"
                )

        relpath = str(entry.get("target_relpath", ""))
        try:
            resolved = _resolve_target(relpath, resolved_research_dir)
        except ValueError as exc:
            errors.append(f"{asset_id}: {exc}")
            continue

        expected_sha = str(entry.get("sha256", "")).strip().lower()
        if expected_sha and not SHA256_RE.match(expected_sha):
            errors.append(
                f"{asset_id}: invalid sha256 format {expected_sha!r}; expected 64 hex chars"
            )
        elif resolved.is_file() and expected_sha:
            actual_sha = _sha256_file(resolved)
            if actual_sha != expected_sha:
                errors.append(
                    f"{asset_id}: SHA-256 mismatch for {resolved} "
                    f"(expected {expected_sha}, got {actual_sha})"
                )

    return errors


def list_assets(manifest_path: Path, research_dir: Path = RESEARCH_DIR) -> int:
    """Print declared assets and local download status."""
    data = load_manifest(manifest_path)
    for entry in data["assets"]:
        asset_id = entry["id"]
        tier = entry["license_tier"]
        mode = entry["fetch_mode"]
        relpath = entry["target_relpath"]
        target = _resolve_target(relpath, research_dir)
        present = "present" if target.exists() else "missing"
        print(f"[{tier:11s}] [{mode:6s}] [{present:7s}] {asset_id} -> assets/research/{relpath}")
    return 0


def fetch_assets(
    manifest_path: Path,
    tier_filter: str,
    allow_nc: bool,
    repo_root: Path = REPO_ROOT,
    research_dir: Path | None = None,
) -> int:
    """Download HTTP-fetchable assets into gitignored assets/research/."""
    resolved_research_dir = research_dir or (repo_root / "assets" / "research")
    errors = verify_manifest(manifest_path, repo_root=repo_root, research_dir=resolved_research_dir)
    if errors:
        for err in errors:
            logger.error("Manifest error: %s", err)
        return 1

    data = load_manifest(manifest_path)
    resolved_research_dir.mkdir(parents=True, exist_ok=True)
    failures = 0

    for entry in data["assets"]:
        asset_id = entry["id"]
        tier = entry["license_tier"]
        mode = entry["fetch_mode"]

        if tier_filter != "all" and tier != tier_filter:
            continue
        if tier == "research-nc" and not allow_nc:
            logger.warning("Skipping %s (research-nc requires --allow-nc)", asset_id)
            continue
        if mode != "http":
            logger.info("Manual asset %s: download from %s", asset_id, entry["source_url"])
            continue

        target = _resolve_target(entry["target_relpath"], resolved_research_dir)
        if target.is_file():
            logger.info("Already present: %s (%s)", asset_id, target)
            continue

        target.parent.mkdir(parents=True, exist_ok=True)
        url = entry["source_url"]
        logger.info("Downloading %s from %s", asset_id, url)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "avatar-stage-asset-sync/0.1"})
            with safe_urlopen(req, timeout=30.0, allow_loopback=False) as resp:
                payload = read_bounded_response(resp, max_bytes=512 * 1024 * 1024)
            target.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            expected_sha = str(entry.get("sha256", "")).strip().lower()
            if expected_sha and digest != expected_sha:
                target.unlink(missing_ok=True)
                logger.error(
                    "SHA-256 mismatch on %s: expected %s got %s", asset_id, expected_sha, digest
                )
                failures += 1
                continue
            logger.info("Saved %s (sha256=%s)", target, digest)
        except (OSError, urllib.error.URLError) as exc:
            logger.error("Failed to download %s: %s", asset_id, exc)
            failures += 1

    return 1 if failures else 0


def discover_gdrive_data_root(explicit_root: Path | None = None) -> Path | None:
    """Resolve the mounted DervGen Google Drive `data/` directory (macOS CloudStorage or Colab)."""
    candidates: list[Path] = []
    if explicit_root is not None:
        candidates.append(explicit_root)
    env_root = os.environ.get("DERVGEN_DRIVE_ROOT")
    if env_root:
        base = Path(env_root)
        candidates.extend([base / "data", base])
    candidates.append(Path("/content/drive/MyDrive/dervgen/data"))
    cloud_storage = Path.home() / "Library" / "CloudStorage"
    if cloud_storage.is_dir():
        for mount in sorted(cloud_storage.glob("GoogleDrive-*")):
            candidates.append(mount / "My Drive" / "dervgen" / "data")
            candidates.append(mount / "我的云端硬盘" / "dervgen" / "data")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def sync_gdrive_assets(
    manifest_path: Path,
    tier_filter: str,
    allow_nc: bool,
    gdrive_data_root: Path | None = None,
    repo_root: Path = REPO_ROOT,
    research_dir: Path | None = None,
    asset_ids: set[str] | None = None,
) -> int:
    """Copy or sync declared Google Drive SSOT assets into gitignored assets/research/."""
    resolved_research_dir = research_dir or (repo_root / "assets" / "research")
    errors = verify_manifest(manifest_path, repo_root=repo_root, research_dir=resolved_research_dir)
    if errors:
        for err in errors:
            logger.error("Manifest error: %s", err)
        return 1

    drive_root = discover_gdrive_data_root(gdrive_data_root)
    if drive_root is None:
        logger.error(
            "Google Drive data root not found. Pass --gdrive-root or set DERVGEN_DRIVE_ROOT."
        )
        return 1

    data = load_manifest(manifest_path)
    resolved_research_dir.mkdir(parents=True, exist_ok=True)
    failures = 0

    for entry in data["assets"]:
        asset_id = entry["id"]
        if asset_ids and asset_id not in asset_ids:
            continue
        gdrive_rel = entry.get("gdrive_relpath")
        if not gdrive_rel:
            continue

        tier = entry["license_tier"]
        if tier_filter != "all" and tier != tier_filter:
            continue
        if tier == "research-nc" and not allow_nc:
            logger.warning("Skipping %s (research-nc requires --allow-nc)", asset_id)
            continue

        src = (drive_root / gdrive_rel).resolve()
        if drive_root.resolve() not in src.parents and src != drive_root.resolve():
            logger.error("Blocked path escape in gdrive_relpath for %s: %s", asset_id, gdrive_rel)
            failures += 1
            continue
        if not src.exists():
            logger.warning("Missing in Google Drive (%s): %s", asset_id, src)
            failures += 1
            continue

        target = _resolve_target(entry["target_relpath"], resolved_research_dir)
        if src.is_dir():
            if target.exists() and any(target.iterdir()):
                logger.info("Already synced directory: %s (%s)", asset_id, target)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, target, dirs_exist_ok=True)
            logger.info("Synced directory %s -> %s", src, target)
        elif src.suffix == ".zst" and target.suffix != ".zst":
            logger.info(
                "Archive source present in Google Drive for %s (%s); extract item manually into %s",
                asset_id,
                src,
                target,
            )
        else:
            if target.is_file():
                logger.info("Already synced file: %s (%s)", asset_id, target)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            logger.info("Synced file %s -> %s", src, target)

    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help="Path to research_assets.manifest.json",
    )
    parser.add_argument(
        "--verify", action="store_true", help="Verify manifest schema and isolation rules"
    )
    parser.add_argument(
        "--check-dist",
        action="store_true",
        help="Fail-closed scan of dist/, dist-web/, out/ for leaked Research-NC artifacts",
    )
    parser.add_argument("--list", action="store_true", help="List declared research assets")
    parser.add_argument("--fetch", action="store_true", help="Fetch HTTP-downloadable assets")
    parser.add_argument(
        "--sync-gdrive",
        action="store_true",
        help="Sync assets declaring gdrive_relpath from mounted Google Drive into gitignored assets/research/",
    )
    parser.add_argument(
        "--gdrive-root",
        type=Path,
        default=None,
        help="Optional explicit path to mounted DervGen Google Drive data/ root",
    )
    parser.add_argument(
        "--asset-id",
        action="append",
        default=[],
        help="Optional asset ID filter (repeatable) for --sync-gdrive",
    )
    parser.add_argument(
        "--tier",
        choices=("permissive", "research-nc", "all"),
        default="permissive",
        help="Filter license tier during --fetch (default: permissive)",
    )
    parser.add_argument(
        "--allow-nc",
        action="store_true",
        help="Explicitly allow fetching research-nc assets into local gitignored storage",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not (args.verify or args.check_dist or args.list or args.fetch or args.sync_gdrive):
        args.verify = True

    if args.verify:
        errors = verify_manifest(args.manifest)
        if errors:
            for err in errors:
                logger.error("%s", err)
            return 1
        print(f"OK: research asset manifest verified ({args.manifest})")

    if args.check_dist:
        dist_errors = check_dist_isolation(args.manifest)
        if dist_errors:
            for err in dist_errors:
                logger.error("%s", err)
            return 1
        print("OK: dist outputs clean of Research-NC artifacts")

    if args.list:
        return list_assets(args.manifest)

    if args.sync_gdrive:
        rc = sync_gdrive_assets(
            args.manifest,
            args.tier,
            args.allow_nc,
            gdrive_data_root=args.gdrive_root,
            asset_ids=set(args.asset_id) if args.asset_id else None,
        )
        if rc != 0:
            return rc

    if args.fetch:
        return fetch_assets(args.manifest, args.tier, args.allow_nc)

    return 0


if __name__ == "__main__":
    sys.exit(main())
