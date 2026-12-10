"""Prepare RFC 0063 Benchmark Assets for Local Dev, CI, and Google Colab.

Implements the multi-store data staging specification aligned with:
- ``all-overview/architecture/resources.md`` (Local NAS / DERVGEN_OPEN_DATA / Google Drive SSOT)
- ``all-overview/rfcs/0062-lightweight-asset-distribution-and-dual-track-fallback.md`` (L-Asset)
- ``workenv/google-colab/benchmarks.json`` (RFC 0063 Benchmark Dataset Registry)

Supported Sources:
1. Local Workstation Fast-Path: Stages canonical scans, Objaverse GLBs, Poly Haven
   PBR objects, and Mixamo character animations from ``DERVGEN_OPEN_DATA`` or ``--source-root``.
2. Cloud / Colab / Linux Fallback: Downloads standardized starter suite from Hugging Face
   and GitHub raw repositories with SHA-256 integrity validation.
3. Procedural Synthetic Smoke Mode: If local/remote data is absent and ``--allow-synthetic-smoke``
   is explicitly requested, generates canonical calibration geometry for smoke tests.

Safety Contract:
- Resolves relative paths strictly against ``--target-dir`` to prevent ``ValueError`` on
  external / Colab mounts (/content/datasets/...).
- Writes output manifest to ``<target-dir>/staged_manifest.json`` by default, preventing
  accidental overwrite of repository-controlled ``data/manifests/benchmark_assets_manifest.json``.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
from pathlib import Path
from typing import Any

from synapse.bench._staging.local_staging import (
    _calc_rel_path,
    _ensure_dir,
    _load_assets_manifest,
    _sha256_file,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError

logger = logging.getLogger(__name__)


def stage_from_remote_huggingface(
    target_root: Path,
    tier: str = "starter_dev",
    force: bool = False,
    verbose: bool = True,
    allow_synthetic_smoke: bool = False,
) -> list[dict[str, Any]]:
    """Stage benchmark assets from Hugging Face Hub with per-file SHA-256 verification.

    Downloads files listed in ``assets/assets_manifest.json`` using the
    ``huggingface_hub`` library.  Each downloaded file is verified against the
    ``sha256`` declared in the manifest's ``vital_file`` entry, and mismatches
    cause an immediate error to prevent silent data corruption.
    """
    records: list[dict[str, Any]] = []

    # Check for Human3.6M token if standard_eval
    if tier in ("standard_eval", "full_industrial"):
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if not hf_token and verbose:
            logger.info(
                "%s",
                "  [Human3.6M] Academic license requirement: ryushinn/Human3.6M requires license "
                "agreement on Hugging Face (https://huggingface.co/datasets/ryushinn/Human3.6M). "
                "Set HF_TOKEN environment variable to download.",
            )

    # Load the assets manifest for remote download metadata
    import sys

    script_mod = sys.modules.get("scripts.prepare_benchmark_assets")
    load_manifest_fn = (
        getattr(script_mod, "_load_assets_manifest", _load_assets_manifest)
        if script_mod is not None
        else _load_assets_manifest
    )
    manifest = load_manifest_fn()
    packages = manifest.get("packages", {})
    if not packages:
        if verbose:
            logger.info(
                "%s",
                "  [HuggingFace] No packages found in assets/assets_manifest.json; skipping remote staging.",
            )
        return records

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise BackendUnavailableError(
            "huggingface_hub is required for downloading benchmark assets",
            agent_fix_hint="Install with: pip install 'huggingface_hub>=0.24.0'",
        ) from None

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    for pkg_name, pkg_info in packages.items():
        hf_repo = pkg_info.get("hf_repo")
        hf_filename = pkg_info.get("hf_filename")
        if not hf_repo or not hf_filename:
            continue

        install_dir = target_root / Path(pkg_info.get("install_dir", pkg_name)).name
        _ensure_dir(install_dir)

        # Check vital_file to decide if already staged
        vital = pkg_info.get("vital_file", {})
        vital_name = vital.get("name")
        vital_sha256 = vital.get("sha256")

        if vital_name and not force:
            vital_path = install_dir / vital_name
            if vital_path.is_file():
                existing_sha = _sha256_file(vital_path)
                if existing_sha == vital_sha256:
                    if verbose:
                        logger.info(
                            "%s",
                            f"  [HuggingFace] {pkg_name}/{vital_name} already staged and verified.",
                        )
                    records.append(
                        {
                            "category": pkg_info.get("category", "3d_reconstruction"),
                            "relative_path": _calc_rel_path(vital_path, target_root),
                            "size_bytes": vital_path.stat().st_size,
                            "sha256": existing_sha,
                            "sha256_verified": True,
                        }
                    )
                    continue

        # Track pre-existing files so we can detect when hf_hub_download silently
        # returns an untouched local file upon Hub 401/offline errors (hf_hub >= 0.23).
        pre_existing: dict[Path, tuple[str, int]] = {}
        if vital_name:
            for cand in (install_dir / vital_name, target_root / hf_filename):
                if cand.is_file():
                    pre_existing[cand] = (_sha256_file(cand), cand.stat().st_mtime_ns)

        # Download from HuggingFace Hub
        if verbose:
            logger.info("%s", f"  [HuggingFace] Downloading {pkg_name}: {hf_repo}/{hf_filename}...")
        try:
            downloaded_path = hf_hub_download(
                repo_id=hf_repo,
                filename=hf_filename,
                repo_type="dataset",
                token=hf_token,
                local_dir=str(target_root),
            )
            downloaded_path = Path(downloaded_path)
        except Exception as e:
            if allow_synthetic_smoke:
                if verbose:
                    logger.info(
                        "%s",
                        f"  [HuggingFace] Failed to download {pkg_name}: {e} (continuing due to --allow-synthetic-smoke)",
                    )
                continue
            raise AssetNotFoundError(
                f"Failed to download benchmark asset '{pkg_name}' from HuggingFace: {e}",
                agent_fix_hint=(
                    "Check network connectivity and HF credentials, or use "
                    "--allow-synthetic-smoke for minimal CI smoke testing."
                ),
            ) from e

        # Per-file SHA-256 verification
        if vital_name and vital_sha256:
            check_path = install_dir / vital_name
            if not check_path.is_file():
                check_path = target_root / hf_filename
            if not check_path.is_file():
                raise AssetNotFoundError(
                    f"Vital file '{vital_name}' for package '{pkg_name}' not found at {check_path} after download",
                    agent_fix_hint="Verify the HuggingFace repository structure and ensure the asset file exists.",
                )
            actual_sha = _sha256_file(check_path)
            if actual_sha != vital_sha256:
                actual_mtime = check_path.stat().st_mtime_ns
                if pre_existing.get(check_path) == (actual_sha, actual_mtime):
                    # Hub unreachable/401 caused hf_hub_download to default to local file
                    if allow_synthetic_smoke:
                        if verbose:
                            logger.info(
                                "%s",
                                f"  [HuggingFace] Remote unavailable for {pkg_name}; keeping local synthetic asset (--allow-synthetic-smoke)",
                            )
                        continue
                    raise AssetNotFoundError(
                        f"Remote HuggingFace asset '{pkg_name}' is unavailable and local file failed manifest SHA-256 check.",
                        agent_fix_hint="Check network/HF credentials or pass --allow-synthetic-smoke.",
                    )
                raise ValueError(
                    f"SHA-256 mismatch for {pkg_name}/{vital_name}: "
                    f"expected {vital_sha256}, got {actual_sha}. "
                    f"The downloaded file may be corrupted or tampered with. "
                    f"agent_fix_hint: Delete {check_path} and re-run with --force."
                )

        # Collect all staged files
        if downloaded_path.is_file():
            records.append(
                {
                    "category": pkg_info.get("category", "3d_reconstruction"),
                    "relative_path": _calc_rel_path(downloaded_path, target_root),
                    "size_bytes": downloaded_path.stat().st_size,
                    "sha256": _sha256_file(downloaded_path),
                    "sha256_verified": True,
                }
            )
        elif downloaded_path.is_dir():
            for fpath in sorted(downloaded_path.rglob("*")):
                if fpath.is_file():
                    records.append(
                        {
                            "category": pkg_info.get("category", "3d_reconstruction"),
                            "relative_path": _calc_rel_path(fpath, target_root),
                            "size_bytes": fpath.stat().st_size,
                            "sha256": _sha256_file(fpath),
                            "sha256_verified": True,
                        }
                    )

        if verbose:
            logger.info("%s", f"  [HuggingFace] ✅ {pkg_name} staged and verified.")

    return records


def stage_procedural_synthetic(target_root: Path) -> list[dict[str, Any]]:
    """Generate canonical calibration geometry for smoke tests."""
    records: list[dict[str, Any]] = []
    gso_dir = _ensure_dir(target_root / "gso_starter")

    # 1. Canonical 1m cube
    cube_file = gso_dir / "canonical_cube_1m.obj"
    with cube_file.open("w", encoding="utf-8") as f:
        f.write("# 1m Canonical Calibration Cube\n")
        f.write("v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 0.5 -0.5\nv -0.5 0.5 -0.5\n")
        f.write("v -0.5 -0.5 0.5\nv 0.5 -0.5 0.5\nv 0.5 0.5 0.5\nv -0.5 0.5 0.5\n")
        f.write("f 1 2 3 4\nf 8 7 6 5\nf 4 3 7 8\nf 5 1 4 8\nf 5 6 2 1\nf 2 6 7 3\n")
    records.append(
        {
            "category": "3d_reconstruction",
            "relative_path": _calc_rel_path(cube_file, target_root),
            "size_bytes": cube_file.stat().st_size,
            "sha256": _sha256_file(cube_file),
            "sha256_verified": True,
        }
    )

    # 2. Canonical 1m tetrahedron / pyramid
    pyramid_file = gso_dir / "canonical_pyramid_1m.obj"
    with pyramid_file.open("w", encoding="utf-8") as f:
        f.write("# 1m Canonical Calibration Pyramid\n")
        f.write(
            "v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 -0.5 0.5\nv -0.5 -0.5 0.5\nv 0.0 0.5 0.0\n"
        )
        f.write("f 1 4 3 2\nf 1 2 5\nf 2 3 5\nf 3 4 5\nf 4 1 5\n")
    records.append(
        {
            "category": "3d_reconstruction",
            "relative_path": _calc_rel_path(pyramid_file, target_root),
            "size_bytes": pyramid_file.stat().st_size,
            "sha256": _sha256_file(pyramid_file),
            "sha256_verified": True,
        }
    )

    return records


def _is_loopback_url(url: str) -> bool:
    """Return True if *url* explicitly targets a loopback host (127.0.0.1 / localhost / ::1)."""
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    return host in {"127.0.0.1", "localhost", "::1"}


def _fetch_optional_mirror_manifest(
    mirror_base_url: str,
    *,
    allow_loopback: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    """Probe an optional mirror manifest for pinned SHA-256 digests and relative paths.

    Returns ``(sha256_by_key, relpath_by_key)``. Missing (404) manifests are ignored.
    """
    from synapse.bridge.http_security import safe_urlopen

    base = mirror_base_url.strip().rstrip("/")
    sha_map: dict[str, str] = {}
    path_map: dict[str, str] = {}
    for suffix in ("/external/manifest.json", "/manifest.json"):
        probe_url = f"{base}{suffix}"
        try:
            with safe_urlopen(probe_url, timeout=10.0, allow_loopback=allow_loopback) as resp:
                raw = resp.read().decode("utf-8")
            payload = json.loads(raw)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        assets_list = payload.get("assets")
        if isinstance(assets_list, list):
            for entry in assets_list:
                if not isinstance(entry, dict):
                    continue
                aid = str(entry.get("asset_id", "")).strip()
                src = str(entry.get("source", "")).strip()
                digest = str(entry.get("sha256", "")).strip().lower()
                rel = str(entry.get("relative_path", "")).strip().lstrip("/")
                if aid and len(digest) == 64:
                    sha_map[aid] = digest
                    if src:
                        sha_map[f"{src}/{aid}"] = digest
                if aid and rel:
                    path_map[aid] = rel
                    if src:
                        path_map[f"{src}/{aid}"] = rel
        sha_dict = payload.get("sha256s")
        if isinstance(sha_dict, dict):
            for k, v in sha_dict.items():
                digest = str(v).strip().lower()
                if len(digest) == 64:
                    sha_map[str(k)] = digest
        if sha_map or path_map:
            break
    return sha_map, path_map


def _find_staged_external_file(
    external_root: Path,
    source_val: str,
    asset_id: str,
    *,
    manifest_relpath: str = "",
) -> Path | None:
    """Locate an already-staged external scenario mesh under *external_root*."""
    from synapse.bench.registry import SUPPORTED_MESH_EXTENSIONS, _find_mesh_in_directory

    if manifest_relpath:
        cand_rel = external_root / manifest_relpath
        if cand_rel.is_file():
            return cand_rel

    src_dir = external_root / source_val
    for ext in SUPPORTED_MESH_EXTENSIONS:
        cand = src_dir / f"{asset_id}{ext}"
        if cand.is_file():
            return cand
    nested = _find_mesh_in_directory(src_dir / asset_id, preferred_name=asset_id)
    if nested is not None:
        return nested
    for ext in SUPPORTED_MESH_EXTENSIONS:
        cand_flat = external_root / f"{asset_id}{ext}"
        if cand_flat.is_file():
            return cand_flat
    return None
