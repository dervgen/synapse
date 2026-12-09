"""Asset and scenario registries for Synapse-Bench.

Provides :class:`AssetEntry`, :class:`AssetRegistry` for managing
benchmark assets (procedural and external), safe archive extraction,
and :class:`ScenarioRegistry` for scanning and querying the built-in
scenario catalogue.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import stat
import tarfile
import threading
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np

from synapse.bench.scenario import (
    Asset,
    AssetSource,
    Scenario,
    validate_external_license,
)
from synapse.bench.scenario import (
    list_scenarios as _list_scenarios,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.render_core.procedural import (
    generate_procedural_mesh,
)

logger = logging.getLogger(__name__)

# Default cache directory for downloaded assets.
SYNAPSE_ASSET_CACHE: Path = Path(
    os.environ.get(
        "SYNAPSE_ASSET_CACHE",
        str(Path.home() / ".cache" / "synapse" / "assets"),
    )
)

# Canonical DervGen HuggingFace mirror base URLs for permissive external assets.
DEFAULT_HF_MIRROR_BASE: str = (
    "https://huggingface.co/datasets/sautille-stroke/synapse-benchmark-assets/resolve/main"
)
DEFAULT_HF_CN_MIRROR_BASE: str = (
    "https://hf-mirror.com/datasets/sautille-stroke/synapse-benchmark-assets/resolve/main"
)

# Supported 3D mesh file extensions in deterministic resolution priority order.
SUPPORTED_MESH_EXTENSIONS: tuple[str, ...] = (".obj", ".glb", ".ply", ".stl")
_SUPPORTED_ARCHIVE_SUFFIXES: tuple[str, ...] = (
    ".tar.gz",
    ".tgz",
    ".tar.bz2",
    ".tar.xz",
    ".tar",
    ".zip",
)

# Staged external manifest written by scripts/prepare_benchmark_assets.py.
STAGED_EXTERNAL_MANIFEST_NAME: str = "staged_external_manifest.json"

# Built-in procedural asset names.
_BUILTIN_PROCEDURAL: set[str] = {
    "cube",
    "sphere",
    "cylinder",
    "torus",
    "plane",
    "cone",
    "humanoid_53",
}

# Canonical 10 external benchmark assets (3 GSO + 3 ABO + 2 OmniObject3D + 2 Thingi10K).
BUILTIN_EXTERNAL_ASSET_SPECS: tuple[tuple[str, AssetSource, str, str], ...] = (
    ("gso_ceramic_mug", AssetSource.GSO, "CC-BY-4.0", "cylinder"),
    ("gso_sneaker_scan", AssetSource.GSO, "CC-BY-4.0", "cube"),
    ("gso_toy_truck", AssetSource.GSO, "CC-BY-4.0", "cube"),
    ("abo_metal_lamp", AssetSource.ABO, "CC-BY-4.0", "cone"),
    ("abo_wooden_chair", AssetSource.ABO, "CC-BY-4.0", "cube"),
    ("abo_fabric_sofa", AssetSource.ABO, "CC-BY-4.0", "cube"),
    ("omni_scanned_fruit", AssetSource.OMNIOBJECT3D, "CC-BY-4.0", "sphere"),
    ("omni_plush_bear", AssetSource.OMNIOBJECT3D, "CC-BY-4.0", "sphere"),
    ("thingi10k_gear", AssetSource.THINGI10K, "CC0-1.0", "torus"),
    ("thingi10k_lattice", AssetSource.THINGI10K, "MIT", "torus"),
)

# Backwards-compatible lookup aliases for legacy M50/RFC-0063 prototype IDs.
LEGACY_EXTERNAL_ASSET_ALIASES: dict[str, str] = {
    "gso_shoe": "gso_sneaker_scan",
    "gso_camera": "gso_ceramic_mug",
    "objaverse_chair": "abo_wooden_chair",
}

_PREPARE_FIX_HINT: str = (
    "Run 'python scripts/prepare_benchmark_assets.py --dataset all --verify' "
    "to stage and verify external assets locally, or set SYNAPSE_EXTERNAL_DATASETS_DIR."
)


def expand_mirror_url(raw_url: str) -> str | None:
    """Expand ``${DERVGEN_ASSET_MIRROR}`` template if present; return None if unset."""
    cleaned = raw_url.strip()
    if not cleaned:
        return None
    placeholder = "${DERVGEN_ASSET_MIRROR}"
    if placeholder in cleaned:
        mirror_base = os.environ.get("DERVGEN_ASSET_MIRROR", "").strip().rstrip("/")
        if not mirror_base:
            return None
        return cleaned.replace(placeholder, mirror_base)
    return cleaned


def _is_archive_path(path: Path) -> bool:
    name_l = path.name.lower()
    return any(name_l.endswith(sfx) for sfx in _SUPPORTED_ARCHIVE_SUFFIXES)


def _validate_archive_member_path(member_name: str, unpack_root: Path) -> Path | None:
    """Validate an archive member path against Zip-Slip / Tar-Slip traversal."""
    norm = member_name.replace("\\", "/").strip()
    if norm in {"", ".", "./"}:
        return None
    if norm.startswith("/") or (len(norm) >= 2 and norm[1] == ":"):
        raise ContractValidationError(
            f"Unsafe absolute archive member path rejected: {member_name!r}",
            agent_fix_hint="Re-pack the archive using clean relative paths without leading slashes.",
        )
    rel_posix = PurePosixPath(norm)
    if ".." in rel_posix.parts:
        raise ContractValidationError(
            f"Unsafe path traversal ('..') in archive member rejected: {member_name!r}",
            agent_fix_hint="Remove parent-directory traversal entries from the archive.",
        )
    target = (unpack_root / norm).resolve()
    if target != unpack_root and unpack_root not in target.parents:
        raise ContractValidationError(
            f"Archive member escapes target extraction root: {member_name!r}",
            agent_fix_hint="Ensure every archive entry resolves within the extraction root.",
        )
    return target


def _assert_no_symlink_parents(rel_posix: PurePosixPath, unpack_root: Path) -> None:
    """Verify no intermediate directory component under *unpack_root* is a symlink."""
    cur = unpack_root
    for part in rel_posix.parent.parts:
        if part in {"", "."}:
            continue
        cur = cur / part
        if cur.is_symlink():
            raise ContractValidationError(
                f"Blocked symlink directory component during archive extraction: {cur}",
                agent_fix_hint="Remove symlink entries from the archive before staging.",
            )


def safe_extract_archive(archive_path: Path, dest_dir: Path) -> Path:
    """Safely extract a ``.zip`` or ``.tar*`` archive with Zip-Slip / Tar-Slip guards.

    Rejects absolute paths, Windows drive letters, ``..`` traversal, symlinks,
    hardlinks, FIFOs, and device nodes. Extracts atomically via a staging sibling
    directory and returns *dest_dir*.
    """
    archive_path = Path(archive_path)
    dest_dir = Path(dest_dir)
    if not archive_path.is_file():
        raise AssetNotFoundError(
            f"Archive file not found: {archive_path}",
            agent_fix_hint=_PREPARE_FIX_HINT,
        )

    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    unpack_tmp = (
        dest_dir.parent / f".{dest_dir.name}.{os.getpid()}.{threading.get_ident()}.unpack_tmp"
    )
    shutil.rmtree(unpack_tmp, ignore_errors=True)
    unpack_tmp.mkdir(parents=True, exist_ok=True)
    unpack_root = unpack_tmp.resolve()
    name_l = archive_path.name.lower()

    try:
        if name_l.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                for info in zf.infolist():
                    mode = info.external_attr >> 16
                    if stat.S_ISLNK(mode):
                        raise ContractValidationError(
                            f"Blocked symlink entry in zip archive: {info.filename!r}",
                            agent_fix_hint="Repackage archive without symbolic links.",
                        )
                    target = _validate_archive_member_path(info.filename, unpack_root)
                    if target is None:
                        continue
                    rel_posix = PurePosixPath(info.filename.replace("\\", "/").strip())
                    _assert_no_symlink_parents(rel_posix, unpack_root)
                    if info.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info, "r") as src_f, target.open("wb") as out_f:
                            shutil.copyfileobj(src_f, out_f)
        elif any(
            name_l.endswith(sfx) for sfx in (".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".tar")
        ):
            with tarfile.open(archive_path, "r:*") as tf:
                for member in tf.getmembers():
                    if (
                        member.issym()
                        or member.islnk()
                        or member.isdev()
                        or member.ischr()
                        or member.isblk()
                        or member.isfifo()
                    ):
                        raise ContractValidationError(
                            f"Blocked unsafe non-regular tar member: {member.name!r}",
                            agent_fix_hint="Repackage archive containing only regular files and directories.",
                        )
                    target = _validate_archive_member_path(member.name, unpack_root)
                    if target is None:
                        continue
                    rel_posix = PurePosixPath(member.name.replace("\\", "/").strip())
                    _assert_no_symlink_parents(rel_posix, unpack_root)
                    if member.isdir():
                        target.mkdir(parents=True, exist_ok=True)
                    elif member.isfile():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tar_src_f = tf.extractfile(member)
                        if tar_src_f is not None:
                            with tar_src_f, target.open("wb") as out_f:
                                shutil.copyfileobj(tar_src_f, out_f)
        else:
            raise ContractValidationError(
                f"Unsupported archive format for {archive_path.name!r}.",
                agent_fix_hint="Provide a .zip, .tar, .tar.gz, or .tgz archive.",
            )

        if dest_dir.exists() or dest_dir.is_symlink():
            if dest_dir.is_symlink() or dest_dir.is_file():
                dest_dir.unlink()
            else:
                shutil.rmtree(dest_dir)
        os.replace(unpack_tmp, dest_dir)
    finally:
        shutil.rmtree(unpack_tmp, ignore_errors=True)

    return dest_dir


def _find_mesh_in_directory(root_dir: Path, preferred_name: str = "") -> Path | None:
    """Locate a 3D mesh file deterministically inside *root_dir*."""
    if not root_dir.is_dir():
        return None
    preferred_stems: list[str] = []
    if preferred_name:
        preferred_stems.append(preferred_name)
    preferred_stems.append("model")
    for stem in preferred_stems:
        for ext in SUPPORTED_MESH_EXTENSIONS:
            cand = root_dir / f"{stem}{ext}"
            if cand.is_file():
                return cand
    for ext in SUPPORTED_MESH_EXTENSIONS:
        matches = sorted(p for p in root_dir.rglob(f"*{ext}") if p.is_file())
        if matches:
            return matches[0]
    return None


def _lookup_staged_manifest_entry(
    base_dir: Path,
    cand_path: Path,
    asset_id: str,
    src_sub: str,
) -> tuple[str, bool] | None:
    """Read ``(sha256, is_pinned)`` from ``staged_external_manifest.json`` if present."""
    manifest_path = base_dir / STAGED_EXTERNAL_MANIFEST_NAME
    if not manifest_path.is_file():
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    assets = payload.get("assets", [])
    if not isinstance(assets, list):
        return None
    try:
        rel_posix = cand_path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        rel_posix = ""
    for item in assets:
        if not isinstance(item, dict):
            continue
        item_sha = str(item.get("sha256", "")).strip().lower()
        if len(item_sha) != 64:
            continue
        is_pinned = (
            item.get("sha256_verified") is not False
            and item.get("verification_mode") != "unpinned_tofu"
        )
        item_rel = str(item.get("relative_path", "")).replace("\\", "/")
        if rel_posix and item_rel == rel_posix:
            return item_sha, is_pinned
        item_id = str(item.get("asset_id", ""))
        item_src = str(item.get("source", ""))
        if item_id == asset_id and (not src_sub or item_src == src_sub):
            return item_sha, is_pinned
    return None


def _lookup_staged_manifest_sha256(
    base_dir: Path,
    cand_path: Path,
    asset_id: str,
    src_sub: str,
) -> str | None:
    """Read staged SHA-256 from ``staged_external_manifest.json`` if present in *base_dir*."""
    hit = _lookup_staged_manifest_entry(base_dir, cand_path, asset_id, src_sub)
    return hit[0] if hit is not None else None


@dataclass
class ExternalDatasetSpec:
    """Metadata descriptor for external 3D dataset ingestion & pre-validation."""

    source: AssetSource
    asset_id: str
    license: str = "CC-BY-4.0"
    dataset_category: str = ""
    sha256: str = ""
    fallback_procedural: str = "cube"
    up_axis: str = "Y"
    require_watertight: bool = True

    def __post_init__(self) -> None:
        validate_external_license(self.source, self.license)


def normalize_external_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    up_axis: str = "Z",
    target_radius: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize an external 3D mesh to right-handed Y-up unit bounding sphere.

    1. Validates finite coordinates.
    2. Rotates ``Z-up -> Y-up`` via ``(x, y, z) -> (x, z, -y)`` when ``up_axis=='Z'``.
    3. Centers bounding-box centroid at origin ``(0, 0, 0)``.
    4. Scales uniformly to ``target_radius`` (preserving aspect ratio).
    """
    v = np.asarray(vertices, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise ContractValidationError(
            "Cannot normalize empty or malformed mesh vertices.",
            agent_fix_hint="Provide vertices with non-empty shape (N, 3).",
        )
    if not np.all(np.isfinite(v)):
        raise ContractValidationError(
            "External mesh contains NaN or Inf vertex coordinates.",
            agent_fix_hint="Sanitize mesh geometry before normalization.",
        )

    axis_u = up_axis.strip().upper()
    if axis_u == "Z":
        # (x, y, z) -> (x, z, -y) right-handed determinant +1
        v = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
    elif axis_u != "Y":
        raise ContractValidationError(
            f"Unsupported up_axis {up_axis!r}; expected 'Y' or 'Z'.",
            agent_fix_hint="Specify up_axis='Y' or up_axis='Z'.",
        )

    min_c = np.min(v, axis=0)
    max_c = np.max(v, axis=0)
    center = 0.5 * (min_c + max_c)
    v = v - center[np.newaxis, :]
    radii = np.linalg.norm(v, axis=1)
    max_r = float(np.max(radii))
    if max_r <= 1e-12:
        raise ContractValidationError(
            "Degenerate zero-extent mesh cannot be normalized to unit radius.",
            agent_fix_hint="Filter degenerate zero-volume assets in Stage 0.",
        )
    v = v * (float(target_radius) / max_r)
    return v.astype(np.float32), f.astype(np.int32)


def filter_stage0_quality(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    min_faces: int = 4,
    max_faces: int = 2_000_000,
    min_area: float = 1e-12,
    require_manifold: bool = False,
    require_watertight: bool = False,
) -> tuple[bool, list[str]]:
    """Pre-ingestion Stage 0 topology & geometry filter for external 3D assets.

    Returns ``(passed, reasons)`` cleanly without throwing so callers can reject
    corrupt assets or fall back to procedural proxies.
    """
    reasons: list[str] = []
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)

    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        reasons.append("empty_or_invalid_vertices")
        return False, reasons
    if f.ndim != 2 or f.shape[1] < 3 or len(f) == 0:
        reasons.append("empty_or_invalid_faces")
        return False, reasons
    if not np.all(np.isfinite(v)):
        reasons.append("non_finite_vertex_coordinates")
    if len(f) < min_faces:
        reasons.append(f"face_count_below_min:{len(f)}<{min_faces}")
    if len(f) > max_faces:
        reasons.append(f"face_count_above_max:{len(f)}>{max_faces}")
    if int(np.min(f)) < 0 or int(np.max(f)) >= len(v):
        reasons.append("out_of_range_face_index")
        return False, reasons

    extent = np.max(v, axis=0) - np.min(v, axis=0)
    if float(np.max(extent)) <= 1e-8:
        reasons.append("zero_bounding_extent")

    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=-1)
    if int(np.sum(areas <= min_area)) > 0:
        reasons.append(f"degenerate_zero_area_faces:{int(np.sum(areas <= min_area))}")

    if require_manifold or require_watertight:
        from synapse.recon.geometry import check_manifold, check_watertight

        if require_manifold and not check_manifold(v, f):
            reasons.append("non_manifold_surface")
        if require_watertight and not check_watertight(v, f):
            reasons.append("non_watertight_surface")

    return len(reasons) == 0, reasons


@dataclass
class AssetEntry:
    """Descriptor for a benchmark asset.

    Attributes
    ----------
    name:
        Unique asset identifier.
    url:
        Optional remote URL for downloadable glTF / OBJ models or archives.
    sha256:
        Expected SHA-256 hex digest of the downloaded file.
    builtin:
        ``True`` if the asset can be generated from procedural
        geometry without any external download.
    mirror_urls:
        Optional ordered fallback mirror URLs (supports ``${DERVGEN_ASSET_MIRROR}``).
    source:
        Optional external dataset source enum.
    license:
        SPDX license identifier.
    fallback_procedural:
        Procedural primitive name used when ``strict_external=False`` and offline.
    """

    name: str
    url: str | None = None
    sha256: str | None = None
    builtin: bool = False
    mirror_urls: list[str] = field(default_factory=list)
    source: AssetSource | None = None
    license: str = "MIT"
    fallback_procedural: str = ""


class AssetRegistry:
    """Registry for benchmark assets.

    Pre-registers standard geometric primitives, the Humanoid-53 proxy, and the
    10 canonical external benchmark scenario assets. Additional assets can be
    registered at runtime.
    """

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self._entries: dict[str, AssetEntry] = {}
        self._cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self.last_resolution_meta: dict[str, Any] = {}
        self._register_builtins()

    # ── public API ────────────────────────────────────────────────

    def register(self, entry: AssetEntry) -> None:
        """Register an asset entry."""
        self._entries[entry.name] = entry

    def get(self, name: str) -> AssetEntry:
        """Retrieve an asset entry by name (with legacy alias fallback).

        Raises
        ------
        KeyError
            If the asset is not registered.
        """
        if name in self._entries:
            return self._entries[name]
        alias_target = LEGACY_EXTERNAL_ASSET_ALIASES.get(name)
        if alias_target and alias_target in self._entries:
            return self._entries[alias_target]
        raise KeyError(f"Asset '{name}' not registered. Available: {sorted(self._entries.keys())}")

    def list_all(self) -> list[AssetEntry]:
        """Return all registered asset entries."""
        return list(self._entries.values())

    def scan_local_corpus(
        self,
        root_dir: Path | str,
        *,
        source: AssetSource | str | None = None,
        extensions: tuple[str, ...] = SUPPORTED_MESH_EXTENSIONS,
        verify_stage0: bool = False,
        register: bool = True,
    ) -> list[dict[str, Any]]:
        """Scan a local external-dataset directory and optionally register assets.

        Raises
        ------
        AssetNotFoundError
            If *root_dir* does not exist or is not a directory.
        """
        root_path = Path(root_dir)
        if not root_path.is_dir():
            raise AssetNotFoundError(
                f"Local external corpus directory does not exist: {root_path}",
                agent_fix_hint="Provide an existing local dataset root directory.",
            )

        src_sub = source.value if isinstance(source, AssetSource) else str(source or "")
        scan_base = (
            root_path / src_sub if (src_sub and (root_path / src_sub).is_dir()) else root_path
        )
        ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}

        discovered: list[dict[str, Any]] = []
        for file_path in sorted(scan_base.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in ext_set:
                continue
            sha_hex = self._compute_sha256(file_path)
            asset_id = file_path.stem
            stage0_passed = True
            stage0_reasons: list[str] = []
            if verify_stage0 and file_path.suffix.lower() == ".obj":
                from synapse.render_core.mesh import load_obj

                mesh = load_obj(file_path)
                stage0_passed, stage0_reasons = filter_stage0_quality(mesh.vertices, mesh.faces)

            if register:
                self.register(
                    AssetEntry(
                        name=asset_id,
                        url=None,
                        sha256=sha_hex,
                        builtin=False,
                    )
                )
            discovered.append(
                {
                    "asset_id": asset_id,
                    "source": src_sub or file_path.parent.name,
                    "path": str(file_path),
                    "ext": file_path.suffix.lower(),
                    "sha256": sha_hex,
                    "bytes": int(file_path.stat().st_size),
                    "stage0_passed": stage0_passed,
                    "stage0_reasons": stage0_reasons,
                }
            )
        return discovered

    def _effective_cache_dir(self) -> Path:
        if self._cache_dir is not None:
            return self._cache_dir
        env_cache = os.environ.get("SYNAPSE_ASSET_CACHE")
        if env_cache:
            return Path(env_cache)
        return SYNAPSE_ASSET_CACHE

    def _build_local_search_roots(self, local_root: Path | str | None) -> list[Path]:
        """Build deterministic priority-ordered local external dataset roots."""
        raw_roots: list[Path] = []
        if local_root is not None:
            local_root_path = Path(local_root)
            if not local_root_path.is_dir():
                raise AssetNotFoundError(
                    f"Explicit local_root directory not found: {local_root_path}",
                    agent_fix_hint="Pass an existing directory to local_root.",
                )
            raw_roots.append(local_root_path)

        env_dir = os.environ.get("SYNAPSE_EXTERNAL_DATASETS_DIR")
        if env_dir:
            raw_roots.append(Path(env_dir))

        open_data_dir = os.environ.get("DERVGEN_OPEN_DATA")
        if open_data_dir:
            raw_roots.append(Path(open_data_dir))

        repo_root = Path(__file__).resolve().parents[3]
        raw_roots.append(repo_root / "data" / "external")
        raw_roots.append(repo_root / "data" / "benchmarks" / "external")

        deduped: list[Path] = []
        seen: set[str] = set()
        for root in raw_roots:
            key = str(root)
            if key not in seen:
                seen.add(key)
                deduped.append(root)
        return deduped

    def _find_local_external(
        self,
        roots: Sequence[Path],
        names: Sequence[str],
        src_sub: str,
    ) -> tuple[Path, Path] | None:
        """Search local roots for a staged external asset; return ``(file_path, base_dir)``."""
        for root in roots:
            if not root.exists():
                continue
            base_dirs: list[Path] = [root]
            if root.name != "external" and (root / "external").is_dir():
                base_dirs.append(root / "external")
            for base in base_dirs:
                for asset_name in names:
                    if src_sub:
                        for ext in SUPPORTED_MESH_EXTENSIONS:
                            cand = base / src_sub / f"{asset_name}{ext}"
                            if cand.is_file():
                                return cand, base
                        nested_dir = base / src_sub / asset_name
                        nested_hit = _find_mesh_in_directory(nested_dir, preferred_name=asset_name)
                        if nested_hit is not None:
                            return nested_hit, base
                    for ext in SUPPORTED_MESH_EXTENSIONS:
                        cand = base / f"{asset_name}{ext}"
                        if cand.is_file():
                            return cand, base
                    flat_nested = base / asset_name
                    flat_hit = _find_mesh_in_directory(flat_nested, preferred_name=asset_name)
                    if flat_hit is not None:
                        return flat_hit, base
        return None

    def resolve(
        self,
        name: str,
        *,
        fallback_procedural: str = "",
        strict_external: bool = False,
        expected_sha256: str = "",
        source: AssetSource | str | None = None,
        local_root: Path | str | None = None,
        url: str | None = None,
        mirror_urls: Sequence[str] | None = None,
        allow_download: bool = False,
        allow_loopback: bool = False,
        require_pinned_sha256: bool = False,
    ) -> Path:
        """Resolve an asset to a local file path.

        Resolution order:
        1. Builtin procedural primitives -> generated/cached OBJ in cache directory.
        2. Local external roots in deterministic priority order:
           ``[local_root, $SYNAPSE_EXTERNAL_DATASETS_DIR, $DERVGEN_OPEN_DATA,
           data/external, data/benchmarks/external]`` (checking both
           ``{root}/{source}/{asset_id}.{obj,glb,ply,stl}`` and
           ``{root}/{source}/{asset_id}/...``). Verifies SHA-256 against
           *expected_sha256* or ``staged_external_manifest.json`` when present.
        3. Remote mirror download (ONLY when ``allow_download=True``) via SSRF-safe
           HTTP with mandatory SHA-256 verification and Zip-Slip/Tar-Slip safe
           archive extraction.
        4. If ``strict_external=True``, raises :class:`AssetNotFoundError` (exit 20).
        5. Otherwise falls back to *fallback_procedural* for offline CI.
        """
        cache_dir = self._effective_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)

        alias_target = (
            LEGACY_EXTERNAL_ASSET_ALIASES.get(name) if name not in self._entries else None
        )
        entry = self._entries.get(name) or (
            self._entries.get(alias_target) if alias_target else None
        )
        effective_source = source if source is not None else (entry.source if entry else None)
        src_sub = (
            effective_source.value
            if isinstance(effective_source, AssetSource)
            else str(effective_source or "")
        )
        self.last_resolution_meta = {
            "asset_id": name,
            "source": src_sub,
            "fallback_used": False,
            "stage0_passed": True,
        }

        # 1. Built-in procedural primitive
        if entry is not None and entry.builtin:
            resolved_builtin = self._resolve_builtin(entry, cache_dir)
            self.last_resolution_meta["resolved_via"] = "builtin_procedural"
            self.last_resolution_meta["resolved_path"] = str(resolved_builtin)
            return resolved_builtin

        effective_sha256 = (
            expected_sha256.strip().lower()
            if expected_sha256
            else (entry.sha256.strip().lower() if entry and entry.sha256 else "")
        )

        # 2. Local external dataset roots (always checked before remote downloads)
        ext_roots = self._build_local_search_roots(local_root)
        search_names = [name]
        if alias_target and alias_target != name:
            search_names.append(alias_target)

        local_hit = self._find_local_external(ext_roots, search_names, src_sub)
        if local_hit is not None:
            cand, matched_base = local_hit
            manifest_entry = (
                None
                if effective_sha256
                else _lookup_staged_manifest_entry(
                    matched_base, cand, alias_target or name, src_sub
                )
            )
            manifest_sha = manifest_entry[0] if manifest_entry is not None else ""
            manifest_is_pinned = manifest_entry[1] if manifest_entry is not None else False
            check_sha = effective_sha256 or manifest_sha
            has_pinned_sha = bool(effective_sha256) or (bool(manifest_sha) and manifest_is_pinned)
            if require_pinned_sha256 and not has_pinned_sha:
                raise AssetNotFoundError(
                    f"Pinned 64-hex SHA-256 required for local external asset {cand}, "
                    "but no pinned digest was found in expected_sha256 or staged manifest.",
                    agent_fix_hint=_PREPARE_FIX_HINT,
                    details={"asset_id": name, "path": str(cand)},
                )
            if check_sha and not self._verify_sha256(cand, check_sha):
                actual_sha = self._compute_sha256(cand)
                msg = (
                    f"SHA256 mismatch for external asset {cand}: "
                    f"expected {check_sha}, got {actual_sha}."
                )
                if strict_external:
                    raise AssetNotFoundError(
                        msg,
                        agent_fix_hint=_PREPARE_FIX_HINT,
                        details={
                            "asset_id": name,
                            "path": str(cand),
                            "expected_sha256": check_sha,
                            "actual_sha256": actual_sha,
                        },
                    )
                raise ContractValidationError(
                    msg,
                    agent_fix_hint="Re-stage or verify the integrity of the local external asset.",
                )
            self.last_resolution_meta["resolved_via"] = "local_external"
            self.last_resolution_meta["resolved_path"] = str(cand)
            self.last_resolution_meta["sha256_verified"] = bool(has_pinned_sha)
            self.last_resolution_meta["verification_mode"] = (
                "pinned_sha256" if has_pinned_sha else "unpinned_tofu"
            )
            if check_sha:
                self.last_resolution_meta["sha256"] = check_sha
            return cand

        # 3. Remote mirror download when explicitly allowed
        raw_urls: list[str] = []
        if url:
            raw_urls.append(url)
        if mirror_urls:
            raw_urls.extend(mirror_urls)
        if entry is not None:
            if entry.url:
                raw_urls.append(entry.url)
            if entry.mirror_urls:
                raw_urls.extend(entry.mirror_urls)

        candidate_urls: list[str] = []
        seen_urls: set[str] = set()
        for raw_u in raw_urls:
            expanded = expand_mirror_url(raw_u)
            if expanded and expanded not in seen_urls:
                seen_urls.add(expanded)
                candidate_urls.append(expanded)

        if allow_download and candidate_urls:
            download_entry = AssetEntry(
                name=name,
                url=candidate_urls[0],
                sha256=effective_sha256 or None,
                builtin=False,
                mirror_urls=candidate_urls[1:],
                source=effective_source if isinstance(effective_source, AssetSource) else None,
                fallback_procedural=fallback_procedural
                or (entry.fallback_procedural if entry else ""),
            )
            return self._resolve_remote(
                download_entry,
                cache_dir,
                allow_loopback=allow_loopback,
                strict_external=strict_external,
                require_pinned_sha256=require_pinned_sha256,
            )

        # 4. Strict fail-closed gate (Exit 20)
        if strict_external:
            raise AssetNotFoundError(
                f"External asset '{name}' not found locally and strict_external=True "
                f"(allow_download={allow_download}).",
                agent_fix_hint=_PREPARE_FIX_HINT,
                details={
                    "asset_id": name,
                    "source": src_sub,
                    "searched_roots": [str(r) for r in ext_roots],
                },
            )

        # 5. Offline procedural fallback when strict_external=False
        effective_fallback = fallback_procedural or (entry.fallback_procedural if entry else "")
        if effective_fallback and effective_fallback in _BUILTIN_PROCEDURAL:
            self.last_resolution_meta["fallback_used"] = True
            self.last_resolution_meta["resolved_via"] = f"fallback_procedural:{effective_fallback}"
            resolved_fb = self._resolve_builtin(
                AssetEntry(name=effective_fallback, builtin=True), cache_dir
            )
            self.last_resolution_meta["resolved_path"] = str(resolved_fb)
            return resolved_fb

        if name in _BUILTIN_PROCEDURAL:
            return self._resolve_builtin(AssetEntry(name=name, builtin=True), cache_dir)

        if entry is None:
            # Preserves KeyError contract for unknown unregistered IDs.
            self.get(name)

        raise AssetNotFoundError(
            f"Cannot resolve asset '{name}': not found locally and download is disabled.",
            agent_fix_hint=_PREPARE_FIX_HINT,
        )

    def resolve_with_metadata(
        self,
        asset: Asset | str,
        *,
        strict_external: bool = False,
        local_root: Path | str | None = None,
        allow_download: bool = False,
        allow_loopback: bool = False,
        require_pinned_sha256: bool = False,
    ) -> tuple[Path, dict[str, Any]]:
        """Resolve a scenario :class:`Asset` or string ID and return ``(path, metadata)``."""
        if isinstance(asset, Asset):
            validate_external_license(asset.source, asset.license)
            path = self.resolve(
                asset.id,
                fallback_procedural=asset.fallback_procedural,
                strict_external=strict_external,
                expected_sha256=asset.sha256 or "",
                source=asset.source,
                local_root=local_root,
                url=asset.url,
                mirror_urls=asset.mirror_urls,
                allow_download=allow_download,
                allow_loopback=allow_loopback,
                require_pinned_sha256=require_pinned_sha256,
            )
            meta = dict(self.last_resolution_meta)
            meta["license"] = asset.license
            meta["up_axis"] = asset.up_axis
            meta["dataset_category"] = asset.dataset_category
            if asset.url:
                meta["url"] = asset.url
            if asset.mirror_urls:
                meta["mirror_urls"] = list(asset.mirror_urls)
            return path, meta

        path = self.resolve(
            asset,
            strict_external=strict_external,
            local_root=local_root,
            allow_download=allow_download,
            allow_loopback=allow_loopback,
            require_pinned_sha256=require_pinned_sha256,
        )
        return path, dict(self.last_resolution_meta)

    # ── private ───────────────────────────────────────────────────

    def _register_builtins(self) -> None:
        """Pre-register standard procedural primitives and the 10 external scenario assets."""
        for prim in _BUILTIN_PROCEDURAL:
            self._entries[prim] = AssetEntry(
                name=prim,
                builtin=True,
            )
        for asset_id, source, license_id, fallback_proc in BUILTIN_EXTERNAL_ASSET_SPECS:
            rel_path = f"external/{source.value}/{asset_id}.glb"
            self._entries[asset_id] = AssetEntry(
                name=asset_id,
                url=f"{DEFAULT_HF_MIRROR_BASE}/{rel_path}",
                mirror_urls=[
                    f"${{DERVGEN_ASSET_MIRROR}}/{rel_path}",
                    f"{DEFAULT_HF_CN_MIRROR_BASE}/{rel_path}",
                ],
                builtin=False,
                source=source,
                license=license_id,
                fallback_procedural=fallback_proc,
            )

    def _resolve_builtin(
        self,
        entry: AssetEntry,
        cache_dir: Path,
    ) -> Path:
        """Generate a procedural mesh and cache as OBJ."""
        obj_path = cache_dir / f"{entry.name}.obj"
        if obj_path.is_file():
            return obj_path

        if entry.name == "humanoid_53":
            from synapse.render_core.procedural import (
                generate_humanoid_proxy,
            )

            verts, faces, _ = generate_humanoid_proxy()
            lines = [
                "# Synapse-Bench humanoid_53 proxy",
                f"# Vertices: {len(verts)}, Faces: {len(faces)}",
            ]
            for v in verts:
                lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
            for f in faces:
                lines.append(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}")
            obj_path.parent.mkdir(parents=True, exist_ok=True)
            obj_path.write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8",
            )
            return obj_path

        if entry.name == "cone":
            mesh = generate_procedural_mesh("cone")
            mesh.save_obj(obj_path)
            return obj_path

        mesh = generate_procedural_mesh(entry.name)
        mesh.save_obj(obj_path)
        return obj_path

    def _resolve_remote(
        self,
        entry: AssetEntry,
        cache_dir: Path,
        *,
        allow_loopback: bool = False,
        strict_external: bool = False,
        require_pinned_sha256: bool = False,
    ) -> Path:
        """Download a remote asset with SSRF guard, SHA-256 check, and safe archive extraction."""
        from synapse.bridge.http_security import safe_urlopen

        pinned_sha = (entry.sha256 or "").strip().lower()
        if require_pinned_sha256 and len(pinned_sha) != 64:
            raise AssetNotFoundError(
                f"Pinned 64-hex SHA-256 required before downloading remote asset '{entry.name}'.",
                agent_fix_hint=_PREPARE_FIX_HINT,
                details={"asset_id": entry.name},
            )

        urls: list[str] = []
        if entry.url:
            urls.append(entry.url)
        urls.extend(entry.mirror_urls)
        if not urls:
            raise AssetNotFoundError(
                f"No remote URLs configured for asset '{entry.name}'.",
                agent_fix_hint=_PREPARE_FIX_HINT,
            )

        last_exc: Exception | None = None
        for cand_url in urls:
            if cand_url.lower().startswith("file://"):
                raise ContractValidationError(
                    f"file:// URLs forbidden in asset registry: {cand_url}",
                    agent_fix_hint="Use http:// or https:// URLs for remote benchmark assets.",
                )

            url_hash = hashlib.sha256(cand_url.encode("utf-8")).hexdigest()[:16]
            raw_filename = cand_url.split("?", 1)[0].rsplit("/", 1)[-1] or f"{entry.name}.glb"
            local_path = cache_dir / f"{url_hash}_{raw_filename}"

            if (
                local_path.is_file()
                and pinned_sha
                and not self._verify_sha256(local_path, pinned_sha)
            ):
                actual_sha = self._compute_sha256(local_path)
                if strict_external:
                    raise AssetNotFoundError(
                        f"SHA256 mismatch for cached remote asset {local_path}: "
                        f"expected {pinned_sha}, got {actual_sha}.",
                        agent_fix_hint=_PREPARE_FIX_HINT,
                        details={
                            "asset_id": entry.name,
                            "path": str(local_path),
                            "expected_sha256": pinned_sha,
                            "actual_sha256": actual_sha,
                        },
                    )
                logger.warning(
                    "SHA256 mismatch for cached %s, re-downloading",
                    local_path,
                )
                local_path.unlink()

            if not local_path.is_file():
                part_path = cache_dir / f".{url_hash}_{raw_filename}.{os.getpid()}.part"
                try:
                    logger.info("Downloading %s -> %s", cand_url, local_path)
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    with (
                        safe_urlopen(cand_url, timeout=30.0, allow_loopback=allow_loopback) as resp,
                        part_path.open("wb") as f,
                    ):
                        while chunk := resp.read(65536):
                            f.write(chunk)
                except ContractValidationError:
                    with contextlib.suppress(OSError):
                        part_path.unlink()
                    raise
                except Exception as exc:
                    with contextlib.suppress(OSError):
                        part_path.unlink()
                    last_exc = exc
                    continue

                if pinned_sha and not self._verify_sha256(part_path, pinned_sha):
                    actual_sha = self._compute_sha256(part_path)
                    with contextlib.suppress(OSError):
                        part_path.unlink()
                    raise AssetNotFoundError(
                        f"SHA256 mismatch for downloaded asset '{entry.name}' from {cand_url}: "
                        f"expected {pinned_sha}, got {actual_sha}.",
                        agent_fix_hint=_PREPARE_FIX_HINT,
                        details={
                            "asset_id": entry.name,
                            "url": cand_url,
                            "expected_sha256": pinned_sha,
                            "actual_sha256": actual_sha,
                        },
                    )
                os.replace(part_path, local_path)

            resolved_path = local_path
            if _is_archive_path(local_path):
                extract_dir = cache_dir / f"{url_hash}_{entry.name}_extracted"
                safe_extract_archive(local_path, extract_dir)
                mesh_path = _find_mesh_in_directory(extract_dir, preferred_name=entry.name)
                if mesh_path is None:
                    raise AssetNotFoundError(
                        f"Archive {local_path.name} contained no supported mesh file "
                        f"{SUPPORTED_MESH_EXTENSIONS}.",
                        agent_fix_hint="Package at least one .obj/.glb/.ply/.stl mesh inside the archive.",
                    )
                resolved_path = mesh_path

            verified = bool(pinned_sha)
            self.last_resolution_meta["resolved_via"] = "remote_mirror"
            self.last_resolution_meta["resolved_url"] = cand_url
            self.last_resolution_meta["resolved_path"] = str(resolved_path)
            self.last_resolution_meta["fallback_used"] = False
            self.last_resolution_meta["sha256_verified"] = verified
            self.last_resolution_meta["verification_mode"] = (
                "pinned_sha256" if verified else "unpinned_tofu"
            )
            if verified:
                self.last_resolution_meta["sha256"] = pinned_sha
            return resolved_path

        if not strict_external:
            fallback_name = entry.fallback_procedural
            if fallback_name in _BUILTIN_PROCEDURAL:
                logger.warning(
                    "Download failed for %s, falling back to procedural %s: %s",
                    entry.name,
                    fallback_name,
                    last_exc,
                )
                self.last_resolution_meta["fallback_used"] = True
                self.last_resolution_meta["resolved_via"] = f"fallback_procedural:{fallback_name}"
                return self._resolve_builtin(
                    AssetEntry(name=fallback_name, builtin=True), cache_dir
                )

        raise AssetNotFoundError(
            f"Cannot download asset '{entry.name}' from mirror(s) {urls}: {last_exc}",
            agent_fix_hint=_PREPARE_FIX_HINT,
            details={"asset_id": entry.name, "urls": urls},
        ) from last_exc

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha.update(chunk)
        return sha.hexdigest()

    @classmethod
    def _verify_sha256(cls, path: Path, expected: str) -> bool:
        """Verify SHA-256 digest of a file (case-insensitive hex comparison)."""
        return cls._compute_sha256(path).lower() == expected.strip().lower()


class ScenarioRegistry:
    """Registry that scans and indexes built-in benchmark scenarios.

    On initialisation, scans ``python/synapse/bench/scenarios/*.json``
    and indexes all scenarios by ID and tier.
    """

    def __init__(self) -> None:
        self._scenarios: dict[str, Scenario] = {}
        self._by_tier: dict[str, list[str]] = {}
        self._scan()

    def _scan(self) -> None:
        """Scan scenario directory and build indices."""
        all_scenarios = _list_scenarios()
        for s in all_scenarios:
            self._scenarios[s.id] = s
            tier_key = s.tier.value
            self._by_tier.setdefault(tier_key, []).append(s.id)

    def list_scenarios(self) -> list[str]:
        """Return all scenario IDs in sorted order."""
        return sorted(self._scenarios.keys())

    def load_scenario(self, name: str) -> Scenario:
        """Load a scenario by ID.

        Raises
        ------
        KeyError
            If the scenario ID is not found.
        """
        if name not in self._scenarios:
            raise KeyError(f"Scenario '{name}' not found. Available: {self.list_scenarios()}")
        return self._scenarios[name]

    def list_by_tier(self, tier: str) -> list[str]:
        """Return scenario IDs filtered by tier (e.g. 'T1').

        Parameters
        ----------
        tier:
            Tier string such as ``"T1"``, ``"T2"``, etc.
        """
        return sorted(self._by_tier.get(tier, []))
