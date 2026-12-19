"""Safe archive extraction, mirror expansion, and external mesh normalization helpers."""

from __future__ import annotations

import json
import logging
import os
import shutil
import stat
import tarfile
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np

from synapse.bench.scenario import (
    AssetSource,
    Scenario,
    validate_external_license,
)
from synapse.bench.scenario import (
    list_scenarios as _list_scenarios,
)
from synapse.errors import AssetNotFoundError, ContractValidationError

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
