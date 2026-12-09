# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Couture-Bench (SYN-RFC-0073 ``G-CHS-01 .. G-CHS-06``) batch quality gate evaluator.

Implements all 6 deterministic hard gates for multi-part Haute Couture hero assets:

- ``G-CHS-01``: Multi-part count & manifold/watertight boundary topology check
  (via :func:`synapse.inspect.geometry_gate.validate_mesh_geometry` on real ``.glb`` part meshes).
- ``G-CHS-02``: Microsurface roughness entropy (``B=256``) & ``16x16`` local variance check
  (via :func:`synapse.couture.synth.evaluate_roughness_microsurface`; rejects flat/constant
  roughness maps with ``ExitCode 40``).
- ``G-CHS-03``: Albedometer physical reflectance safe-range check
  (rejecting clipped/unphysical linear basecolor outside ``[0.02, 0.90]``).
- ``G-CHS-04``: MikkTSpace tangent-space continuity & normal-map / microsurface HF energy check.
- ``G-CHS-05``: Texel density variance & UV coverage consistency check across parts.
- ``G-CHS-06``: Commercial SPDX license compliance check
  (``commercial_only=True`` rejects NC / copyleft / unknown licenses with ``ExitCode 10``).
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from synapse.bridge.aether_bridge import has_aether_geo
from synapse.couture.synth import (
    _PART_TEMPLATES,
    MAX_ALBEDO_LINEAR,
    MIN_ALBEDO_LINEAR,
    MIN_MATTE_TANGENT_NORMAL_HF_ENERGY,
    MIN_VALID_UV_TEXELS,
    CouturePartSpec,
    _compute_grid_hf_energy,
    evaluate_roughness_microsurface,
)
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    QualityGateError,
)
from synapse.inspect.geometry_gate import validate_mesh_geometry
from synapse.models.spdx import (
    COMMERCIAL_SPDX_ALLOWLIST as _SSOT_COMMERCIAL_SPDX,
)
from synapse.models.spdx import (
    INTERNAL_COMMERCIAL_LICENSES as _SSOT_INTERNAL_LICENSES,
)

__all__ = [
    "COMMERCIAL_SAFE_SPDX_IDS",
    "COUTURE_BENCH_GATE_IDS",
    "COUTURE_BENCH_SCHEMA_VERSION",
    "FAST_MODE_CATEGORIES",
    "MAX_TEXEL_DENSITY_CV",
    "MIN_SPECULAR_ENTROPY_BITS",
    "MIN_SPECULAR_HF_ENERGY",
    "MIN_SPECULAR_LOCAL_VARIANCE",
    "MIN_UV_COVERAGE_RATIO",
    "CoutureAssetEvalResult",
    "CoutureAssetManifestEntry",
    "CoutureBenchManifest",
    "CoutureBenchReport",
    "CoutureGateCheckResult",
    "GlbPartMesh",
    "evaluate_couture_asset",
    "is_commercial_safe_spdx",
    "read_glb_parts",
    "run_couture_bench",
]

COUTURE_BENCH_SCHEMA_VERSION: str = "couture_bench.v1"
COUTURE_BENCH_GATE_IDS: tuple[str, ...] = (
    "G-CHS-01",
    "G-CHS-02",
    "G-CHS-03",
    "G-CHS-04",
    "G-CHS-05",
    "G-CHS-06",
)
FAST_MODE_CATEGORIES: tuple[str, ...] = ("footwear", "lingerie_bra", "blouse")

COMMERCIAL_SAFE_SPDX_IDS: frozenset[str] = _SSOT_COMMERCIAL_SPDX | _SSOT_INTERNAL_LICENSES

# Specular micro-variation floors (catches flat constant roughness grids on specular parts too)
MIN_SPECULAR_ENTROPY_BITS: float = 0.5
MIN_SPECULAR_LOCAL_VARIANCE: float = 1e-6
MIN_SPECULAR_HF_ENERGY: float = 1e-3

# Texel density & UV coverage thresholds (G-CHS-05)
MAX_TEXEL_DENSITY_CV: float = 0.50
MIN_UV_COVERAGE_RATIO: float = 0.50

_GLB_MAGIC: int = 0x46546C67  # "glTF"
_GLB_VERSION: int = 2
_CHUNK_JSON: int = 0x4E4F534A  # "JSON"
_CHUNK_BIN: int = 0x004E4942  # "BIN\0"
_REPO_ROOT: Path = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Self-contained Multi-Part Binary glTF 2.0 (.glb) Reader (Tier-2 safe)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GlbPartMesh:
    """One named mesh primitive/part parsed from a binary glTF 2.0 ``.glb``."""

    part_name: str
    positions: NDArray[np.float64]  # (V, 3)
    indices: NDArray[np.int64]  # (F, 3)
    normals: NDArray[np.float64] | None
    uvs: NDArray[np.float64] | None
    tangents: NDArray[np.float64] | None
    material_name: str
    base_color_factor: tuple[float, float, float, float]
    metallic_factor: float
    roughness_factor: float


def _read_glb_accessor(
    bin_data: bytes,
    buffer_views: list[dict[str, Any]],
    accessor: dict[str, Any],
) -> NDArray[Any]:
    bv = buffer_views[int(accessor.get("bufferView", 0))]
    offset = int(bv.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    count = int(accessor["count"])
    comp_type = int(accessor["componentType"])
    acc_type = str(accessor["type"])
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc_type]
    dtype_map: dict[int, Any] = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    dt = np.dtype(dtype_map[comp_type]).newbyteorder("<")
    elem_bytes = dt.itemsize * ncomp
    stride = int(bv.get("byteStride") or elem_bytes)
    if stride == elem_bytes:
        arr = np.frombuffer(bin_data, dtype=dt, count=count * ncomp, offset=offset).copy()
        return arr.reshape((count, ncomp)) if ncomp > 1 else arr
    out = np.empty((count, ncomp), dtype=dt)
    for i in range(count):
        out[i] = np.frombuffer(bin_data, dtype=dt, count=ncomp, offset=offset + i * stride)
    return out if ncomp > 1 else out.reshape((count,))


def read_glb_parts(glb_path: Path) -> list[GlbPartMesh]:
    """Read a binary glTF 2.0 (``.glb``) file preserving individual part meshes and materials."""
    if not glb_path.is_file():
        raise AssetNotFoundError(
            f"Couture GLB mesh not found: {glb_path}",
            agent_fix_hint="Verify manifest mesh_relpath and ensure data/fixtures/couture_v1/ is staged.",
            details={"path": str(glb_path)},
        )

    raw = glb_path.read_bytes()
    if len(raw) < 20:
        raise ContractValidationError(
            f"GLB file too small ({len(raw)} bytes): {glb_path}",
            agent_fix_hint="Regenerate or re-fetch a valid glTF 2.0 binary .glb file.",
        )
    magic, version, _length = struct.unpack_from("<III", raw, 0)
    if magic != _GLB_MAGIC or version != _GLB_VERSION:
        raise ContractValidationError(
            f"Invalid GLB header in {glb_path}: magic=0x{magic:x}, version={version}",
            agent_fix_hint="Ensure the asset is a valid glTF 2.0 binary (.glb) file.",
        )

    json_obj: dict[str, Any] | None = None
    bin_data = b""
    off = 12
    while off + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from("<II", raw, off)
        body = raw[off + 8 : off + 8 + chunk_len]
        if chunk_type == _CHUNK_JSON:
            json_obj = json.loads(body.decode("utf-8"))
        elif chunk_type == _CHUNK_BIN:
            bin_data = body
        off += 8 + chunk_len

    if json_obj is None:
        raise ContractValidationError(f"GLB missing JSON chunk: {glb_path}")

    meshes = json_obj.get("meshes") or []
    accessors = json_obj.get("accessors") or []
    buffer_views = json_obj.get("bufferViews") or []
    materials = json_obj.get("materials") or []

    parts: list[GlbPartMesh] = []
    for mesh_idx, mesh in enumerate(meshes):
        mesh_name = str(mesh.get("name") or f"part_{mesh_idx}")
        primitives = mesh.get("primitives") or []
        for prim_idx, prim in enumerate(primitives):
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos = _read_glb_accessor(
                bin_data, buffer_views, accessors[int(attrs["POSITION"])]
            ).astype(np.float64)
            if "indices" in prim:
                idx_raw = _read_glb_accessor(
                    bin_data, buffer_views, accessors[int(prim["indices"])]
                ).astype(np.int64)
            else:
                idx_raw = np.arange(pos.shape[0], dtype=np.int64)
            tri_count = idx_raw.size // 3
            idx = idx_raw[: tri_count * 3].reshape((tri_count, 3))

            nrm: NDArray[np.float64] | None = None
            if "NORMAL" in attrs:
                nrm = _read_glb_accessor(
                    bin_data, buffer_views, accessors[int(attrs["NORMAL"])]
                ).astype(np.float64)

            uvs: NDArray[np.float64] | None = None
            if "TEXCOORD_0" in attrs:
                uvs = _read_glb_accessor(
                    bin_data, buffer_views, accessors[int(attrs["TEXCOORD_0"])]
                ).astype(np.float64)

            tangents: NDArray[np.float64] | None = None
            if "TANGENT" in attrs:
                tangents = _read_glb_accessor(
                    bin_data, buffer_views, accessors[int(attrs["TANGENT"])]
                ).astype(np.float64)

            mat_idx = prim.get("material")
            mat_name = f"{mesh_name}_mat"
            base_color = (0.72, 0.68, 0.64, 1.0)
            metallic = 0.0
            roughness = 0.5
            if isinstance(mat_idx, int) and 0 <= mat_idx < len(materials):
                mat_obj = materials[mat_idx]
                mat_name = str(mat_obj.get("name") or mat_name)
                pbr = mat_obj.get("pbrMetallicRoughness") or {}
                bcf = pbr.get("baseColorFactor")
                if isinstance(bcf, list) and len(bcf) >= 3:
                    alpha = float(bcf[3]) if len(bcf) >= 4 else 1.0
                    base_color = (float(bcf[0]), float(bcf[1]), float(bcf[2]), alpha)
                metallic = float(pbr.get("metallicFactor", metallic))
                roughness = float(pbr.get("roughnessFactor", roughness))

            part_label = mesh_name if len(primitives) == 1 else f"{mesh_name}_prim{prim_idx}"
            parts.append(
                GlbPartMesh(
                    part_name=part_label,
                    positions=pos,
                    indices=idx,
                    normals=nrm,
                    uvs=uvs,
                    tangents=tangents,
                    material_name=mat_name,
                    base_color_factor=base_color,
                    metallic_factor=metallic,
                    roughness_factor=roughness,
                )
            )
    return parts


# ---------------------------------------------------------------------------
# Manifest & Scorecard Schemas
# ---------------------------------------------------------------------------


def is_commercial_safe_spdx(spdx_license: str) -> bool:
    """Return ``True`` iff *spdx_license* is in the commercial-safe SPDX allowlist."""
    cleaned = spdx_license.strip()
    if not cleaned:
        return False
    upper = cleaned.upper()
    if "-NC" in upper or "NONCOMMERCIAL" in upper or "RESEARCH" in upper or "GPL" in upper:
        return False
    return cleaned in COMMERCIAL_SAFE_SPDX_IDS


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _mesh_surface_area(positions: NDArray[np.float64], indices: NDArray[np.int64]) -> float:
    if indices.size == 0 or positions.size == 0:
        return 0.0
    p0 = positions[indices[:, 0]]
    p1 = positions[indices[:, 1]]
    p2 = positions[indices[:, 2]]
    cross = np.cross(p1 - p0, p2 - p0)
    return float(0.5 * np.sum(np.linalg.norm(cross, axis=1)))


@dataclass(frozen=True)
class CoutureAssetManifestEntry:
    """One couture hero asset entry inside a Couture-Bench manifest."""

    asset_id: str
    category: str
    mesh_relpath: str
    mesh_sha256: str
    part_ids: tuple[str, ...]
    part_roughness_npy: dict[str, str]
    part_roughness_sha256: dict[str, str] = field(default_factory=dict)
    roughness_preview_png: str = ""
    spdx_license: str = "Apache-2.0"
    min_parts: int = 1
    require_watertight: bool = True
    mikk_t_space_verified: bool = True


@dataclass(frozen=True)
class CoutureBenchManifest:
    """Parsed Couture-Bench v1 manifest referencing real multi-part fixtures."""

    schema_version: str
    benchmark_name: str
    fixtures_root: str
    spdx_license: str
    assets: tuple[CoutureAssetManifestEntry, ...]

    @classmethod
    def from_json(cls, manifest_path: Path) -> CoutureBenchManifest:
        if not manifest_path.is_file():
            raise AssetNotFoundError(
                f"Couture-Bench manifest not found: {manifest_path}",
                agent_fix_hint="Pass --manifest benchmarks/couture_bench/manifest_v1.json.",
                details={"manifest_path": str(manifest_path)},
            )
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ContractValidationError(
                f"Invalid JSON in Couture-Bench manifest {manifest_path}: {exc}",
                agent_fix_hint="Fix JSON syntax in the Couture-Bench manifest file.",
            ) from exc

        if not isinstance(raw, dict):
            raise ContractValidationError("Couture-Bench manifest root must be a JSON object.")

        raw_entries = raw.get("assets")
        if raw_entries is None:
            raw_entries = raw.get("categories")
        if not isinstance(raw_entries, list) or not raw_entries:
            raise ContractValidationError(
                f"Couture-Bench manifest {manifest_path} must define a non-empty 'assets' list."
            )

        manifest_spdx = str(raw.get("spdx_license", "Apache-2.0"))
        fixtures_root = str(raw.get("fixtures_root", ""))
        assets: list[CoutureAssetManifestEntry] = []
        for idx, item in enumerate(raw_entries):
            if not isinstance(item, dict):
                raise ContractValidationError(f"Manifest entry[{idx}] must be a JSON object.")
            cat = str(item.get("category", "")).strip()
            asset_id = str(item.get("asset_id") or f"couture_{cat}").strip()
            part_ids = tuple(str(p) for p in (item.get("part_ids") or ()))
            raw_npy = item.get("part_roughness_npy") or {}
            raw_npy_sha = item.get("part_roughness_sha256") or {}
            assets.append(
                CoutureAssetManifestEntry(
                    asset_id=asset_id,
                    category=cat,
                    mesh_relpath=str(item.get("mesh_relpath", "")),
                    mesh_sha256=str(item.get("mesh_sha256", "")),
                    part_ids=part_ids,
                    part_roughness_npy={str(k): str(v) for k, v in raw_npy.items()},
                    part_roughness_sha256={str(k): str(v) for k, v in raw_npy_sha.items()},
                    roughness_preview_png=str(item.get("roughness_preview_png", "")),
                    spdx_license=str(item.get("spdx_license", manifest_spdx)),
                    min_parts=int(item.get("min_parts", max(1, len(part_ids)))),
                    require_watertight=bool(item.get("require_watertight", True)),
                    mikk_t_space_verified=bool(item.get("mikk_t_space_verified", True)),
                )
            )

        return cls(
            schema_version=str(raw.get("schema_version", COUTURE_BENCH_SCHEMA_VERSION)),
            benchmark_name=str(raw.get("benchmark_name", "Couture-Bench-v1")),
            fixtures_root=fixtures_root,
            spdx_license=manifest_spdx,
            assets=tuple(assets),
        )


@dataclass(frozen=True)
class CoutureGateCheckResult:
    """Result of one ``G-CHS-01 .. G-CHS-06`` hard gate check on a couture asset."""

    gate_id: str
    title: str
    passed: bool
    exit_code_on_fail: int
    metrics: dict[str, Any] = field(default_factory=dict)
    failure_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "title": self.title,
            "passed": self.passed,
            "exit_code_on_fail": self.exit_code_on_fail,
            "metrics": dict(self.metrics),
            "failure_reasons": list(self.failure_reasons),
        }


@dataclass(frozen=True)
class CoutureAssetEvalResult:
    """Aggregated 6-gate evaluation scorecard for one couture hero asset."""

    asset_id: str
    category: str
    spdx_license: str
    passed: bool
    exit_code: int
    part_count: int
    gate_results: dict[str, CoutureGateCheckResult]
    failed_gate_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "category": self.category,
            "spdx_license": self.spdx_license,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "part_count": self.part_count,
            "failed_gate_ids": list(self.failed_gate_ids),
            "gates": {gid: g.to_dict() for gid, g in self.gate_results.items()},
        }


@dataclass(frozen=True)
class CoutureBenchReport:
    """Batch Couture-Bench evaluation report across all selected assets."""

    schema_version: str
    mode: Literal["fast", "replay"]
    commercial_only: bool
    geometry_backend: str
    total_assets: int
    passed_assets: int
    passed: bool
    exit_code: int
    gate_pass_counts: dict[str, int]
    failed_gate_ids: tuple[str, ...]
    asset_results: tuple[CoutureAssetEvalResult, ...]
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "status": "ok" if self.passed else "error",
            "mode": self.mode,
            "commercial_only": self.commercial_only,
            "geometry_backend": self.geometry_backend,
            "total_assets": self.total_assets,
            "passed_assets": self.passed_assets,
            "passed": self.passed,
            "exit_code": self.exit_code,
            "gate_pass_counts": dict(self.gate_pass_counts),
            "failed_gate_ids": list(self.failed_gate_ids),
            "elapsed_sec": round(self.elapsed_sec, 4),
            "assets": [a.to_dict() for a in self.asset_results],
        }


# ---------------------------------------------------------------------------
# Gate Implementations (G-CHS-01 .. G-CHS-06)
# ---------------------------------------------------------------------------


def _resolve_fixtures_base_dir(manifest: CoutureBenchManifest, manifest_path: Path) -> Path:
    if not manifest.fixtures_root:
        return manifest_path.parent.resolve()
    cand = Path(manifest.fixtures_root)
    if cand.is_absolute():
        return cand
    rel_to_manifest = (manifest_path.parent / cand).resolve()
    if rel_to_manifest.is_dir():
        return rel_to_manifest
    return (_REPO_ROOT / cand).resolve()


def _resolve_geometry_backend(
    geometry_backend: Literal["auto", "native", "python"],
) -> Literal["native", "python"]:
    if geometry_backend == "native":
        if not has_aether_geo():
            raise BackendUnavailableError(
                "Couture-Bench requested geometry_backend='native', but aether_geo is unavailable.",
                agent_fix_hint="Run 'just build-native' on ubuntu24 or pass geometry_backend='auto'.",
            )
        return "native"
    if geometry_backend == "python":
        return "python"
    return "native" if has_aether_geo() else "python"


def _lookup_part_template(category: str, part_id: str, part_idx: int) -> CouturePartSpec:
    templates = _PART_TEMPLATES.get(category, ())
    for t in templates:
        if t.part_id == part_id:
            return t
    if templates:
        return templates[min(part_idx, len(templates) - 1)]
    return CouturePartSpec(
        part_id=part_id,
        wearable_slot=category or "custom",
        finish_class="organic_or_fabric_matte",
        coat_weight=0.0,
        roughness_base=0.5,
        metallic=0.0,
        albedo_min_linear=0.04,
        albedo_max_linear=0.84,
        min_bevel_mm=0.12,
        seam_thickness_mm=2.0,
        vertex_count=1000,
    )


def _check_mikk_tangent_continuity(part: GlbPartMesh) -> tuple[bool, float, list[str]]:
    """Verify per-part normal/tangent unit length, finiteness, and orthogonality."""
    reasons: list[str] = []
    if part.normals is None or part.normals.shape != part.positions.shape:
        reasons.append(f"Part '{part.part_name}' is missing per-vertex NORMAL attribute.")
        return False, 1.0, reasons

    if not np.all(np.isfinite(part.normals)):
        reasons.append(f"Part '{part.part_name}' contains non-finite vertex normals.")
        return False, 1.0, reasons

    n_norms = np.linalg.norm(part.normals, axis=1)
    max_norm_err = float(np.max(np.abs(n_norms - 1.0))) if n_norms.size > 0 else 1.0
    if max_norm_err > 1e-2 or float(np.min(n_norms)) < 0.9:
        reasons.append(
            f"Part '{part.part_name}' has non-unit vertex normals (max_err={max_norm_err:.4f})."
        )
        return False, max_norm_err, reasons

    if part.tangents is None:
        reasons.append(
            f"Part '{part.part_name}' is missing explicit MikkTSpace TANGENT vertex attribute (NEG-V8-03)."
        )
        return False, 1.0, reasons

    if part.tangents.shape[0] != part.positions.shape[0] or part.tangents.shape[1] < 3:
        reasons.append(f"Part '{part.part_name}' has malformed TANGENT attribute shape.")
        return False, 1.0, reasons
    if not np.all(np.isfinite(part.tangents)):
        reasons.append(f"Part '{part.part_name}' contains non-finite tangent vectors.")
        return False, 1.0, reasons
    t_xyz = part.tangents[:, :3]
    t_norms = np.linalg.norm(t_xyz, axis=1)
    ortho_err = float(np.max(np.abs(np.sum(part.normals * t_xyz, axis=1))))
    if float(np.max(np.abs(t_norms - 1.0))) > 1e-2 or ortho_err > 0.05:
        reasons.append(
            f"Part '{part.part_name}' MikkTSpace tangent-normal orthogonality violated "
            f"(ortho_err={ortho_err:.4f})."
        )
        return False, ortho_err, reasons
    if part.tangents.shape[1] >= 4:
        handedness = part.tangents[:, 3]
        if not np.all(np.isclose(np.abs(handedness), 1.0, atol=1e-2)):
            reasons.append(f"Part '{part.part_name}' TANGENT.w handedness not in {{-1, +1}}.")
            return False, 1.0, reasons
    return True, ortho_err, reasons


def _compute_part_normal_hf_energy(part: GlbPartMesh) -> float:
    """Measure real high-frequency surface normal variation on a part mesh (not roughness proxy)."""
    if part.normals is None or len(part.normals) == 0 or len(part.indices) == 0:
        return 0.0
    nrm = np.asarray(part.normals, dtype=np.float64)
    if not np.all(np.isfinite(nrm)):
        return 0.0
    n_len = np.linalg.norm(nrm, axis=1, keepdims=True)
    n_unit = nrm / np.maximum(n_len, 1e-8)
    f = np.asarray(part.indices, dtype=np.int64)
    valid = (f >= 0).all(axis=1) & (f < len(n_unit)).all(axis=1)
    if not np.any(valid):
        return 0.0
    fv = f[valid]
    d01 = np.linalg.norm(n_unit[fv[:, 1]] - n_unit[fv[:, 0]], axis=1)
    d12 = np.linalg.norm(n_unit[fv[:, 2]] - n_unit[fv[:, 1]], axis=1)
    d20 = np.linalg.norm(n_unit[fv[:, 0]] - n_unit[fv[:, 2]], axis=1)
    return float(np.sqrt(np.mean((d01 * d01 + d12 * d12 + d20 * d20) / 3.0)))


def evaluate_couture_asset(
    entry: CoutureAssetManifestEntry,
    *,
    fixtures_dir: Path,
    commercial_only: bool = True,
    geometry_backend: Literal["auto", "native", "python"] = "auto",
    verify_sha256: bool = True,
    roughness_overrides: Mapping[str, Sequence[Sequence[float]]] | None = None,
    uv_mask_overrides: Mapping[str, Sequence[Sequence[bool]]] | None = None,
    albedo_override: tuple[float, float] | None = None,
    albedo_map_overrides: Mapping[str, NDArray[np.float64]] | None = None,
    normal_map_overrides: Mapping[str, Sequence[Sequence[float]]] | None = None,
    spdx_override: str | None = None,
    mikk_t_space_override: bool | None = None,
) -> CoutureAssetEvalResult:
    """Evaluate all 6 SYN-RFC-0073 hard gates (``G-CHS-01 .. G-CHS-06``) on one couture asset."""
    resolved_backend = _resolve_geometry_backend(geometry_backend)

    # ---- Resolve and verify asset files (ExitCode 20 on missing / SHA-256 mismatch) ----
    glb_path = (fixtures_dir / entry.mesh_relpath).resolve()
    if not glb_path.is_file():
        raise AssetNotFoundError(
            f"Couture asset '{entry.asset_id}' GLB missing: {glb_path}",
            agent_fix_hint="Stage data/fixtures/couture_v1/ or update manifest mesh_relpath.",
            details={"asset_id": entry.asset_id, "mesh_path": str(glb_path)},
        )
    if verify_sha256 and entry.mesh_sha256:
        actual_sha = _sha256_file(glb_path)
        if actual_sha != entry.mesh_sha256:
            raise AssetNotFoundError(
                f"Couture asset '{entry.asset_id}' GLB SHA-256 mismatch: "
                f"expected {entry.mesh_sha256}, got {actual_sha}.",
                agent_fix_hint="Re-fetch uncorrupted fixture or refresh manifest SHA-256.",
                details={
                    "asset_id": entry.asset_id,
                    "expected_sha256": entry.mesh_sha256,
                    "actual_sha256": actual_sha,
                },
            )

    parts = read_glb_parts(glb_path)

    # Load roughness grids for each declared part (allowing explicit caller overrides)
    part_grids: dict[str, Sequence[Sequence[float]]] = {}
    for pid, npy_rel in entry.part_roughness_npy.items():
        if roughness_overrides is not None and pid in roughness_overrides:
            part_grids[pid] = roughness_overrides[pid]
            continue
        npy_path = (fixtures_dir / npy_rel).resolve()
        if not npy_path.is_file():
            raise AssetNotFoundError(
                f"Couture asset '{entry.asset_id}' roughness map missing for part '{pid}': {npy_path}",
                agent_fix_hint="Verify roughness .npy files under data/fixtures/couture_v1/roughness/.",
                details={"asset_id": entry.asset_id, "part_id": pid, "path": str(npy_path)},
            )
        if verify_sha256 and pid in entry.part_roughness_sha256:
            exp_nsha = entry.part_roughness_sha256[pid]
            if exp_nsha:
                act_nsha = _sha256_file(npy_path)
                if act_nsha != exp_nsha:
                    raise AssetNotFoundError(
                        f"Roughness .npy SHA-256 mismatch for '{entry.asset_id}/{pid}': "
                        f"expected {exp_nsha}, got {act_nsha}.",
                        agent_fix_hint="Restore fixture roughness map or refresh manifest checksum.",
                    )
        arr = np.load(npy_path, allow_pickle=False)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ContractValidationError(
                f"Roughness .npy for '{entry.asset_id}/{pid}' must be a non-empty 2D array, got {arr.shape}."
            )
        part_grids[pid] = arr.tolist()

    # Map GLB parts by name (falling back to positional index when needed)
    parts_by_name: dict[str, GlbPartMesh] = {p.part_name: p for p in parts}

    # ------------------------------------------------------------------
    # G-CHS-01: Multi-part count & manifold/watertight topology check
    # ------------------------------------------------------------------
    g1_reasons: list[str] = []
    part_topo_metrics: dict[str, dict[str, Any]] = {}
    if len(parts) < entry.min_parts:
        g1_reasons.append(f"Multi-part count {len(parts)} < required min_parts={entry.min_parts}.")
    for expected_pid in entry.part_ids:
        if expected_pid not in parts_by_name:
            g1_reasons.append(f"Expected part mesh '{expected_pid}' missing from GLB.")

    all_manifold = True
    all_watertight = True
    total_degen = 0
    total_si = 0
    for part in parts:
        if not np.all(np.isfinite(part.positions)):
            g1_reasons.append(f"Part '{part.part_name}' has non-finite vertex positions.")
            all_manifold = False
            continue
        geo = validate_mesh_geometry(
            part.positions,
            part.indices,
            require_watertight=entry.require_watertight,
            backend=resolved_backend,
        )
        all_manifold = all_manifold and geo.is_manifold
        all_watertight = all_watertight and geo.is_watertight
        total_degen += len(geo.degenerate_face_indices)
        total_si += len(geo.self_intersecting_pairs)
        part_topo_metrics[part.part_name] = {
            "num_vertices": geo.num_vertices,
            "num_faces": geo.num_faces,
            "is_manifold": geo.is_manifold,
            "is_watertight": geo.is_watertight,
            "degenerate_faces": len(geo.degenerate_face_indices),
            "self_intersections": len(geo.self_intersecting_pairs),
            "passed": geo.passed,
        }
        if not geo.passed:
            g1_reasons.extend(f"[{part.part_name}] {r}" for r in geo.failure_reasons)

    g1_res = CoutureGateCheckResult(
        gate_id="G-CHS-01",
        title="Multi-part Count & Manifold/Watertight Boundary Topology",
        passed=len(g1_reasons) == 0 and len(parts) >= entry.min_parts,
        exit_code_on_fail=int(ExitCode.CIRCUIT_BREAKER),
        metrics={
            "part_count": len(parts),
            "min_parts": entry.min_parts,
            "all_manifold": all_manifold,
            "all_watertight": all_watertight,
            "total_degenerate_faces": total_degen,
            "total_self_intersections": total_si,
            "geometry_backend": resolved_backend,
            "parts": part_topo_metrics,
        },
        failure_reasons=tuple(g1_reasons),
    )

    # ------------------------------------------------------------------
    # G-CHS-02: Microsurface roughness entropy (B=256) & 16x16 local variance
    # ------------------------------------------------------------------
    g2_reasons: list[str] = []
    g2_parts: dict[str, dict[str, Any]] = {}
    g4_hf_per_part: dict[str, float] = {}
    valid_texels_per_part: dict[str, int] = {}
    total_texels_per_part: dict[str, int] = {}
    mikk_flag = (
        entry.mikk_t_space_verified if mikk_t_space_override is None else mikk_t_space_override
    )

    eval_part_ids = entry.part_ids or tuple(p.part_name for p in parts)
    for idx, pid in enumerate(eval_part_ids):
        tmpl = _lookup_part_template(entry.category, pid, idx)
        grid = part_grids.get(pid)
        if grid is None:
            g2_reasons.append(f"Part '{pid}' is missing its 2D roughness grid.")
            continue
        uv_mask = uv_mask_overrides.get(pid) if uv_mask_overrides is not None else None
        rough_hf_energy = _compute_grid_hf_energy(grid)
        part_mesh_for_hf = parts_by_name.get(pid) or (parts[idx] if idx < len(parts) else None)
        if normal_map_overrides is not None and pid in normal_map_overrides:
            normal_hf_energy = _compute_grid_hf_energy(normal_map_overrides[pid])
        elif part_mesh_for_hf is not None:
            normal_hf_energy = _compute_part_normal_hf_energy(part_mesh_for_hf)
        else:
            normal_hf_energy = 0.0
        g4_hf_per_part[pid] = normal_hf_energy
        total_texels_per_part[pid] = len(grid) * (len(grid[0]) if len(grid) > 0 else 0)

        # Evaluate G-CHS-02 strictly on real measured roughness & normal HF energy (zero upward clamp!)
        micro = evaluate_roughness_microsurface(
            grid,
            uv_mask,
            finish_class=tmpl.finish_class,
            coat_weight=tmpl.coat_weight,
            albedo_min_linear=tmpl.albedo_min_linear,
            albedo_max_linear=tmpl.albedo_max_linear,
            tangent_normal_hf_energy=normal_hf_energy,
            mikk_t_space_verified=True,
        )
        _ = rough_hf_energy
        valid_texels_per_part[pid] = int(micro["valid_uv_texel_count"])
        entropy_bits = float(micro["roughness_shannon_entropy_bits"])
        local_var = float(micro["roughness_local_variance_16x16"])

        part_micro_ok = bool(micro["passed"])
        if tmpl.finish_class == "optical_or_polished_specular":
            # Also reject flat/constant roughness grids on specular parts
            if entropy_bits < MIN_SPECULAR_ENTROPY_BITS:
                part_micro_ok = False
                g2_reasons.append(
                    f"Part '{pid}' specular roughness entropy {entropy_bits:.4f} bits < "
                    f"{MIN_SPECULAR_ENTROPY_BITS:.2f} (flat constant roughness rejected)."
                )
            if local_var < MIN_SPECULAR_LOCAL_VARIANCE:
                part_micro_ok = False
                g2_reasons.append(
                    f"Part '{pid}' specular roughness 16x16 variance {local_var:.6f} < "
                    f"{MIN_SPECULAR_LOCAL_VARIANCE:.6f} (flat constant roughness rejected)."
                )
        elif not part_micro_ok:
            g2_reasons.append(
                f"Part '{pid}' matte microsurface gate failed "
                f"(entropy={entropy_bits:.4f} bits, local_var_16x16={local_var:.6f}, "
                f"valid_texels={valid_texels_per_part[pid]})."
            )

        g2_parts[pid] = {
            **micro,
            "gate_passed": part_micro_ok,
        }

    g2_res = CoutureGateCheckResult(
        gate_id="G-CHS-02",
        title="Microsurface Roughness Entropy (B=256) & 16x16 Local Variance",
        passed=len(g2_reasons) == 0 and len(g2_parts) >= len(eval_part_ids),
        exit_code_on_fail=int(ExitCode.CIRCUIT_BREAKER),
        metrics={
            "min_entropy_bits": (
                min(float(v["roughness_shannon_entropy_bits"]) for v in g2_parts.values())
                if g2_parts
                else 0.0
            ),
            "min_local_variance_16x16": (
                min(float(v["roughness_local_variance_16x16"]) for v in g2_parts.values())
                if g2_parts
                else 0.0
            ),
            "parts": g2_parts,
        },
        failure_reasons=tuple(g2_reasons),
    )

    # ------------------------------------------------------------------
    # G-CHS-03: Albedometer physical reflectance safe-range check
    # ------------------------------------------------------------------
    g3_reasons: list[str] = []
    g3_parts: dict[str, dict[str, Any]] = {}
    for idx, pid in enumerate(eval_part_ids):
        part_mesh = parts_by_name.get(pid) or (parts[idx] if idx < len(parts) else None)
        if albedo_override is not None:
            a_min, a_max = float(albedo_override[0]), float(albedo_override[1])
        elif albedo_map_overrides is not None and pid in albedo_map_overrides:
            tex = np.asarray(albedo_map_overrides[pid], dtype=np.float64)
            if tex.size == 0 or not np.all(np.isfinite(tex)):
                a_min, a_max = float("nan"), float("nan")
            else:
                a_min, a_max = float(np.min(tex)), float(np.max(tex))
        elif part_mesh is not None:
            rgb = part_mesh.base_color_factor[:3]
            a_min = float(min(rgb))
            a_max = float(max(rgb))
        else:
            # Missing part mesh must fail G-CHS-03 honestly (never substitute passing template defaults!)
            a_min, a_max = float("nan"), float("nan")

        finite_ok = math.isfinite(a_min) and math.isfinite(a_max)
        bounds_ok = (
            finite_ok
            and a_min >= MIN_ALBEDO_LINEAR
            and a_max <= MAX_ALBEDO_LINEAR
            and a_min <= a_max
        )
        if not bounds_ok:
            g3_reasons.append(
                f"Part '{pid}' linear albedo range [{a_min:.4f}, {a_max:.4f}] violates "
                f"Albedometer safe bounds [{MIN_ALBEDO_LINEAR:.2f}, {MAX_ALBEDO_LINEAR:.2f}]."
            )
        g3_parts[pid] = {
            "albedo_min_linear": round(a_min, 4) if math.isfinite(a_min) else None,
            "albedo_max_linear": round(a_max, 4) if math.isfinite(a_max) else None,
            "safe_bounds": [MIN_ALBEDO_LINEAR, MAX_ALBEDO_LINEAR],
            "passed": bounds_ok,
        }

    g3_res = CoutureGateCheckResult(
        gate_id="G-CHS-03",
        title="Albedometer Physical Reflectance Safe-Range",
        passed=len(g3_reasons) == 0 and len(g3_parts) > 0,
        exit_code_on_fail=int(ExitCode.CIRCUIT_BREAKER),
        metrics={"parts": g3_parts},
        failure_reasons=tuple(g3_reasons),
    )

    # ------------------------------------------------------------------
    # G-CHS-04: MikkTSpace tangent-space continuity & normal-map HF energy
    # ------------------------------------------------------------------
    g4_reasons: list[str] = []
    g4_parts: dict[str, dict[str, Any]] = {}
    if not mikk_flag:
        g4_reasons.append("MikkTSpace tangent-space contract flag is False.")
    for idx, pid in enumerate(eval_part_ids):
        tmpl = _lookup_part_template(entry.category, pid, idx)
        part_mesh = parts_by_name.get(pid) or (parts[idx] if idx < len(parts) else None)
        if part_mesh is None:
            g4_reasons.append(f"Part '{pid}' mesh missing for tangent-space verification.")
            continue
        tan_ok, ortho_err, tan_reasons = _check_mikk_tangent_continuity(part_mesh)
        g4_reasons.extend(tan_reasons)
        hf_val = g4_hf_per_part.get(pid, 0.0)
        hf_floor = (
            MIN_MATTE_TANGENT_NORMAL_HF_ENERGY
            if tmpl.finish_class == "organic_or_fabric_matte"
            else MIN_SPECULAR_HF_ENERGY
        )
        hf_ok = hf_val >= hf_floor
        if not hf_ok:
            g4_reasons.append(
                f"Part '{pid}' normal/microsurface HF energy {hf_val:.4f} < {hf_floor:.4f}."
            )
        g4_parts[pid] = {
            "mikk_t_space_verified": bool(mikk_flag and tan_ok),
            "tangent_normal_ortho_err": round(ortho_err, 6),
            "tangent_normal_hf_energy": round(hf_val, 4),
            "hf_energy_floor": hf_floor,
            "passed": bool(mikk_flag and tan_ok and hf_ok),
        }

    g4_res = CoutureGateCheckResult(
        gate_id="G-CHS-04",
        title="MikkTSpace Tangent-Space Continuity & Normal-Map HF Energy",
        passed=len(g4_reasons) == 0 and len(g4_parts) > 0,
        exit_code_on_fail=int(ExitCode.CIRCUIT_BREAKER),
        metrics={"parts": g4_parts},
        failure_reasons=tuple(g4_reasons),
    )

    # ------------------------------------------------------------------
    # G-CHS-05: Texel density variance / UV coverage consistency check
    # ------------------------------------------------------------------
    g5_reasons: list[str] = []
    g5_parts: dict[str, dict[str, Any]] = {}
    texel_densities: list[float] = []
    for idx, pid in enumerate(eval_part_ids):
        part_mesh = parts_by_name.get(pid) or (parts[idx] if idx < len(parts) else None)
        if part_mesh is None:
            g5_reasons.append(f"Part '{pid}' mesh missing for texel density calculation.")
            continue
        area_m2 = _mesh_surface_area(part_mesh.positions, part_mesh.indices)
        valid_texels = valid_texels_per_part.get(pid, 0)
        total_texels = max(total_texels_per_part.get(pid, 0), 1)
        uv_coverage = float(valid_texels) / float(total_texels)
        if area_m2 <= 1e-8:
            g5_reasons.append(f"Part '{pid}' has degenerate surface area {area_m2:.8f} m^2.")
            td = 0.0
        else:
            td = math.sqrt(float(valid_texels)) / math.sqrt(area_m2)
            texel_densities.append(td)
        if valid_texels < MIN_VALID_UV_TEXELS:
            g5_reasons.append(
                f"Part '{pid}' valid UV texels {valid_texels} < {MIN_VALID_UV_TEXELS}."
            )
        if uv_coverage < MIN_UV_COVERAGE_RATIO:
            g5_reasons.append(
                f"Part '{pid}' UV coverage {uv_coverage:.3f} < {MIN_UV_COVERAGE_RATIO:.2f}."
            )
        g5_parts[pid] = {
            "surface_area_m2": round(area_m2, 6),
            "valid_uv_texels": valid_texels,
            "uv_coverage_ratio": round(uv_coverage, 4),
            "texel_density_per_m": round(td, 3),
        }

    td_mean = float(np.mean(texel_densities)) if texel_densities else 0.0
    td_std = float(np.std(texel_densities)) if len(texel_densities) > 1 else 0.0
    td_cv = (td_std / td_mean) if td_mean > 1e-9 else 1.0
    if td_cv > MAX_TEXEL_DENSITY_CV:
        g5_reasons.append(
            f"Texel density coefficient of variation {td_cv:.4f} > max {MAX_TEXEL_DENSITY_CV:.2f}."
        )

    g5_res = CoutureGateCheckResult(
        gate_id="G-CHS-05",
        title="Texel Density Variance & UV Coverage Consistency",
        passed=len(g5_reasons) == 0 and len(g5_parts) > 0,
        exit_code_on_fail=int(ExitCode.CIRCUIT_BREAKER),
        metrics={
            "mean_texel_density_per_m": round(td_mean, 3),
            "texel_density_cv": round(td_cv, 4),
            "max_texel_density_cv": MAX_TEXEL_DENSITY_CV,
            "parts": g5_parts,
        },
        failure_reasons=tuple(g5_reasons),
    )

    # ------------------------------------------------------------------
    # G-CHS-06: Commercial SPDX license compliance check (ExitCode 10!)
    # ------------------------------------------------------------------
    effective_spdx = spdx_override if spdx_override is not None else entry.spdx_license
    g6_reasons: list[str] = []
    spdx_ok = True
    if commercial_only and not is_commercial_safe_spdx(effective_spdx):
        spdx_ok = False
        g6_reasons.append(
            f"Commercial SPDX gate (G-CHS-06) rejected non-commercial/unsupported license "
            f"{effective_spdx!r} for asset '{entry.asset_id}'."
        )
    elif not effective_spdx.strip():
        spdx_ok = False
        g6_reasons.append(f"Asset '{entry.asset_id}' has empty spdx_license.")

    g6_res = CoutureGateCheckResult(
        gate_id="G-CHS-06",
        title="Commercial SPDX License Compliance",
        passed=spdx_ok,
        exit_code_on_fail=int(ExitCode.CONTRACT_ERROR),
        metrics={
            "spdx_license": effective_spdx,
            "commercial_only": commercial_only,
            "commercial_safe": is_commercial_safe_spdx(effective_spdx),
        },
        failure_reasons=tuple(g6_reasons),
    )

    gate_results: dict[str, CoutureGateCheckResult] = {
        "G-CHS-01": g1_res,
        "G-CHS-02": g2_res,
        "G-CHS-03": g3_res,
        "G-CHS-04": g4_res,
        "G-CHS-05": g5_res,
        "G-CHS-06": g6_res,
    }
    failed_ids = tuple(gid for gid in COUTURE_BENCH_GATE_IDS if not gate_results[gid].passed)
    if not failed_ids:
        exit_code = int(ExitCode.OK)
    elif "G-CHS-06" in failed_ids:
        exit_code = int(ExitCode.CONTRACT_ERROR)
    else:
        exit_code = int(ExitCode.CIRCUIT_BREAKER)

    return CoutureAssetEvalResult(
        asset_id=entry.asset_id,
        category=entry.category,
        spdx_license=effective_spdx,
        passed=len(failed_ids) == 0,
        exit_code=exit_code,
        part_count=len(parts),
        gate_results=gate_results,
        failed_gate_ids=failed_ids,
    )


def run_couture_bench(
    manifest_path: Path,
    *,
    mode: Literal["fast", "replay"] = "replay",
    commercial_only: bool = True,
    output_dir: Path | None = None,
    geometry_backend: Literal["auto", "native", "python"] = "auto",
    verify_sha256: bool = True,
    categories: Sequence[str] | None = None,
    roughness_overrides: Mapping[str, Mapping[str, Sequence[Sequence[float]]]] | None = None,
    uv_mask_overrides: Mapping[str, Mapping[str, Sequence[Sequence[bool]]]] | None = None,
    albedo_overrides: Mapping[str, tuple[float, float]] | None = None,
    spdx_overrides: Mapping[str, str] | None = None,
    mikk_t_space_overrides: Mapping[str, bool] | None = None,
    raise_on_fail: bool = False,
) -> CoutureBenchReport:
    """Execute Couture-Bench (``G-CHS-01 .. G-CHS-06``) across a manifest of couture fixtures."""
    if mode not in ("fast", "replay"):
        raise ContractValidationError(
            f"Unsupported Couture-Bench mode {mode!r}; expected 'fast' or 'replay'.",
            agent_fix_hint="Pass --mode fast or --mode replay.",
        )
    t0 = time.monotonic()
    resolved_backend = _resolve_geometry_backend(geometry_backend)
    manifest = CoutureBenchManifest.from_json(manifest_path)
    fixtures_dir = _resolve_fixtures_base_dir(manifest, manifest_path)

    selected = list(manifest.assets)
    if categories is not None:
        cat_set = {c.strip() for c in categories if c.strip()}
        selected = [a for a in selected if a.category in cat_set]
    elif mode == "fast":
        fast_set = set(FAST_MODE_CATEGORIES)
        fast_selected = [a for a in selected if a.category in fast_set]
        selected = fast_selected or selected[:3]

    if not selected:
        raise ContractValidationError(
            "Couture-Bench selected 0 assets to evaluate.",
            agent_fix_hint="Check --manifest and category filters.",
        )

    asset_results: list[CoutureAssetEvalResult] = []
    for entry in selected:
        r_ovr = (
            roughness_overrides.get(entry.category) or roughness_overrides.get(entry.asset_id)
            if roughness_overrides is not None
            else None
        )
        u_ovr = (
            uv_mask_overrides.get(entry.category) or uv_mask_overrides.get(entry.asset_id)
            if uv_mask_overrides is not None
            else None
        )
        a_ovr = (
            albedo_overrides.get(entry.category) or albedo_overrides.get(entry.asset_id)
            if albedo_overrides is not None
            else None
        )
        s_ovr = (
            spdx_overrides.get(entry.category)
            if spdx_overrides is not None and entry.category in spdx_overrides
            else (
                spdx_overrides.get(entry.asset_id)
                if spdx_overrides is not None and entry.asset_id in spdx_overrides
                else None
            )
        )
        m_ovr = (
            mikk_t_space_overrides.get(entry.category)
            if mikk_t_space_overrides is not None and entry.category in mikk_t_space_overrides
            else (
                mikk_t_space_overrides.get(entry.asset_id)
                if mikk_t_space_overrides is not None and entry.asset_id in mikk_t_space_overrides
                else None
            )
        )
        res = evaluate_couture_asset(
            entry,
            fixtures_dir=fixtures_dir,
            commercial_only=commercial_only,
            geometry_backend=resolved_backend,
            verify_sha256=verify_sha256,
            roughness_overrides=r_ovr,
            uv_mask_overrides=u_ovr,
            albedo_override=a_ovr,
            spdx_override=s_ovr,
            mikk_t_space_override=m_ovr,
        )
        asset_results.append(res)

    gate_pass_counts = {
        gid: sum(1 for r in asset_results if r.gate_results[gid].passed)
        for gid in COUTURE_BENCH_GATE_IDS
    }
    failed_gate_ids = tuple(
        gid for gid in COUTURE_BENCH_GATE_IDS if gate_pass_counts[gid] < len(asset_results)
    )
    all_passed = len(failed_gate_ids) == 0
    if all_passed:
        exit_code = int(ExitCode.OK)
    elif "G-CHS-06" in failed_gate_ids:
        exit_code = int(ExitCode.CONTRACT_ERROR)
    else:
        exit_code = int(ExitCode.CIRCUIT_BREAKER)

    report = CoutureBenchReport(
        schema_version=COUTURE_BENCH_SCHEMA_VERSION,
        mode=mode,
        commercial_only=commercial_only,
        geometry_backend=resolved_backend,
        total_assets=len(asset_results),
        passed_assets=sum(1 for r in asset_results if r.passed),
        passed=all_passed,
        exit_code=exit_code,
        gate_pass_counts=gate_pass_counts,
        failed_gate_ids=failed_gate_ids,
        asset_results=tuple(asset_results),
        elapsed_sec=time.monotonic() - t0,
    )

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        scorecard_path = out_p / "couture_bench_scorecard.json"
        scorecard_path.write_text(
            json.dumps(report.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )

    if raise_on_fail and not report.passed:
        if exit_code == int(ExitCode.CONTRACT_ERROR):
            raise ContractValidationError(
                f"Couture-Bench G-CHS-06 commercial SPDX license compliance failed: {failed_gate_ids}",
                agent_fix_hint="Replace NC/restricted assets with commercial-safe SPDX assets.",
                details=report.to_dict(),
            )
        raise QualityGateError(
            f"Couture-Bench hard quality gate(s) failed: {', '.join(failed_gate_ids)}",
            agent_fix_hint="Inspect couture_bench_scorecard.json for failing part metrics.",
            details=report.to_dict(),
        )

    return report


# Thin re-exports of Tier-1 couture optics metrics (SYN-RFC-0076 / PR-EV02)
from synapse.metrics.couture_optics import (  # noqa: E402, F401
    compute_anisotropy_direction_consistency,
    compute_transmission_dispersion_energy_err,
)
