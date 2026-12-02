"""Native @aether//geo & @aether//io post-processing bridge for dervgen_serving (RFC 0099).

Strictly adheres to INV-099-08 / R-PY-01:
- All heavy mesh topology ops (remesh_quad_dominant, repair_manifold_for_print,
  compute_topology_stats) and 5-format exports (.glb/.fbx/.obj/.stl/.usdz) are
  delegated directly to the compiled C++20 aether_geo cp312 extension.
- Never implements Python per-vertex fallback loops; fails closed if aether_geo is missing.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving.studio_adapters import validate_finite_mesh

SUPPORTED_EXPORT_FORMATS: tuple[str, ...] = ("glb", "fbx", "obj", "stl", "usdz")


class NativeGeometryBackendUnavailableError(RuntimeError):
    """Raised when the compiled C++20 aether_geo extension is unavailable (INV-099-08)."""

    error_code: str = "ERR_AETHER_GEO_UNAVAILABLE"


@dataclass(frozen=True)
class PostProcessConfig:
    """Configuration for Studio mesh post-processing and multi-format export."""

    target_quads: int = 15000
    feature_angle_deg: float = 35.0
    repair_for_print: bool = True
    weld_epsilon_mm: float = 0.01
    export_formats: tuple[str, ...] = ("glb",)


def _load_aether_geo(backend: Any | None = None) -> Any:
    if backend is not None:
        return backend
    try:
        return importlib.import_module("aether_geo")
    except ImportError as exc:
        raise NativeGeometryBackendUnavailableError(
            "aether_geo cp312 native extension is required for RFC 0099 geometry post-processing "
            "(INV-099-08 / R-PY-01; pure-Python mesh loops are forbidden)"
        ) from exc


def postprocess_and_export_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_dir: Path,
    stem: str,
    *,
    config: PostProcessConfig | None = None,
    backend: Any | None = None,
) -> dict[str, Any]:
    """Run native @aether//geo remesh + manifold repair + multi-format export."""
    cfg = config or PostProcessConfig()
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int32)
    validate_finite_mesh(verts, tris)

    for fmt in cfg.export_formats:
        if fmt.lower() not in SUPPORTED_EXPORT_FORMATS:
            raise ValueError(f"Unsupported export format: {fmt!r}")

    geo = _load_aether_geo(backend)
    output_dir.mkdir(parents=True, exist_ok=True)

    cur_v, cur_f = verts, tris
    repaired_stats: dict[str, Any] = {}
    if cfg.repair_for_print:
        rep = geo.repair_manifold_for_print(cur_v, cur_f, weld_epsilon_mm=cfg.weld_epsilon_mm)
        cur_v = np.asarray(rep["vertices"], dtype=np.float32)
        cur_f = np.asarray(rep["faces"], dtype=np.int32)
        repaired_stats = {
            "is_manifold": bool(rep["is_manifold"]),
            "is_watertight": bool(rep["is_watertight"]),
            "non_manifold_edges": int(rep["non_manifold_edges"]),
        }

    remeshed = geo.remesh_quad_dominant(
        cur_v,
        cur_f,
        target_quads=cfg.target_quads,
        feature_angle_deg=cfg.feature_angle_deg,
    )
    out_v = np.asarray(remeshed["vertices"], dtype=np.float32)
    out_f = np.asarray(remeshed["faces"], dtype=np.int32)
    stats = geo.compute_topology_stats(out_v, out_f)

    exported: dict[str, str] = {}
    for fmt in cfg.export_formats:
        ext = fmt.lower()
        dest = output_dir / f"{stem}.{ext}"
        geo.export_mesh_multi_format(
            str(dest),
            out_v,
            out_f,
            require_watertight_stl=(ext == "stl" and cfg.repair_for_print),
        )
        exported[ext] = str(dest)

    return {
        "exported_files": exported,
        "quad_ratio": float(remeshed.get("quad_ratio", 0.0)),
        "total_polygons": int(remeshed.get("total_polygons", len(out_f))),
        "repair": repaired_stats,
        "topology_stats": dict(stats),
    }
