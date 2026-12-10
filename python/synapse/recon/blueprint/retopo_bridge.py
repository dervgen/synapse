# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Dual-track Guided QuadriFlow retopology bridge (SYN-RFC-0077 PR-BP04/BP05).

Strictly enforces ``NEG-BP04`` / ``NEG-100-08``:
- When ``strict_native=True`` (production track), writes ``guides.v1.json`` and delegates
  to :meth:`~synapse.bridge.aether_geo_worker_client.AetherGeoWorkerClient.quadriflow`.
  If the upstream C++20 worker binary is unavailable or returns a stub exit code, fails
  closed with ``NotImplementedStageError`` (exit code ``50``) — NEVER silently returns a
  triangle soup pretending guided retopology succeeded.
- When ``strict_native=False`` (CPU/CI reference oracle track), executes the Python
  :func:`~synapse.recon.geometry.remesh.quad_remesh` oracle and computes crease snap &
  edge-flow alignment diagnostics against the 3D ``TopologyGuideBundleV1``.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient
from synapse.recon.blueprint.schema import TopologyGuideBundleV1
from synapse.recon.geometry.remesh import quad_remesh


@dataclass(frozen=True)
class GuidedRetopoResult:
    """Output mesh and alignment metrics from guided quad retopology."""

    backend: str  # "aether_geo_worker" | "python_oracle"
    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3|4) int32
    uvs: np.ndarray | None
    crease_snap_distance_mm: float
    edge_flow_alignment_deg: float
    guide_curve_count: int

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "vertex_count": len(self.vertices),
            "face_count": len(self.faces),
            "poly_arity": int(self.faces.shape[1]) if self.faces.ndim == 2 else 0,
            "crease_snap_distance_mm": round(self.crease_snap_distance_mm, 5),
            "edge_flow_alignment_deg": round(self.edge_flow_alignment_deg, 4),
            "guide_curve_count": self.guide_curve_count,
        }


def compute_guide_mesh_alignment(
    vertices: np.ndarray,
    faces: np.ndarray,
    bundle: TopologyGuideBundleV1,
) -> tuple[float, float]:
    """Compute ``(crease_snap_distance_mm, edge_flow_alignment_deg)`` against ``bundle``."""
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0 or not bundle.curves:
        return 0.0, 0.0

    # Build unique mesh edge midpoints and unit edge tangents
    arity = int(f.shape[1])
    edge_set: set[tuple[int, int]] = set()
    for poly in f:
        for i in range(arity):
            a = int(poly[i])
            b = int(poly[(i + 1) % arity])
            if a != b:
                edge_set.add((a, b) if a < b else (b, a))
    if not edge_set:
        return 0.0, 0.0

    edges_arr = np.asarray(list(edge_set), dtype=np.int64)
    p0 = v[edges_arr[:, 0]]
    p1 = v[edges_arr[:, 1]]
    mids = 0.5 * (p0 + p1)
    dirs = p1 - p0
    lens = np.linalg.norm(dirs, axis=1, keepdims=True)
    lens[lens < 1e-12] = 1.0
    unit_dirs = dirs / lens

    snap_dists_mm: list[float] = []
    align_angles_deg: list[float] = []

    for curve in bundle.curves:
        pts = np.asarray(curve.points_xyz, dtype=np.float64)
        if len(pts) < 2:
            continue
        seg_mids = 0.5 * (pts[:-1] + pts[1:])
        seg_vecs = pts[1:] - pts[:-1]
        seg_lens = np.linalg.norm(seg_vecs, axis=1)
        for sm, sv, sl in zip(seg_mids, seg_vecs, seg_lens, strict=True):
            if sl < 1e-9:
                continue
            tang = sv / sl
            d2 = np.sum((mids - sm) ** 2, axis=1)
            nearest = int(np.argmin(d2))
            dist_mm = math.sqrt(float(d2[nearest])) * 1000.0
            cos_val = min(1.0, abs(float(np.dot(unit_dirs[nearest], tang))))
            # Quad cross-field alignment folds modulo 90 degrees (min(theta, 90 - theta))
            angle_deg = math.degrees(math.acos(cos_val))
            fold_deg = min(angle_deg, abs(90.0 - angle_deg))
            if curve.channel == "sharp_crease":
                snap_dists_mm.append(dist_mm)
            align_angles_deg.append(fold_deg)

    mean_snap = float(np.mean(snap_dists_mm)) if snap_dists_mm else 0.0
    mean_ang = float(np.mean(align_angles_deg)) if align_angles_deg else 0.0
    return mean_snap, mean_ang


def retopologize_with_guides(
    vertices: np.ndarray,
    faces: np.ndarray,
    bundle: TopologyGuideBundleV1,
    *,
    target_faces: int = 1500,
    strict_native: bool = True,
    worker_client: AetherGeoWorkerClient | None = None,
) -> GuidedRetopoResult:
    """Invoke Guided QuadriFlow via ``@aether//geo`` (fail-closed) or Python reference oracle."""
    if strict_native:
        client = worker_client or AetherGeoWorkerClient()
        with tempfile.TemporaryDirectory(prefix="synapse_guides_") as tmpdir:
            gpath = Path(tmpdir) / f"{bundle.part_id}_guides.v1.json"
            gpath.write_text(json.dumps(bundle.model_dump(), indent=2), encoding="utf-8")
            fmesh = client.quadriflow(
                vertices,
                faces,
                target_faces=target_faces,
                guide_curves_path=gpath,
                symmetry_axis=bundle.symmetry_axis,
            )
        snap_mm, align_deg = compute_guide_mesh_alignment(fmesh.vertices, fmesh.faces, bundle)
        return GuidedRetopoResult(
            backend="aether_geo_worker",
            vertices=fmesh.vertices,
            faces=fmesh.faces,
            uvs=fmesh.uvs,
            crease_snap_distance_mm=snap_mm,
            edge_flow_alignment_deg=align_deg,
            guide_curve_count=len(bundle.curves),
        )

    out_v, out_f, out_uvs = quad_remesh(
        vertices,
        faces,
        target_faces=target_faces,
        strict_native=False,
    )
    snap_mm, align_deg = compute_guide_mesh_alignment(out_v, out_f, bundle)
    return GuidedRetopoResult(
        backend="python_oracle",
        vertices=out_v,
        faces=out_f,
        uvs=out_uvs,
        crease_snap_distance_mm=snap_mm,
        edge_flow_alignment_deg=align_deg,
        guide_curve_count=len(bundle.curves),
    )


__all__ = [
    "GuidedRetopoResult",
    "compute_guide_mesh_alignment",
    "retopologize_with_guides",
]
