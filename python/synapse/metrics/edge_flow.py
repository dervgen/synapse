"""PLAN-0141 PR-141-05: C++20-backed quad edge-flow & surface reconstruction metric wrappers.

Zero imperative Python loops (R-PY-01 / NEG-141-04): all geometry, BVH sampling,
Chamfer, HD95, F-Score, and 4-RoSy edge-flow computations delegate to compiled
`aether_geo` and `aether_metrics` C++20 extensions.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError


def _require_aether_geo() -> Any:
    try:
        return importlib.import_module("aether_geo")
    except ImportError as exc:
        raise BackendUnavailableError(
            f"Compiled C++20 aether_geo extension is required for edge-flow metrics: {exc}",
            agent_fix_hint="Build //python:aether_geo in dervgen/aether and add to PYTHONPATH.",
        ) from exc


def _require_aether_metrics() -> Any:
    try:
        return importlib.import_module("aether_metrics")
    except ImportError as exc:
        raise BackendUnavailableError(
            f"Compiled C++20 aether_metrics extension is required for surface metrics: {exc}",
            agent_fix_hint="Build //python:aether_metrics in dervgen/aether and add to PYTHONPATH.",
        ) from exc


def _coerce_mesh_input(mesh_or_bytes: str | Path | bytes) -> str | bytes:
    return str(mesh_or_bytes) if isinstance(mesh_or_bytes, Path) else mesh_or_bytes


def compute_edge_flow_cosine(
    pred_mesh_or_bytes: str | Path | bytes,
    gt_mesh_or_bytes: str | Path | bytes,
) -> float:
    """Compute bidirectional 4-RoSy quad edge-flow cosine similarity in [0, 1] via C++ aether_geo."""
    ag = _require_aether_geo()
    return float(
        ag.compute_edge_flow_cosine(
            _coerce_mesh_input(pred_mesh_or_bytes),
            _coerce_mesh_input(gt_mesh_or_bytes),
        )
    )


def evaluate_quad_flow_metrics(
    pred_mesh_or_bytes: str | Path | bytes,
    gt_mesh_or_bytes: str | Path | bytes | None = None,
    *,
    guides_json: str = "{}",
    quad_ratio_min: float = 0.80,
    edge_flow_cosine_min: float = 0.72,
) -> dict[str, Any]:
    """Evaluate Stage 2 quad topology & 4-RoSy edge-flow quality gates (G141-04).

    When ``gt_mesh_or_bytes`` is None, ``edge_flow_cosine`` is strictly ``None`` (R-GOV-03).
    """
    ag = _require_aether_geo()
    pred_arg = _coerce_mesh_input(pred_mesh_or_bytes)
    diag = dict(ag.analyze_edge_flow(pred_arg, guides_json))
    cos_val: float | None = (
        float(ag.compute_edge_flow_cosine(pred_arg, _coerce_mesh_input(gt_mesh_or_bytes)))
        if gt_mesh_or_bytes is not None
        else None
    )

    quad_ratio = float(diag.get("quad_ratio", 0.0))
    violations = list(diag.get("violation_codes", []))
    failure_codes: list[str] = []
    if quad_ratio < quad_ratio_min:
        failure_codes.append("FAIL_QUAD_RATIO_BELOW_GATE")
    if cos_val is not None and cos_val < edge_flow_cosine_min:
        failure_codes.append("FAIL_EDGE_FLOW_COSINE_BELOW_GATE")
    if int(diag.get("spiral_ring_count", 0)) > 0:
        failure_codes.append("FAIL_SPIRAL_RING_DETECTED")
    if int(diag.get("poles_in_avoidance_zones", 0)) > 0:
        failure_codes.append("FAIL_POLE_IN_AVOIDANCE_ZONE")

    return {
        "total_faces": int(diag.get("total_faces", 0)),
        "quad_faces": int(diag.get("quad_faces", 0)),
        "quad_ratio": quad_ratio,
        "edge_flow_cosine": cos_val,
        "flow_alignment_score": float(diag.get("flow_alignment_score", 0.0)),
        "x_symmetry_score": float(diag.get("x_symmetry_score", 0.0)),
        "valence3_poles": int(diag.get("valence3_poles", 0)),
        "valence5_plus_poles": int(diag.get("valence5_plus_poles", 0)),
        "poles_in_avoidance_zones": int(diag.get("poles_in_avoidance_zones", 0)),
        "spiral_ring_count": int(diag.get("spiral_ring_count", 0)),
        "violation_codes": violations,
        "passed": len(failure_codes) == 0,
        "failure_codes": failure_codes,
    }


def compute_surface_reconstruction_metrics(
    pred_vertices: np.ndarray,
    pred_faces: np.ndarray,
    gt_vertices: np.ndarray,
    gt_faces: np.ndarray,
    *,
    num_samples: int = 10000,
    tau: float = 0.01,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute Stage 1 surface CD-L2, HD95, and F-Score@tau strictly via C++ aether_metrics."""
    am = _require_aether_metrics()
    pv = np.ascontiguousarray(pred_vertices, dtype=np.float32)
    pf = np.ascontiguousarray(pred_faces, dtype=np.int32)
    gv = np.ascontiguousarray(gt_vertices, dtype=np.float32)
    gf = np.ascontiguousarray(gt_faces, dtype=np.int32)

    pred_sample = am.sample_mesh_surface_area_weighted(
        pv, pf.reshape(-1).tolist(), int(num_samples), int(seed)
    )
    gt_sample = am.sample_mesh_surface_area_weighted(
        gv, gf.reshape(-1).tolist(), int(num_samples), int(seed)
    )
    pred_pts = np.ascontiguousarray(
        pred_sample["points"] if isinstance(pred_sample, dict) else pred_sample,
        dtype=np.float32,
    )
    gt_pts = np.ascontiguousarray(
        gt_sample["points"] if isinstance(gt_sample, dict) else gt_sample,
        dtype=np.float32,
    )

    gt_span = gt_pts.max(axis=0) - gt_pts.min(axis=0)
    bbox_diag = float(np.linalg.norm(gt_span))
    scale = max(bbox_diag, 1e-6)

    ch_res = am.compute_chamfer_hausdorff(pred_pts, gt_pts)
    cd_raw = float(ch_res["chamfer_distance"])
    hd95_raw = float(ch_res["hausdorff95"])
    f_res = am.compute_f_score_at_tau(pred_pts, gt_pts, float(tau) * scale)
    f_score = float(f_res["f_score"]) if isinstance(f_res, dict) else float(f_res)

    return {
        "cd_l2_raw": cd_raw,
        "cd_l2_norm": cd_raw / scale,
        "hd95_raw": hd95_raw,
        "hd95_norm": hd95_raw / scale,
        "f_score_at_tau": f_score,
        "tau_ratio": float(tau),
        "bbox_diagonal": bbox_diag,
        "num_samples": int(num_samples),
        "metrics_backend": "aether_metrics_cpp20",
    }
