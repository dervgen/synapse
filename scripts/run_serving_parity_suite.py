#!/usr/bin/env python3
"""Offline-library vs loopback HTTP ``dervgen-serving`` parity & CUDA VRAM LRU stress suite.

Implements PLAN-M91 PR-M91-03:
- Offline in-process library inference vs loopback HTTP ``dervgen-serving`` numerical parity
  across all 5 required service families:
  1. ``sam2``: foreground mask IoU >= 0.995
  2. ``dinov2_embed``: L2-normalized embedding cosine similarity >= 0.9999
  3. ``trellis2_4b`` (route ``/v1/trellis2``): exported mesh Chamfer distance <= 0.5 mm
     (0.0005 m) and vertex-count relative delta <= 1%
  4. ``diffusion_renderer`` / ``open_delight``: 4D ``albedo`` / ``normal`` / ``depth``
     PSNR >= 42.0 dB
  5. ``gvhmr_motion`` / ``wham_comm``: world-space root trajectory & joint rotation
     error < 1e-3 rad
- Real CUDA VRAM LRU eviction & zero-leak stress test (``run_cuda_vram_lru_stress``):
  rotates 4+ heavy models across ``--vram-cycles`` (default 3) via loopback HTTP,
  asserting real ``VRAMBudgetManager`` evictions + ``torch.cuda.empty_cache()``,
  zero ``CUDA OutOfMemoryError``, and resident ``torch.cuda.memory_allocated()`` drift
  < 128 MiB.
- Strict fail-closed behavior in ``--mode real-gpu``: exits with code ``30``
  (``ExitCode.BACKEND_UNAVAILABLE``) and structured ``agent_fix_hint`` whenever CUDA or
  real upstream serving weights/packages are unavailable. Never substitutes synthetic
  parity scores for real GPU execution.
- Explicit ``--mode dry-run`` contract & wiring verification mode (clearly tagged
  ``"mode": "dry-run"`` and ``"real_gpu_verified": false``) exercising loopback HTTP
  server startup/health/schema, all 5 parity evaluators, and ``VRAMBudgetManager``
  multi-cycle eviction math on CPU.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import http.client
import importlib
import importlib.util
import json
import math
import socket
import sys
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from dervgen_serving.schemas import decode_ndarray, encode_ndarray
from dervgen_serving.server import ServingEngine, ServingHTTPServer
from dervgen_serving.studio_adapters import ReconModelRunnerRegistry
from dervgen_serving.vram_manager import VRAMBudgetManager, resolve_gpu_budget_profile
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    QualityGateError,
    SynapseError,
)

# ---------------------------------------------------------------------------
# Normative PR-M91-03 parity & VRAM leak thresholds
# ---------------------------------------------------------------------------

SAM2_MIN_IOU: float = 0.995
DINOV2_MIN_COSINE: float = 0.9999
TRELLIS2_MAX_CHAMFER_M: float = 0.0005  # 0.5 mm
TRELLIS2_MAX_CHAMFER_MM: float = 0.5
TRELLIS2_MAX_VERTEX_REL_DELTA: float = 0.01  # 1%
DIFFUSION_RENDERER_MIN_PSNR_DB: float = 42.0
MOTION_MAX_ERROR_RAD: float = 1e-3  # strict < 1e-3 rad
VRAM_MAX_DRIFT_MIB: float = 128.0  # strict < 128 MiB
REQUIRED_AOV_CHANNELS: tuple[str, ...] = ("albedo", "normal", "depth")
_EXACT_MATCH_PSNR_DB: float = 120.0


@dataclass(frozen=True)
class ParityServiceSpec:
    """Declarative parity contract for one serving family."""

    family_id: str
    http_service: str
    alternate_http_services: tuple[str, ...]
    metric_summary: str
    thresholds: dict[str, float]
    estimated_vram_gb: float
    supports_offload: bool = True


PARITY_SERVICE_SPECS: tuple[ParityServiceSpec, ...] = (
    ParityServiceSpec(
        family_id="sam2",
        http_service="sam2",
        alternate_http_services=(),
        metric_summary="foreground mask IoU >= 0.995",
        thresholds={"min_iou": SAM2_MIN_IOU},
        estimated_vram_gb=12.0,
        supports_offload=True,
    ),
    ParityServiceSpec(
        family_id="dinov2_embed",
        http_service="dinov2_embed",
        alternate_http_services=(),
        metric_summary="L2-normalized embedding cosine similarity >= 0.9999",
        thresholds={"min_cosine_similarity": DINOV2_MIN_COSINE},
        estimated_vram_gb=3.0,
        supports_offload=True,
    ),
    ParityServiceSpec(
        family_id="trellis2_4b",
        http_service="trellis2",
        alternate_http_services=(),
        metric_summary="Chamfer distance <= 0.5 mm (0.0005 m) and vertex count delta <= 1%",
        thresholds={
            "max_chamfer_m": TRELLIS2_MAX_CHAMFER_M,
            "max_chamfer_mm": TRELLIS2_MAX_CHAMFER_MM,
            "max_vertex_rel_delta": TRELLIS2_MAX_VERTEX_REL_DELTA,
        },
        estimated_vram_gb=18.0,
        supports_offload=False,
    ),
    ParityServiceSpec(
        family_id="diffusion_renderer",
        http_service="diffusion_renderer",
        alternate_http_services=("open_delight", "delight_open"),
        metric_summary="4D albedo/normal/depth PSNR >= 42.0 dB",
        thresholds={"min_psnr_db": DIFFUSION_RENDERER_MIN_PSNR_DB},
        estimated_vram_gb=14.0,
        supports_offload=True,
    ),
    ParityServiceSpec(
        family_id="gvhmr_motion",
        http_service="gvhmr_motion",
        alternate_http_services=("wham_comm",),
        metric_summary="world-space root trajectory & joint rotation error < 1e-3 rad",
        thresholds={"max_error_rad": MOTION_MAX_ERROR_RAD},
        estimated_vram_gb=10.0,
        supports_offload=True,
    ),
)

PARITY_SPEC_BY_ID: dict[str, ParityServiceSpec] = {
    spec.family_id: spec for spec in PARITY_SERVICE_SPECS
}


# ---------------------------------------------------------------------------
# Pure-math parity & VRAM leak evaluators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MaskParityResult:
    """Result of SAM2 foreground mask IoU parity evaluation."""

    iou: float
    threshold: float
    passed: bool
    intersection: int
    union: int
    shape_match: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EmbeddingParityResult:
    """Result of DINOv2 L2-normalized cosine similarity parity evaluation."""

    cosine_similarity: float
    threshold: float
    passed: bool
    l2_diff: float
    ref_norm: float
    http_norm: float
    shape_match: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MeshParityResult:
    """Result of TRELLIS.2 mesh Chamfer distance & vertex-count parity evaluation."""

    chamfer_distance_m: float
    chamfer_distance_mm: float
    max_chamfer_m: float
    vertex_count_ref: int
    vertex_count_http: int
    vertex_count_rel_delta: float
    max_vertex_rel_delta: float
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AovParityResult:
    """Result of DiffusionRenderer / OpenDelight 4D AOV PSNR parity evaluation."""

    per_aov_psnr_db: dict[str, float]
    min_psnr_db_observed: float
    threshold_db: float
    passed: bool
    missing_aovs: list[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MotionParityResult:
    """Result of GVHMR / WHAM world-space root trajectory & joint rotation parity evaluation."""

    max_root_trajectory_error: float
    mean_root_trajectory_error: float
    max_joint_rotation_error_rad: float
    mean_joint_rotation_error_rad: float
    combined_max_error: float
    threshold_rad: float
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VramLeakEvaluation:
    """Result of multi-cycle CUDA VRAM LRU eviction & drift evaluation."""

    baseline_allocated_mib: float
    final_allocated_mib: float
    drift_mib: float
    signed_drift_mib: float
    max_drift_mib: float
    eviction_count: int
    empty_cache_calls: int
    cycles_completed: int
    min_cycles: int
    oom_errors: int
    passed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _binarize_mask(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.dtype == np.bool_:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        return np.asarray(arr > 0.5, dtype=np.bool_)
    return np.asarray(arr != 0, dtype=np.bool_)


def compute_mask_iou(
    ref_mask: np.ndarray,
    http_mask: np.ndarray,
    *,
    min_iou: float = SAM2_MIN_IOU,
) -> MaskParityResult:
    """Compute foreground mask IoU parity (pass iff ``iou >= min_iou``)."""
    ref_arr = np.asarray(ref_mask)
    http_arr = np.asarray(http_mask)
    if ref_arr.size == 0 or http_arr.size == 0:
        return MaskParityResult(
            iou=0.0,
            threshold=min_iou,
            passed=False,
            intersection=0,
            union=0,
            shape_match=ref_arr.shape == http_arr.shape,
            reason="Empty mask array.",
        )
    if ref_arr.shape != http_arr.shape:
        return MaskParityResult(
            iou=0.0,
            threshold=min_iou,
            passed=False,
            intersection=0,
            union=0,
            shape_match=False,
            reason=f"Mask shape mismatch: ref={ref_arr.shape} vs http={http_arr.shape}.",
        )
    if (np.issubdtype(ref_arr.dtype, np.floating) and not bool(np.all(np.isfinite(ref_arr)))) or (
        np.issubdtype(http_arr.dtype, np.floating) and not bool(np.all(np.isfinite(http_arr)))
    ):
        return MaskParityResult(
            iou=0.0,
            threshold=min_iou,
            passed=False,
            intersection=0,
            union=0,
            shape_match=True,
            reason="Mask contains non-finite values.",
        )

    a = _binarize_mask(ref_arr)
    b = _binarize_mask(http_arr)
    intersection = int(np.count_nonzero(np.logical_and(a, b)))
    union = int(np.count_nonzero(np.logical_or(a, b)))
    if union == 0:
        return MaskParityResult(
            iou=0.0,
            threshold=min_iou,
            passed=False,
            intersection=0,
            union=0,
            shape_match=True,
            reason="Degenerate empty foreground mask (union == 0).",
        )
    iou = float(intersection) / float(union)
    passed = bool(math.isfinite(iou) and iou >= min_iou)
    reason = "" if passed else f"Mask IoU {iou:.6f} < threshold {min_iou:.6f}."
    return MaskParityResult(
        iou=iou,
        threshold=min_iou,
        passed=passed,
        intersection=intersection,
        union=union,
        shape_match=True,
        reason=reason,
    )


def compute_cosine_similarity(
    ref_embedding: np.ndarray,
    http_embedding: np.ndarray,
    *,
    min_cosine: float = DINOV2_MIN_COSINE,
) -> EmbeddingParityResult:
    """Compute L2-normalized embedding cosine similarity (pass iff ``cos >= min_cosine``)."""
    ref = np.asarray(ref_embedding, dtype=np.float64).reshape(-1)
    http = np.asarray(http_embedding, dtype=np.float64).reshape(-1)
    if ref.size == 0 or http.size == 0:
        return EmbeddingParityResult(
            cosine_similarity=0.0,
            threshold=min_cosine,
            passed=False,
            l2_diff=float("inf"),
            ref_norm=0.0,
            http_norm=0.0,
            shape_match=ref.shape == http.shape,
            reason="Empty embedding vector.",
        )
    if ref.shape != http.shape:
        return EmbeddingParityResult(
            cosine_similarity=0.0,
            threshold=min_cosine,
            passed=False,
            l2_diff=float("inf"),
            ref_norm=0.0,
            http_norm=0.0,
            shape_match=False,
            reason=f"Embedding shape mismatch: ref={ref.shape} vs http={http.shape}.",
        )
    if not bool(np.all(np.isfinite(ref))) or not bool(np.all(np.isfinite(http))):
        return EmbeddingParityResult(
            cosine_similarity=0.0,
            threshold=min_cosine,
            passed=False,
            l2_diff=float("inf"),
            ref_norm=0.0,
            http_norm=0.0,
            shape_match=True,
            reason="Embedding contains NaN or Inf values.",
        )
    ref_norm = float(np.linalg.norm(ref))
    http_norm = float(np.linalg.norm(http))
    if ref_norm <= 1e-12 or http_norm <= 1e-12:
        return EmbeddingParityResult(
            cosine_similarity=0.0,
            threshold=min_cosine,
            passed=False,
            l2_diff=float("inf"),
            ref_norm=ref_norm,
            http_norm=http_norm,
            shape_match=True,
            reason="Zero-norm degenerate embedding vector.",
        )
    ref_u = ref / ref_norm
    http_u = http / http_norm
    cos = float(np.clip(np.dot(ref_u, http_u), -1.0, 1.0))
    l2_diff = float(np.linalg.norm(ref_u - http_u))
    passed = bool(math.isfinite(cos) and cos >= min_cosine)
    reason = "" if passed else f"Cosine similarity {cos:.7f} < threshold {min_cosine:.7f}."
    return EmbeddingParityResult(
        cosine_similarity=cos,
        threshold=min_cosine,
        passed=passed,
        l2_diff=l2_diff,
        ref_norm=ref_norm,
        http_norm=http_norm,
        shape_match=True,
        reason=reason,
    )


def _nearest_neighbor_distances(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
    *,
    chunk_size: int = 512,
) -> np.ndarray:
    """Compute exact L2 distance from each point in ``src_pts`` to nearest in ``dst_pts``."""
    try:
        spatial = importlib.import_module("scipy.spatial")
        tree = spatial.cKDTree(dst_pts)
        dists, _idx = tree.query(src_pts, k=1)
        return np.asarray(dists, dtype=np.float64)
    except ImportError:
        pass

    n_src = src_pts.shape[0]
    out = np.empty(n_src, dtype=np.float64)
    dst_sq = np.sum(dst_pts * dst_pts, axis=1)[None, :]  # (1, M)
    for start in range(0, n_src, chunk_size):
        end = min(start + chunk_size, n_src)
        chunk = src_pts[start:end]
        src_sq = np.sum(chunk * chunk, axis=1, keepdims=True)
        d2 = np.maximum(0.0, src_sq + dst_sq - 2.0 * (chunk @ dst_pts.T))
        out[start:end] = np.sqrt(np.min(d2, axis=1))
    return out


def compute_mesh_parity_metrics(
    ref_vertices: np.ndarray,
    http_vertices: np.ndarray,
    *,
    max_chamfer_m: float = TRELLIS2_MAX_CHAMFER_M,
    max_vertex_rel_delta: float = TRELLIS2_MAX_VERTEX_REL_DELTA,
    max_sample_points: int = 16384,
) -> MeshParityResult:
    """Compute symmetric mesh Chamfer distance (meters) and vertex-count relative delta.

    Passes iff ``chamfer_distance_m <= max_chamfer_m`` (0.5 mm = 0.0005 m) AND
    ``vertex_count_rel_delta <= max_vertex_rel_delta`` (1% = 0.01).
    """
    v_ref = np.asarray(ref_vertices, dtype=np.float64)
    v_http = np.asarray(http_vertices, dtype=np.float64)
    if v_ref.ndim != 2 or v_ref.shape[1] != 3 or v_ref.shape[0] < 1:
        return MeshParityResult(
            chamfer_distance_m=float("inf"),
            chamfer_distance_mm=float("inf"),
            max_chamfer_m=max_chamfer_m,
            vertex_count_ref=int(v_ref.shape[0]) if v_ref.ndim >= 1 else 0,
            vertex_count_http=int(v_http.shape[0]) if v_http.ndim >= 1 else 0,
            vertex_count_rel_delta=1.0,
            max_vertex_rel_delta=max_vertex_rel_delta,
            passed=False,
            reason=f"Invalid reference vertex shape: {v_ref.shape}.",
        )
    if v_http.ndim != 2 or v_http.shape[1] != 3 or v_http.shape[0] < 1:
        return MeshParityResult(
            chamfer_distance_m=float("inf"),
            chamfer_distance_mm=float("inf"),
            max_chamfer_m=max_chamfer_m,
            vertex_count_ref=int(v_ref.shape[0]),
            vertex_count_http=int(v_http.shape[0]) if v_http.ndim >= 1 else 0,
            vertex_count_rel_delta=1.0,
            max_vertex_rel_delta=max_vertex_rel_delta,
            passed=False,
            reason=f"Invalid HTTP vertex shape: {v_http.shape}.",
        )
    if not bool(np.all(np.isfinite(v_ref))) or not bool(np.all(np.isfinite(v_http))):
        return MeshParityResult(
            chamfer_distance_m=float("inf"),
            chamfer_distance_mm=float("inf"),
            max_chamfer_m=max_chamfer_m,
            vertex_count_ref=int(v_ref.shape[0]),
            vertex_count_http=int(v_http.shape[0]),
            vertex_count_rel_delta=abs(v_http.shape[0] - v_ref.shape[0]) / float(v_ref.shape[0]),
            max_vertex_rel_delta=max_vertex_rel_delta,
            passed=False,
            reason="Mesh vertices contain NaN or Inf values.",
        )

    n_ref = int(v_ref.shape[0])
    n_http = int(v_http.shape[0])
    rel_delta = abs(n_http - n_ref) / float(n_ref)

    if n_ref > max_sample_points:
        idx_r = np.linspace(0, n_ref - 1, max_sample_points, dtype=np.int64)
        sample_ref = v_ref[idx_r]
    else:
        sample_ref = v_ref
    if n_http > max_sample_points:
        idx_h = np.linspace(0, n_http - 1, max_sample_points, dtype=np.int64)
        sample_http = v_http[idx_h]
    else:
        sample_http = v_http

    d_ref_to_http = _nearest_neighbor_distances(sample_ref, sample_http)
    d_http_to_ref = _nearest_neighbor_distances(sample_http, sample_ref)
    chamfer_m = 0.5 * (float(np.mean(d_ref_to_http)) + float(np.mean(d_http_to_ref)))
    chamfer_mm = chamfer_m * 1000.0

    failures: list[str] = []
    if not math.isfinite(chamfer_m) or chamfer_m > max_chamfer_m:
        failures.append(
            f"Chamfer distance {chamfer_mm:.4f} mm ({chamfer_m:.6f} m) > "
            f"threshold {max_chamfer_m * 1000.0:.4f} mm"
        )
    if not math.isfinite(rel_delta) or rel_delta > max_vertex_rel_delta:
        failures.append(
            f"Vertex count delta {rel_delta * 100.0:.3f}% > "
            f"threshold {max_vertex_rel_delta * 100.0:.3f}%"
        )

    return MeshParityResult(
        chamfer_distance_m=chamfer_m,
        chamfer_distance_mm=chamfer_mm,
        max_chamfer_m=max_chamfer_m,
        vertex_count_ref=n_ref,
        vertex_count_http=n_http,
        vertex_count_rel_delta=rel_delta,
        max_vertex_rel_delta=max_vertex_rel_delta,
        passed=len(failures) == 0,
        reason="; ".join(failures),
    )


def _lookup_aov(aovs: Mapping[str, np.ndarray], name: str) -> np.ndarray | None:
    if name in aovs:
        return aovs[name]
    if name == "normal" and "normals" in aovs:
        return aovs["normals"]
    if name == "normals" and "normal" in aovs:
        return aovs["normal"]
    return None


def _aov_data_range(name: str, ref: np.ndarray) -> float:
    if name in ("normal", "normals"):
        return 2.0
    if name == "albedo":
        return 255.0 if float(np.max(ref, initial=0.0)) > 1.5 else 1.0
    span = float(np.max(ref) - np.min(ref))
    peak = float(np.max(np.abs(ref)))
    return max(span, peak, 1.0)


def compute_aov_psnr_db(
    ref_aovs: Mapping[str, np.ndarray],
    http_aovs: Mapping[str, np.ndarray],
    *,
    required_aovs: tuple[str, ...] = REQUIRED_AOV_CHANNELS,
    min_psnr_db: float = DIFFUSION_RENDERER_MIN_PSNR_DB,
) -> AovParityResult:
    """Compute per-channel PSNR (dB) across 4D ``albedo`` / ``normal`` / ``depth`` AOVs."""
    per_aov: dict[str, float] = {}
    missing: list[str] = []
    failures: list[str] = []

    for ch in required_aovs:
        r_raw = _lookup_aov(ref_aovs, ch)
        h_raw = _lookup_aov(http_aovs, ch)
        if r_raw is None or h_raw is None:
            missing.append(ch)
            failures.append(f"Missing AOV channel '{ch}'")
            continue
        r = np.asarray(r_raw, dtype=np.float64)
        h = np.asarray(h_raw, dtype=np.float64)
        if r.size == 0 or h.size == 0 or r.shape != h.shape:
            per_aov[ch] = 0.0
            failures.append(f"AOV '{ch}' shape/size mismatch: ref={r.shape} vs http={h.shape}")
            continue
        if not bool(np.all(np.isfinite(r))) or not bool(np.all(np.isfinite(h))):
            per_aov[ch] = 0.0
            failures.append(f"AOV '{ch}' contains NaN or Inf values")
            continue

        data_range = _aov_data_range(ch, r)
        mse = float(np.mean((r - h) ** 2, dtype=np.float64))
        if mse <= 1e-12 * (data_range**2):
            psnr = _EXACT_MATCH_PSNR_DB
        else:
            psnr = min(_EXACT_MATCH_PSNR_DB, 10.0 * math.log10((data_range**2) / mse))
        per_aov[ch] = psnr
        if psnr < min_psnr_db:
            failures.append(f"AOV '{ch}' PSNR {psnr:.3f} dB < threshold {min_psnr_db:.3f} dB")

    min_observed = min(per_aov.values()) if (per_aov and not missing) else 0.0
    passed = len(failures) == 0 and len(missing) == 0 and min_observed >= min_psnr_db
    return AovParityResult(
        per_aov_psnr_db=per_aov,
        min_psnr_db_observed=min_observed,
        threshold_db=min_psnr_db,
        passed=passed,
        missing_aovs=missing,
        reason="; ".join(failures),
    )


def _axis_angle_to_rotmat(aa: np.ndarray) -> np.ndarray:
    """Convert batched axis-angle vectors ``(..., 3)`` (radians) to SO(3) matrices ``(..., 3, 3)``."""
    theta = np.linalg.norm(aa, axis=-1, keepdims=True)  # (..., 1)
    safe_theta = np.where(theta > 1e-12, theta, 1.0)
    axis = np.where(theta > 1e-12, aa / safe_theta, 0.0)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    K = np.stack(
        [
            np.stack([zero, -z, y], axis=-1),
            np.stack([z, zero, -x], axis=-1),
            np.stack([-y, x, zero], axis=-1),
        ],
        axis=-2,
    )
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape).copy()
    sin_t = np.sin(theta)[..., None]
    one_minus_cos_t = (1.0 - np.cos(theta))[..., None]
    return np.asarray(eye + sin_t * K + one_minus_cos_t * (K @ K), dtype=np.float64)


def _so3_geodesic_angle_rad(rot_a: np.ndarray, rot_b: np.ndarray) -> np.ndarray:
    """Compute numerically stable SO(3) geodesic angular error (rad) for ``(..., 3, 3)``."""
    rel = np.swapaxes(rot_a, -1, -2) @ rot_b
    skew = 0.5 * np.stack(
        [
            rel[..., 2, 1] - rel[..., 1, 2],
            rel[..., 0, 2] - rel[..., 2, 0],
            rel[..., 1, 0] - rel[..., 0, 1],
        ],
        axis=-1,
    )
    sin_val = np.linalg.norm(skew, axis=-1)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_val = np.clip(0.5 * (trace - 1.0), -1.0, 1.0)
    return np.asarray(np.arctan2(sin_val, cos_val), dtype=np.float64)


def _joint_rotation_errors_rad(ref_rot: np.ndarray, http_rot: np.ndarray) -> np.ndarray:
    """Compute per-joint angular error in radians for axis-angle, quaternion, or 3x3 matrix arrays."""
    if ref_rot.ndim >= 2 and ref_rot.shape[-2:] == (3, 3):
        return _so3_geodesic_angle_rad(ref_rot, http_rot)
    if ref_rot.ndim >= 1 and ref_rot.shape[-1] == 4:
        n_a = np.maximum(np.linalg.norm(ref_rot, axis=-1, keepdims=True), 1e-12)
        n_b = np.maximum(np.linalg.norm(http_rot, axis=-1, keepdims=True), 1e-12)
        dots = np.abs(np.sum((ref_rot / n_a) * (http_rot / n_b), axis=-1))
        return np.asarray(2.0 * np.arccos(np.clip(dots, -1.0, 1.0)), dtype=np.float64)
    if ref_rot.ndim >= 1 and ref_rot.shape[-1] == 3:
        r_a = _axis_angle_to_rotmat(ref_rot)
        r_b = _axis_angle_to_rotmat(http_rot)
        return _so3_geodesic_angle_rad(r_a, r_b)
    raise ValueError(
        f"Unsupported joint rotation array shape {ref_rot.shape}; "
        "expected (..., 3) axis-angle, (..., 4) quaternion, or (..., 3, 3) rotation matrix."
    )


def compute_motion_parity_error(
    ref_root_traj: np.ndarray,
    http_root_traj: np.ndarray,
    ref_joint_rot: np.ndarray,
    http_joint_rot: np.ndarray,
    *,
    max_error_rad: float = MOTION_MAX_ERROR_RAD,
) -> MotionParityResult:
    """Evaluate world-space root trajectory & joint rotation parity (strict ``< max_error_rad``)."""
    rt_ref = np.asarray(ref_root_traj, dtype=np.float64)
    rt_http = np.asarray(http_root_traj, dtype=np.float64)
    jr_ref = np.asarray(ref_joint_rot, dtype=np.float64)
    jr_http = np.asarray(http_joint_rot, dtype=np.float64)

    if rt_ref.size == 0 or rt_http.size == 0 or jr_ref.size == 0 or jr_http.size == 0:
        return MotionParityResult(
            max_root_trajectory_error=float("inf"),
            mean_root_trajectory_error=float("inf"),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason="Empty root trajectory or joint rotation array.",
        )
    if rt_ref.shape != rt_http.shape or jr_ref.shape != jr_http.shape:
        return MotionParityResult(
            max_root_trajectory_error=float("inf"),
            mean_root_trajectory_error=float("inf"),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason=(
                f"Shape mismatch: root ref={rt_ref.shape} vs http={rt_http.shape}, "
                f"joint ref={jr_ref.shape} vs http={jr_http.shape}."
            ),
        )
    if not (
        bool(np.all(np.isfinite(rt_ref)))
        and bool(np.all(np.isfinite(rt_http)))
        and bool(np.all(np.isfinite(jr_ref)))
        and bool(np.all(np.isfinite(jr_http)))
    ):
        return MotionParityResult(
            max_root_trajectory_error=float("inf"),
            mean_root_trajectory_error=float("inf"),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason="Motion arrays contain NaN or Inf values.",
        )

    if rt_ref.ndim == 3 and rt_ref.shape[-2:] == (4, 4):
        pos_errs = np.linalg.norm(rt_ref[:, :3, 3] - rt_http[:, :3, 3], axis=-1)
        rot_errs = _so3_geodesic_angle_rad(rt_ref[:, :3, :3], rt_http[:, :3, :3])
        root_errs = np.maximum(pos_errs, rot_errs)
    elif rt_ref.ndim == 2 and rt_ref.shape[-1] == 3:
        root_errs = np.linalg.norm(rt_ref - rt_http, axis=-1)
    else:
        return MotionParityResult(
            max_root_trajectory_error=float("inf"),
            mean_root_trajectory_error=float("inf"),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason=f"Unsupported root trajectory shape {rt_ref.shape}; expected (T, 3) or (T, 4, 4).",
        )

    try:
        joint_errs = _joint_rotation_errors_rad(jr_ref, jr_http)
    except ValueError as exc:
        return MotionParityResult(
            max_root_trajectory_error=float(np.max(root_errs)),
            mean_root_trajectory_error=float(np.mean(root_errs)),
            max_joint_rotation_error_rad=float("inf"),
            mean_joint_rotation_error_rad=float("inf"),
            combined_max_error=float("inf"),
            threshold_rad=max_error_rad,
            passed=False,
            reason=str(exc),
        )

    max_root = float(np.max(root_errs))
    mean_root = float(np.mean(root_errs))
    max_joint = float(np.max(joint_errs))
    mean_joint = float(np.mean(joint_errs))
    combined = max(max_root, max_joint)

    failures: list[str] = []
    if not (math.isfinite(max_root) and max_root < max_error_rad):
        failures.append(f"Root trajectory error {max_root:.6g} >= threshold {max_error_rad:.6g}")
    if not (math.isfinite(max_joint) and max_joint < max_error_rad):
        failures.append(
            f"Joint rotation error {max_joint:.6g} rad >= threshold {max_error_rad:.6g} rad"
        )
    return MotionParityResult(
        max_root_trajectory_error=max_root,
        mean_root_trajectory_error=mean_root,
        max_joint_rotation_error_rad=max_joint,
        mean_joint_rotation_error_rad=mean_joint,
        combined_max_error=combined,
        threshold_rad=max_error_rad,
        passed=len(failures) == 0,
        reason="; ".join(failures),
    )


def evaluate_vram_leak_drift(
    baseline_allocated_bytes: int,
    final_allocated_bytes: int,
    *,
    eviction_count: int,
    empty_cache_calls: int,
    cycles_completed: int,
    min_cycles: int = 3,
    max_drift_mib: float = VRAM_MAX_DRIFT_MIB,
    oom_errors: int = 0,
) -> VramLeakEvaluation:
    """Evaluate CUDA VRAM LRU eviction & zero-leak drift (strict ``drift_mib < max_drift_mib``)."""
    mib = float(1024 * 1024)
    baseline_mib = float(baseline_allocated_bytes) / mib
    final_mib = float(final_allocated_bytes) / mib
    signed_drift_mib = final_mib - baseline_mib
    drift_mib = max(0.0, signed_drift_mib)

    failures: list[str] = []
    if oom_errors > 0:
        failures.append(f"Observed {oom_errors} CUDA OutOfMemoryError(s)")
    if cycles_completed < min_cycles:
        failures.append(f"Completed {cycles_completed} cycle(s) < required {min_cycles}")
    if eviction_count < 1:
        failures.append("VRAMBudgetManager triggered 0 evictions during multi-model rotation")
    if empty_cache_calls < 1:
        failures.append("CUDA empty_cache cleanup hook was never invoked")
    if not math.isfinite(drift_mib) or drift_mib >= max_drift_mib:
        failures.append(f"Resident VRAM drift {drift_mib:.2f} MiB >= limit {max_drift_mib:.2f} MiB")

    return VramLeakEvaluation(
        baseline_allocated_mib=round(baseline_mib, 3),
        final_allocated_mib=round(final_mib, 3),
        drift_mib=round(drift_mib, 3),
        signed_drift_mib=round(signed_drift_mib, 3),
        max_drift_mib=max_drift_mib,
        eviction_count=eviction_count,
        empty_cache_calls=empty_cache_calls,
        cycles_completed=cycles_completed,
        min_cycles=min_cycles,
        oom_errors=oom_errors,
        passed=len(failures) == 0,
        reason="; ".join(failures),
    )


# ---------------------------------------------------------------------------
# CUDA probe & loopback HTTP helpers
# ---------------------------------------------------------------------------


def probe_cuda_runtime() -> dict[str, Any]:
    """Safely detect PyTorch CUDA availability and GPU metadata."""
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return {
            "torch_installed": False,
            "cuda_available": False,
            "device_name": "cpu (torch missing)",
            "vram_gb": 0.0,
        }
    if not bool(torch.cuda.is_available()):
        return {
            "torch_installed": True,
            "cuda_available": False,
            "device_name": "cpu",
            "vram_gb": 0.0,
        }
    props = torch.cuda.get_device_properties(0)
    return {
        "torch_installed": True,
        "cuda_available": True,
        "device_name": str(props.name),
        "vram_gb": round(float(props.total_memory) / float(1024**3), 2),
    }


def pick_free_port(host: str = "127.0.0.1") -> int:
    """Reserve and return an available ephemeral TCP port on ``host``."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def http_get_json(
    host: str,
    port: int,
    path: str,
    *,
    timeout: float = 15.0,
) -> tuple[int, dict[str, Any]]:
    """Send a loopback HTTP GET request and parse its JSON response object."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Accept": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from GET {path}, got {type(data).__name__}")
        return int(resp.status), data
    finally:
        conn.close()


def http_post_json(
    host: str,
    port: int,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float = 300.0,
) -> tuple[int, dict[str, Any]]:
    """Send a loopback HTTP POST JSON request and parse its JSON response object."""
    body = json.dumps(payload).encode("utf-8")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(
            "POST",
            path,
            body=body,
            headers={
                "Content-Type": "application/json; charset=utf-8",
                "Accept": "application/json",
                "Content-Length": str(len(body)),
            },
        )
        resp = conn.getresponse()
        raw = resp.read()
        data = json.loads(raw.decode("utf-8")) if raw else {}
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object from POST {path}, got {type(data).__name__}")
        return int(resp.status), data
    finally:
        conn.close()


@dataclass
class LoopbackServerHandle:
    """Running loopback ``dervgen-serving`` HTTP server + instrumentation counters."""

    host: str
    port: int
    server: ServingHTTPServer
    engine: ServingEngine
    _cleanup_counter: dict[str, int] = field(default_factory=lambda: {"calls": 0})

    @property
    def empty_cache_calls(self) -> int:
        """Live count of ``VRAMBudgetManager`` CUDA cleanup hook invocations."""
        return int(self._cleanup_counter.get("calls", 0))


@contextlib.contextmanager
def run_loopback_serving_server(
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    cas_dir: Path | None = None,
    allow_mock: bool = False,
    vram_budget_gb: float | None = None,
    gpu_profile: str | None = None,
) -> Iterator[LoopbackServerHandle]:
    """Start a local loopback ``dervgen-serving`` HTTP server and tear it down cleanly."""
    bound_port = int(port) if int(port) > 0 else pick_free_port(host)
    cleanup_counter: dict[str, int] = {"calls": 0}

    resolved_profile, default_budget = resolve_gpu_budget_profile(gpu_profile)
    if vram_budget_gb is not None:
        budget_gb = float(vram_budget_gb)
    elif default_budget > 32.0:
        # Cap budget at 32 GiB on 40G/80G A100 nodes when unpinned so 5-model rotation
        # (sum ~69 GiB, max single 24 GiB) always exercises genuine LRU eviction.
        budget_gb = 32.0
    else:
        budget_gb = default_budget

    engine_ref: list[ServingEngine] = []

    def _on_evict(service_name: str) -> None:
        if engine_ref:
            engine_ref[0]._evict_adapter_handle(service_name)

    def _counted_cuda_cleanup() -> None:
        cleanup_counter["calls"] += 1
        VRAMBudgetManager._default_cuda_cleanup()

    vram_mgr = VRAMBudgetManager(
        max_vram_gb=budget_gb,
        cuda_cleanup_hook=_counted_cuda_cleanup,
        on_evict=_on_evict,
    )
    engine = ServingEngine(
        cas_dir=cas_dir,
        allow_mock=allow_mock,
        commercial_only=False,
        allow_non_commercial=True,
        vram_manager=vram_mgr,
        gpu_profile=resolved_profile if vram_budget_gb is None else "custom",
    )
    engine_ref.append(engine)
    server = ServingHTTPServer((host, bound_port), engine)
    actual_port = int(server.server_address[1])
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.05},
        name="serving-parity-loopback",
        daemon=True,
    )
    thread.start()

    handle = LoopbackServerHandle(
        host=host,
        port=actual_port,
        server=server,
        engine=engine,
        _cleanup_counter=cleanup_counter,
    )

    deadline = time.monotonic() + 10.0
    healthy = False
    while time.monotonic() < deadline:
        try:
            status, body = http_get_json(host, actual_port, "/healthz", timeout=2.0)
            if status == 200 and body.get("status") == "ok":
                healthy = True
                break
        except OSError:
            time.sleep(0.05)

    if not healthy:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
        raise BackendUnavailableError(
            f"Loopback dervgen-serving failed health check on {host}:{actual_port}.",
            agent_fix_hint="Verify loopback networking on 127.0.0.1 and check port availability.",
        )

    try:
        yield handle
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Deterministic probe inputs & real-GPU offline-vs-HTTP parity execution
# ---------------------------------------------------------------------------


def _make_probe_rgb_frame(height: int = 128, width: int = 128, seed: int = 42) -> np.ndarray:
    """Create a deterministic structured RGB uint8 probe image with clear foreground geometry."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    cy, cx = height * 0.5, width * 0.5
    rad = min(height, width) * 0.28
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    fg = dist <= rad

    img = np.full((height, width, 3), 24.0, dtype=np.float32)
    img[..., 0] += 30.0 * (xx / max(1.0, float(width - 1)))
    img[..., 2] += 30.0 * (yy / max(1.0, float(height - 1)))
    img[fg, 0] = 210.0 - 40.0 * (dist[fg] / max(rad, 1.0))
    img[fg, 1] = 165.0 + 35.0 * np.cos(dist[fg] / max(rad, 1.0) * math.pi)
    img[fg, 2] = 95.0 + 60.0 * (1.0 - dist[fg] / max(rad, 1.0))
    noise = rng.normal(0.0, 2.0, size=img.shape).astype(np.float32)
    return np.asarray(np.clip(img + noise, 0.0, 255.0), dtype=np.uint8)


def _make_probe_video_clip(
    num_frames: int = 4,
    height: int = 128,
    width: int = 128,
    seed: int = 42,
) -> np.ndarray:
    """Create a deterministic ``(T, H, W, 3)`` uint8 clip for 4D AOV & motion parity tests."""
    base = _make_probe_rgb_frame(height=height, width=width, seed=seed)
    frames = [np.roll(base, shift=idx * 2, axis=1) for idx in range(num_frames)]
    return np.stack(frames, axis=0).astype(np.uint8)


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    try:
        torch = importlib.import_module("torch")
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def _extract_motion_parity_components(
    outputs: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract ``(root_trajectory, joint_rotations)`` from a motion serving payload."""
    if "camera_gravity_poses" in outputs:
        root_traj = decode_ndarray(outputs["camera_gravity_poses"], dtype=np.float64)
    elif "root_trajectory" in outputs:
        root_traj = decode_ndarray(outputs["root_trajectory"], dtype=np.float64)
    elif "smplx_world_motion" in outputs:
        motion = decode_ndarray(outputs["smplx_world_motion"], dtype=np.float64)
        root_traj = motion[:, 0, :3]
    else:
        raise KeyError("Motion output missing root trajectory / camera_gravity_poses.")

    if "joint_rotations" in outputs:
        joint_rot = decode_ndarray(outputs["joint_rotations"], dtype=np.float64)
    elif "body_pose" in outputs:
        joint_rot = decode_ndarray(outputs["body_pose"], dtype=np.float64)
        if joint_rot.ndim == 2 and joint_rot.shape[-1] % 3 == 0:
            joint_rot = joint_rot.reshape(joint_rot.shape[0], -1, 3)
    elif "smplx_world_motion" in outputs:
        motion = decode_ndarray(outputs["smplx_world_motion"], dtype=np.float64)
        # Convert joint displacements relative to root into deterministic axis-angle proxies
        # when upstream worker only exports world joint coordinates.
        rel = motion[:, 1:, :3] - motion[:, :1, :3]
        norms = np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1e-6)
        joint_rot = rel / norms
    else:
        raise KeyError("Motion output missing joint_rotations / body_pose / smplx_world_motion.")
    return root_traj, joint_rot


_CUDA_OOM_INDICATORS: tuple[str, ...] = (
    "OutOfMemoryError",
    "CUDA out of memory",
    "CUDNN_STATUS_ALLOC_FAILED",
)


def _is_cuda_oom_http_error(status: int, body: Mapping[str, Any]) -> bool:
    """Return True when an HTTP 5xx error response carries a CUDA OOM indicator."""
    if status < 500:
        return False
    fragments: list[str] = []
    for key in ("error_message", "message", "error", "detail"):
        val = body.get(key)
        if isinstance(val, str) and val:
            fragments.append(val)
    if not fragments:
        try:
            fragments.append(json.dumps(dict(body), default=str))
        except Exception:
            fragments.append(str(body))
    haystack = " ".join(fragments)
    haystack_lower = haystack.lower()
    return any((ind in haystack) or (ind.lower() in haystack_lower) for ind in _CUDA_OOM_INDICATORS)


def _assert_non_mock_http_response(
    service: str, status: int, body: dict[str, Any]
) -> dict[str, Any]:
    if status != 200 or body.get("status") != "ok":
        err_msg = body.get("error_message") or body.get("message") or f"HTTP {status}"
        raise BackendUnavailableError(
            f"HTTP /v1/{service} failed in real-gpu mode (status={status}): {err_msg}",
            agent_fix_hint=(
                f"Materialize real weights/runtime for '{service}' and verify "
                "dervgen-serving --check-weights exits 0 before running real-gpu parity."
            ),
            details={"service": service, "http_status": status, "response": body},
        )
    outputs = body.get("outputs")
    if not isinstance(outputs, dict):
        raise BackendUnavailableError(
            f"HTTP /v1/{service} returned malformed outputs payload.",
            agent_fix_hint=f"Inspect adapter '{service}' response contract.",
        )
    if bool(outputs.get("is_mock", False)) or bool(outputs.get("synthetic_reference", False)):
        raise BackendUnavailableError(
            f"HTTP /v1/{service} returned synthetic/mock output during real-gpu parity check.",
            agent_fix_hint=(
                f"Disable DERVGEN_SERVING_ALLOW_MOCK and mount real weights for '{service}'."
            ),
            details={"service": service, "inference_backend": outputs.get("inference_backend")},
        )
    return outputs


def _run_real_sam2_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    adapter = handle.engine.adapters["sam2"]
    ckpt_path = getattr(adapter, "_find_sam2_checkpoint", lambda: None)()
    if ckpt_path is None or importlib.util.find_spec("sam2") is None:
        raise BackendUnavailableError(
            "Real Meta SAM2 package or checkpoint unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Install 'sam2' and set SYNAPSE_SAM2_CHECKPOINT (or mount weights under "
                f"{handle.engine.cas_dir / 'sam2'})."
            ),
        )

    build_mod = importlib.import_module("sam2.build_sam")
    pred_mod = importlib.import_module("sam2.sam2_image_predictor")
    frame = _make_probe_rgb_frame(height=128, width=128, seed=seed)
    prompts = [{"point": [64, 64], "label": 1}]
    model_cfg = adapter._infer_sam2_cfg_name(ckpt_path, {})  # type: ignore[attr-defined]

    _seed_everything(seed)
    sam2_model = build_mod.build_sam2(model_cfg, str(ckpt_path), device="cuda")
    predictor = pred_mod.SAM2ImagePredictor(sam2_model)
    try:
        with torch.inference_mode():
            predictor.set_image(frame)
            pred_masks, pred_scores, _ = predictor.predict(
                point_coords=np.asarray([[64.0, 64.0]], dtype=np.float32),
                point_labels=np.asarray([1], dtype=np.int32),
                multimask_output=False,
            )
        ps = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
        best = int(np.argmax(ps)) if ps.size > 0 else 0
        ref_mask = np.asarray(np.asarray(pred_masks)[best] > 0.5, dtype=np.bool_)[None, ...]
    finally:
        del predictor, sam2_model
        VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    payload = {
        "inputs": {"frames": encode_ndarray(frame[None, ...]), "prompts": prompts},
        "params": {"multimask_output": False},
    }
    status, body = http_post_json(handle.host, handle.port, "/v1/sam2", payload)
    outputs = _assert_non_mock_http_response("sam2", status, body)
    http_mask = decode_ndarray(outputs["masks"])
    metric = compute_mask_iou(ref_mask, http_mask)
    return {
        "family_id": "sam2",
        "http_service": "sam2",
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


def _run_real_dinov2_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    torch = importlib.import_module("torch")
    adapter = handle.engine.adapters["dinov2_embed"]
    source = getattr(adapter, "_find_dinov2_weights_source", lambda: None)()
    if source is None:
        raise BackendUnavailableError(
            "Real DINOv2 ViT-B/14 weights unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Set SYNAPSE_DINOV2_WEIGHTS_DIR or mount facebook/dinov2-base under "
                f"{handle.engine.cas_dir / 'dinov2_embed'}."
            ),
        )

    from synapse.recon.donor_probe_router import (
        _extract_cls_features_from_output,
        _load_dinov2_vitb14_model,
        _prepare_dinov2_batch,
    )

    frame_f32 = _make_probe_rgb_frame(height=224, width=224, seed=seed).astype(np.float32) / 255.0
    _seed_everything(seed)
    device, vit = _load_dinov2_vitb14_model(torch, source)
    try:
        batch = _prepare_dinov2_batch(torch, [frame_f32])
        with torch.no_grad():
            raw_out = vit(batch.to(device))
            feats = _extract_cls_features_from_output(torch, raw_out)
            ref_vec = feats[0].detach().float().cpu().numpy().astype(np.float32)
        ref_vec = ref_vec / float(np.linalg.norm(ref_vec))
    finally:
        del vit
        VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    payload = {
        "inputs": {"image": encode_ndarray(frame_f32)},
        "params": {},
    }
    status, body = http_post_json(handle.host, handle.port, "/v1/dinov2_embed", payload)
    outputs = _assert_non_mock_http_response("dinov2_embed", status, body)
    http_vec = np.asarray(outputs["embedding_768"], dtype=np.float32)
    metric = compute_cosine_similarity(ref_vec, http_vec)
    return {
        "family_id": "dinov2_embed",
        "http_service": "dinov2_embed",
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


def _run_real_trellis2_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    svc_dir = handle.engine.cas_dir / "trellis2"
    model_dir = svc_dir if svc_dir.is_dir() else None
    if not ReconModelRunnerRegistry.is_native_runtime_available("trellis2", model_dir=model_dir):
        raise BackendUnavailableError(
            "Real TRELLIS.2-4B native package/worker unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Install 'trellis' and mount microsoft/TRELLIS.2 weights under "
                f"{svc_dir}, or set DERVGEN_RECON_WORKER_TRELLIS2."
            ),
        )

    frame = _make_probe_rgb_frame(height=256, width=256, seed=seed)
    inputs = {"image": encode_ndarray(frame)}
    params: dict[str, Any] = {"seed": seed, "strict_real_3d": True}

    _seed_everything(seed)
    ref_out = ReconModelRunnerRegistry.run_real_3d("trellis2", model_dir, inputs, params)
    ref_verts = decode_ndarray(ref_out["vertices"], dtype=np.float32)
    VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    status, body = http_post_json(
        handle.host,
        handle.port,
        "/v1/trellis2",
        {"inputs": inputs, "params": params},
    )
    outputs = _assert_non_mock_http_response("trellis2", status, body)
    http_verts = decode_ndarray(outputs["vertices"], dtype=np.float32)
    metric = compute_mesh_parity_metrics(ref_verts, http_verts)
    return {
        "family_id": "trellis2_4b",
        "http_service": "trellis2",
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


def _resolve_active_service_from_candidates(
    cas_dir: Path,
    candidates: tuple[str, ...],
) -> tuple[str | None, Path | None]:
    for name in candidates:
        svc_dir = cas_dir / name
        model_dir = svc_dir if svc_dir.is_dir() else None
        if ReconModelRunnerRegistry.is_native_runtime_available(name, model_dir=model_dir):
            return name, model_dir
    return None, None


def _run_real_diffusion_renderer_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    active_svc, model_dir = _resolve_active_service_from_candidates(
        handle.engine.cas_dir,
        ("diffusion_renderer", "open_delight", "delight_open"),
    )
    if active_svc is None:
        raise BackendUnavailableError(
            "Real DiffusionRenderer / OpenDelight runtime unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Configure DERVGEN_RECON_WORKER_DIFFUSION_RENDERER or "
                "DERVGEN_RECON_WORKER_DELIGHT_OPEN / native weights under "
                f"{handle.engine.cas_dir}."
            ),
        )

    clip = _make_probe_video_clip(num_frames=4, height=128, width=128, seed=seed)
    inputs = {"frames": encode_ndarray(clip)}
    params: dict[str, Any] = {
        "mode": "inverse",
        "seed": seed,
        "strict_real_3d": True,
        "allow_non_commercial": True,
    }

    _seed_everything(seed)
    ref_out = ReconModelRunnerRegistry.run_real_3d(active_svc, model_dir, inputs, params)
    ref_aovs = {
        "albedo": decode_ndarray(ref_out["albedo"], dtype=np.float32),
        "normal": decode_ndarray(ref_out.get("normal", ref_out.get("normals")), dtype=np.float32),
        "depth": decode_ndarray(ref_out["depth"], dtype=np.float32),
    }
    VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    status, body = http_post_json(
        handle.host,
        handle.port,
        f"/v1/{active_svc}",
        {"inputs": inputs, "params": params},
    )
    outputs = _assert_non_mock_http_response(active_svc, status, body)
    http_aovs = {
        "albedo": decode_ndarray(outputs["albedo"], dtype=np.float32),
        "normal": decode_ndarray(outputs.get("normal", outputs.get("normals")), dtype=np.float32),
        "depth": decode_ndarray(outputs["depth"], dtype=np.float32),
    }
    metric = compute_aov_psnr_db(ref_aovs, http_aovs)
    return {
        "family_id": "diffusion_renderer",
        "http_service": active_svc,
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


def _run_real_motion_parity(
    handle: LoopbackServerHandle,
    *,
    seed: int,
) -> dict[str, Any]:
    active_svc, model_dir = _resolve_active_service_from_candidates(
        handle.engine.cas_dir,
        ("gvhmr_motion", "wham_comm"),
    )
    if active_svc is None:
        raise BackendUnavailableError(
            "Real GVHMR / WHAM-Comm runtime unavailable for real-gpu parity.",
            agent_fix_hint=(
                "Configure DERVGEN_RECON_WORKER_GVHMR_MOTION / DERVGEN_RECON_WORKER_WHAM_COMM "
                f"or mount native weights under {handle.engine.cas_dir}."
            ),
        )

    clip = _make_probe_video_clip(num_frames=8, height=128, width=128, seed=seed)
    inputs = {"frames": encode_ndarray(clip)}
    params: dict[str, Any] = {
        "seed": seed,
        "strict_real_3d": True,
        "allow_non_commercial": True,
    }

    _seed_everything(seed)
    ref_out = ReconModelRunnerRegistry.run_real_3d(active_svc, model_dir, inputs, params)
    ref_root, ref_rot = _extract_motion_parity_components(ref_out)
    VRAMBudgetManager._default_cuda_cleanup()

    _seed_everything(seed)
    status, body = http_post_json(
        handle.host,
        handle.port,
        f"/v1/{active_svc}",
        {"inputs": inputs, "params": params},
    )
    outputs = _assert_non_mock_http_response(active_svc, status, body)
    http_root, http_rot = _extract_motion_parity_components(outputs)
    metric = compute_motion_parity_error(ref_root, http_root, ref_rot, http_rot)
    return {
        "family_id": "gvhmr_motion",
        "http_service": active_svc,
        "real_gpu_verified": metric.passed,
        "passed": metric.passed,
        "metrics": metric.to_dict(),
        "inference_backend": outputs.get("inference_backend", "unknown"),
    }


# ---------------------------------------------------------------------------
# CUDA VRAM LRU eviction & zero-leak stress test
# ---------------------------------------------------------------------------


def _drain_unpinned_vram_slots(engine: ServingEngine) -> None:
    """Evict all idle (unpinned) slots in ``engine.vram_manager`` for post-cycle leak probing."""
    mgr = engine.vram_manager
    with mgr._lock:
        idle = [mid for mid, slot in list(mgr._vram_slots.items()) if slot.active_refs == 0]
        for mid in idle:
            mgr._evict_from_vram_locked(mid)


def run_cuda_vram_lru_stress(
    *,
    mode: Literal["real-gpu", "dry-run"] = "real-gpu",
    host: str = "127.0.0.1",
    port: int = 0,
    cas_dir: Path | None = None,
    vram_cycles: int = 3,
    vram_budget_gb: float | None = None,
    seed: int = 42,
    active_handle: LoopbackServerHandle | None = None,
) -> dict[str, Any]:
    """Run multi-cycle 4+ heavy model rotation stress test for VRAMBudgetManager LRU eviction.

    In ``real-gpu`` mode:
      - Requires ``torch.cuda.is_available()`` (fails closed with ExitCode 30 otherwise).
      - Rotates 4+ real heavy models through loopback HTTP ``dervgen-serving`` for
        ``vram_cycles`` (default 3), forcing real LRU evictions + ``torch.cuda.empty_cache()``.
      - Asserts zero ``CUDA OutOfMemoryError`` and resident ``torch.cuda.memory_allocated()``
        drift < 128 MiB across cycles and post-drain.
    In ``dry-run`` mode:
      - Exercises ``VRAMBudgetManager`` eviction math and leak-drift evaluation on CPU
        (explicitly tagged ``"real_gpu_verified": false``).
    """
    if vram_cycles < 1:
        raise ContractValidationError(
            f"--vram-cycles must be >= 1, got {vram_cycles}",
            agent_fix_hint="Pass --vram-cycles 3 (or higher).",
        )

    if mode == "dry-run":
        budget = float(vram_budget_gb) if vram_budget_gb is not None else 14.5
        cleanup_calls = 0

        def _dry_cleanup() -> None:
            nonlocal cleanup_calls
            cleanup_calls += 1

        mgr = VRAMBudgetManager(max_vram_gb=budget, cuda_cleanup_hook=_dry_cleanup)
        rotation: list[tuple[str, float, bool]] = [
            ("sam2", 12.0, True),
            ("dinov2_embed", 3.0, True),
            ("trellis2_4b", 12.5, True),
            ("diffusion_renderer", 14.0, True),
            ("gvhmr_motion", 10.0, True),
        ]
        for _cycle in range(vram_cycles):
            for model_id, req_gb, allow_offload in rotation:
                with mgr.pin_model(model_id, req_gb, allow_offload=allow_offload):
                    pass

        eval_res = evaluate_vram_leak_drift(
            baseline_allocated_bytes=0,
            final_allocated_bytes=0,
            eviction_count=mgr.eviction_count(),
            empty_cache_calls=cleanup_calls,
            cycles_completed=vram_cycles,
            min_cycles=min(3, vram_cycles),
            max_drift_mib=VRAM_MAX_DRIFT_MIB,
            oom_errors=0,
        )
        return {
            "mode": "dry-run",
            "real_gpu_verified": False,
            "vram_budget_gb": budget,
            "models_rotated": [m for m, _, _ in rotation],
            "vram_snapshot": mgr.snapshot(),
            **eval_res.to_dict(),
        }

    # --- real-gpu mode ---
    cuda_info = probe_cuda_runtime()
    if not cuda_info["cuda_available"]:
        raise BackendUnavailableError(
            f"CUDA GPU unavailable for real-gpu VRAM LRU stress test ({cuda_info['device_name']}).",
            agent_fix_hint=(
                "Run on a CUDA GPU node (Colab T4/L4/A100 or win-dev), or use "
                "--mode dry-run for CPU contract/wiring verification."
            ),
            details={"cuda": cuda_info},
        )

    torch = importlib.import_module("torch")

    def _execute_on_handle(handle: LoopbackServerHandle) -> dict[str, Any]:
        # Build 4+ real service payloads for rotation.
        frame = _make_probe_rgb_frame(height=128, width=128, seed=seed)
        frame_f32 = frame.astype(np.float32) / 255.0
        clip = _make_probe_video_clip(num_frames=4, height=128, width=128, seed=seed)

        dr_svc, _ = _resolve_active_service_from_candidates(
            handle.engine.cas_dir, ("diffusion_renderer", "open_delight", "delight_open")
        )
        mot_svc, _ = _resolve_active_service_from_candidates(
            handle.engine.cas_dir, ("gvhmr_motion", "wham_comm")
        )

        rotation_calls: list[tuple[str, dict[str, Any]]] = [
            (
                "sam2",
                {
                    "inputs": {
                        "frames": encode_ndarray(frame[None, ...]),
                        "prompts": [{"point": [64, 64], "label": 1}],
                    },
                    "params": {"multimask_output": False},
                },
            ),
            (
                "dinov2_embed",
                {"inputs": {"image": encode_ndarray(frame_f32)}, "params": {}},
            ),
            (
                "trellis2",
                {
                    "inputs": {"image": encode_ndarray(frame)},
                    "params": {"seed": seed, "strict_real_3d": True},
                },
            ),
            (
                dr_svc or "diffusion_renderer",
                {
                    "inputs": {"frames": encode_ndarray(clip)},
                    "params": {
                        "mode": "inverse",
                        "seed": seed,
                        "strict_real_3d": True,
                        "allow_non_commercial": True,
                    },
                },
            ),
            (
                mot_svc or "gvhmr_motion",
                {
                    "inputs": {"frames": encode_ndarray(clip)},
                    "params": {
                        "seed": seed,
                        "strict_real_3d": True,
                        "allow_non_commercial": True,
                    },
                },
            ),
        ]

        # Enforce a tight enough VRAM budget on large GPUs so LRU eviction is genuinely exercised.
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        baseline_bytes = int(torch.cuda.memory_allocated())
        per_cycle_allocated_mib: list[float] = []
        oom_errors = 0
        cycles_done = 0

        for _cycle in range(vram_cycles):
            for svc_name, req_payload in rotation_calls:
                try:
                    status, body = http_post_json(
                        handle.host, handle.port, f"/v1/{svc_name}", req_payload
                    )
                    if _is_cuda_oom_http_error(status, body):
                        oom_errors += 1
                        VRAMBudgetManager._default_cuda_cleanup()
                        err_msg = (
                            body.get("error_message")
                            or body.get("message")
                            or f"HTTP {status} CUDA OOM"
                        )
                        raise BackendUnavailableError(
                            f"HTTP /v1/{svc_name} encountered CUDA OOM across serving boundary "
                            f"(status={status}, oom_errors={oom_errors}): {err_msg}",
                            agent_fix_hint=(
                                "Lower --vram-budget-gb or reduce concurrent model footprint so "
                                "VRAMBudgetManager evicts cleanly without CUDA OOM."
                            ),
                            details={
                                "service": svc_name,
                                "http_status": status,
                                "oom_errors": oom_errors,
                                "cuda_oom": True,
                                "response": body,
                            },
                        )
                    _assert_non_mock_http_response(svc_name, status, body)
                except torch.cuda.OutOfMemoryError:
                    oom_errors += 1
                    VRAMBudgetManager._default_cuda_cleanup()
            cycles_done += 1
            torch.cuda.synchronize()
            per_cycle_allocated_mib.append(
                round(float(torch.cuda.memory_allocated()) / float(1024 * 1024), 3)
            )

        _drain_unpinned_vram_slots(handle.engine)
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        final_bytes = int(torch.cuda.memory_allocated())
        peak_bytes = int(torch.cuda.max_memory_allocated())

        eviction_cnt = handle.engine.vram_manager.eviction_count()
        # Use direct hook counter only so broken CUDA cleanup hooks are never masked.
        cleanup_calls = handle.empty_cache_calls

        eval_res = evaluate_vram_leak_drift(
            baseline_allocated_bytes=baseline_bytes,
            final_allocated_bytes=final_bytes,
            eviction_count=eviction_cnt,
            empty_cache_calls=cleanup_calls,
            cycles_completed=cycles_done,
            min_cycles=min(3, vram_cycles),
            max_drift_mib=VRAM_MAX_DRIFT_MIB,
            oom_errors=oom_errors,
        )
        return {
            "mode": "real-gpu",
            "real_gpu_verified": eval_res.passed,
            "device_name": cuda_info["device_name"],
            "vram_budget_gb": handle.engine.vram_manager.max_vram_gb,
            "models_rotated": [s for s, _ in rotation_calls],
            "per_cycle_allocated_mib": per_cycle_allocated_mib,
            "peak_allocated_mib": round(float(peak_bytes) / float(1024 * 1024), 3),
            "vram_snapshot": handle.engine.vram_manager.snapshot(),
            **eval_res.to_dict(),
        }

    if active_handle is not None:
        return _execute_on_handle(active_handle)

    with run_loopback_serving_server(
        host=host,
        port=port,
        cas_dir=cas_dir,
        allow_mock=False,
        vram_budget_gb=vram_budget_gb,
    ) as handle:
        return _execute_on_handle(handle)


# ---------------------------------------------------------------------------
# Suite orchestrator (dry-run & real-gpu)
# ---------------------------------------------------------------------------


def _run_dry_run_suite(
    *,
    host: str,
    port: int,
    cas_dir: Path | None,
    vram_cycles: int,
    vram_budget_gb: float | None,
    seed: int,
) -> dict[str, Any]:
    """Run CPU contract/wiring verification without pretending to be real GPU parity."""
    cuda_info = probe_cuda_runtime()
    with run_loopback_serving_server(
        host=host,
        port=port,
        cas_dir=cas_dir,
        allow_mock=False,
        vram_budget_gb=vram_budget_gb,
    ) as handle:
        health_status, health_body = http_get_json(handle.host, handle.port, "/healthz")
        models_status, models_body = http_get_json(handle.host, handle.port, "/v1/models")
        registered = set(health_body.get("services", []))

        required_routes = (
            "sam2",
            "dinov2_embed",
            "trellis2",
            "diffusion_renderer",
            "open_delight",
            "gvhmr_motion",
            "wham_comm",
        )
        missing_routes = [r for r in required_routes if r not in registered]

        # Deterministic pure-math evaluator contract checks (clearly marked non-GPU).
        rng = np.random.default_rng(seed)
        mask_a = np.zeros((1, 64, 64), dtype=np.bool_)
        mask_a[:, 12:52, 12:52] = True
        sam2_res = compute_mask_iou(mask_a, mask_a.copy())

        emb = rng.standard_normal(768).astype(np.float64)
        emb /= np.linalg.norm(emb)
        dinov2_res = compute_cosine_similarity(emb, emb + 1e-6 * rng.standard_normal(768))

        verts = rng.uniform(-0.5, 0.5, size=(512, 3)).astype(np.float64)
        trellis_res = compute_mesh_parity_metrics(verts, verts + 1e-5)

        albedo = rng.uniform(0.05, 0.95, size=(2, 32, 32, 3)).astype(np.float32)
        normals = np.zeros((2, 32, 32, 3), dtype=np.float32)
        normals[..., 2] = 1.0
        depth = rng.uniform(0.5, 4.0, size=(2, 32, 32)).astype(np.float32)
        aov_res = compute_aov_psnr_db(
            {"albedo": albedo, "normal": normals, "depth": depth},
            {
                "albedo": np.clip(albedo + 1e-4, 0.0, 1.0),
                "normal": normals,
                "depth": depth + 1e-4,
            },
        )

        root_traj = np.cumsum(np.full((8, 3), 0.02, dtype=np.float64), axis=0)
        joint_rot = rng.uniform(-0.4, 0.4, size=(8, 22, 3)).astype(np.float64)
        motion_res = compute_motion_parity_error(
            root_traj,
            root_traj + 1e-5,
            joint_rot,
            joint_rot + 1e-5,
        )

        vram_report = run_cuda_vram_lru_stress(
            mode="dry-run",
            vram_cycles=vram_cycles,
            vram_budget_gb=vram_budget_gb,
            seed=seed,
        )

        services_report: dict[str, dict[str, Any]] = {
            "sam2": {
                "family_id": "sam2",
                "http_service": "sam2",
                "route_registered": "sam2" in registered,
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": sam2_res.passed and ("sam2" in registered),
                "thresholds": PARITY_SPEC_BY_ID["sam2"].thresholds,
                "metrics": sam2_res.to_dict(),
            },
            "dinov2_embed": {
                "family_id": "dinov2_embed",
                "http_service": "dinov2_embed",
                "route_registered": "dinov2_embed" in registered,
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": dinov2_res.passed and ("dinov2_embed" in registered),
                "thresholds": PARITY_SPEC_BY_ID["dinov2_embed"].thresholds,
                "metrics": dinov2_res.to_dict(),
            },
            "trellis2_4b": {
                "family_id": "trellis2_4b",
                "http_service": "trellis2",
                "route_registered": "trellis2" in registered,
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": trellis_res.passed and ("trellis2" in registered),
                "thresholds": PARITY_SPEC_BY_ID["trellis2_4b"].thresholds,
                "metrics": trellis_res.to_dict(),
            },
            "diffusion_renderer": {
                "family_id": "diffusion_renderer",
                "http_service": "diffusion_renderer",
                "alternate_http_services": ["open_delight", "delight_open"],
                "route_registered": (
                    "diffusion_renderer" in registered and "open_delight" in registered
                ),
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": (
                    aov_res.passed
                    and ("diffusion_renderer" in registered)
                    and ("open_delight" in registered)
                ),
                "thresholds": PARITY_SPEC_BY_ID["diffusion_renderer"].thresholds,
                "metrics": aov_res.to_dict(),
            },
            "gvhmr_motion": {
                "family_id": "gvhmr_motion",
                "http_service": "gvhmr_motion",
                "alternate_http_services": ["wham_comm"],
                "route_registered": ("gvhmr_motion" in registered and "wham_comm" in registered),
                "contract_self_test": True,
                "real_gpu_verified": False,
                "passed": (
                    motion_res.passed
                    and ("gvhmr_motion" in registered)
                    and ("wham_comm" in registered)
                ),
                "thresholds": PARITY_SPEC_BY_ID["gvhmr_motion"].thresholds,
                "metrics": motion_res.to_dict(),
            },
        }

        all_ok = (
            health_status == 200
            and models_status == 200
            and not missing_routes
            and all(bool(item["passed"]) for item in services_report.values())
            and bool(vram_report["passed"])
        )
        return {
            "status": "ok" if all_ok else "error",
            "exit_code": int(ExitCode.OK if all_ok else ExitCode.CIRCUIT_BREAKER),
            "mode": "dry-run",
            "real_gpu_verified": False,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "cuda": cuda_info,
            "server": {
                "host": handle.host,
                "port": handle.port,
                "health_http_status": health_status,
                "models_http_status": models_status,
                "models_count": int(models_body.get("count", 0)),
                "required_routes_present": len(missing_routes) == 0,
                "missing_routes": missing_routes,
            },
            "services": services_report,
            "vram_lru_stress": vram_report,
        }


def run_serving_parity_suite(
    *,
    mode: Literal["real-gpu", "dry-run"] = "real-gpu",
    host: str = "127.0.0.1",
    port: int = 0,
    cas_dir: Path | None = None,
    vram_cycles: int = 3,
    vram_budget_gb: float | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute the offline-vs-HTTP serving parity suite and VRAM LRU stress test."""
    if mode == "dry-run":
        return _run_dry_run_suite(
            host=host,
            port=port,
            cas_dir=cas_dir,
            vram_cycles=vram_cycles,
            vram_budget_gb=vram_budget_gb,
            seed=seed,
        )

    cuda_info = probe_cuda_runtime()
    if not cuda_info["cuda_available"]:
        raise BackendUnavailableError(
            f"real-gpu parity suite requires CUDA GPU, but detected {cuda_info['device_name']}.",
            agent_fix_hint=(
                "Run scripts/run_serving_parity_suite.py --mode real-gpu on a CUDA GPU node "
                "(Colab T4/L4/A100 or win-dev) with mounted CAS weights, or use --mode dry-run "
                "for CPU contract/wiring verification."
            ),
            details={"mode": "real-gpu", "cuda": cuda_info},
        )

    with run_loopback_serving_server(
        host=host,
        port=port,
        cas_dir=cas_dir,
        allow_mock=False,
        vram_budget_gb=vram_budget_gb,
    ) as handle:
        health_status, health_body = http_get_json(handle.host, handle.port, "/healthz")
        services_report: dict[str, dict[str, Any]] = {
            "sam2": _run_real_sam2_parity(handle, seed=seed),
            "dinov2_embed": _run_real_dinov2_parity(handle, seed=seed),
            "trellis2_4b": _run_real_trellis2_parity(handle, seed=seed),
            "diffusion_renderer": _run_real_diffusion_renderer_parity(handle, seed=seed),
            "gvhmr_motion": _run_real_motion_parity(handle, seed=seed),
        }
        vram_report = run_cuda_vram_lru_stress(
            mode="real-gpu",
            vram_cycles=vram_cycles,
            vram_budget_gb=vram_budget_gb,
            seed=seed,
            active_handle=handle,
        )

        failed_services = [k for k, v in services_report.items() if not bool(v["passed"])]
        vram_passed = bool(vram_report["passed"])
        all_passed = not failed_services and vram_passed

        report: dict[str, Any] = {
            "status": "ok" if all_passed else "error",
            "exit_code": int(ExitCode.OK if all_passed else ExitCode.CIRCUIT_BREAKER),
            "mode": "real-gpu",
            "real_gpu_verified": all_passed,
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "cuda": cuda_info,
            "server": {
                "host": handle.host,
                "port": handle.port,
                "health_http_status": health_status,
                "version": health_body.get("version", ""),
            },
            "services": services_report,
            "vram_lru_stress": vram_report,
        }
        if not all_passed:
            raise QualityGateError(
                f"Serving parity/VRAM gate failed: failed_services={failed_services}, "
                f"vram_passed={vram_passed}",
                agent_fix_hint=(
                    "Inspect per-service parity metrics and VRAM drift in details; align "
                    "preprocessing/dtype/seed between offline library and HTTP serving adapter."
                ),
                details=report,
            )
        return report


def _sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NaN/Inf/Path/NumPy values into strict RFC 8259 JSON values."""
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _write_report_file(output_path: Path, payload: dict[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json_value(payload)
    output_path.write_text(json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_serving_parity_suite.py",
        description="Offline-library vs loopback HTTP dervgen-serving parity & CUDA VRAM LRU suite.",
    )
    parser.add_argument(
        "--mode",
        choices=("real-gpu", "dry-run"),
        default="real-gpu",
        help="Execution mode: 'real-gpu' (strict CUDA + real weights) or 'dry-run' (CPU contract/wiring).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit pure machine-readable JSON to stdout.",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host for dervgen-serving (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=0,
        help="Loopback TCP port for dervgen-serving (default: 0 -> ephemeral free port).",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional file path to write JSON report.",
    )
    parser.add_argument(
        "--vram-cycles",
        type=int,
        default=3,
        help="Number of multi-model rotation cycles for VRAM LRU stress (default: 3).",
    )
    parser.add_argument(
        "--vram-budget-gb",
        type=float,
        default=None,
        help="Optional VRAMBudgetManager max_vram_gb override.",
    )
    parser.add_argument(
        "--cas-dir",
        default="",
        help="Optional override for serving CAS weight directory.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed shared across offline and HTTP runs (default: 42).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning deterministic Synapse ExitCode."""
    args = _build_arg_parser().parse_args(argv)
    cas_path = Path(args.cas_dir) if args.cas_dir else None
    output_path = Path(args.output) if args.output else None

    try:
        report = run_serving_parity_suite(
            mode=args.mode,
            host=args.host,
            port=int(args.port),
            cas_dir=cas_path,
            vram_cycles=int(args.vram_cycles),
            vram_budget_gb=args.vram_budget_gb,
            seed=int(args.seed),
        )
        exit_code = int(report.get("exit_code", ExitCode.OK))
    except SynapseError as exc:
        report = exc.to_json_dict()
        report["mode"] = str(args.mode)
        report["real_gpu_verified"] = False
        exit_code = int(exc.exit_code)
    except Exception as exc:
        report = {
            "status": "error",
            "exit_code": int(ExitCode.BACKEND_UNAVAILABLE),
            "error_type": type(exc).__name__,
            "mode": str(args.mode),
            "real_gpu_verified": False,
            "message": str(exc),
            "agent_fix_hint": (
                "Inspect unexpected exception in serving parity suite and verify runtime setup."
            ),
        }
        exit_code = int(ExitCode.BACKEND_UNAVAILABLE)

    if output_path is not None:
        _write_report_file(output_path, report)

    if args.json:
        sys.stdout.write(json.dumps(_sanitize_json_value(report), indent=2, allow_nan=False) + "\n")
    else:
        status_label = str(report.get("status", "unknown")).upper()
        sys.stdout.write(
            f"[serving-parity] mode={args.mode} status={status_label} "
            f"real_gpu_verified={report.get('real_gpu_verified', False)} "
            f"exit_code={exit_code}\n"
        )
        if report.get("status") != "ok":
            sys.stdout.write(f"  message: {report.get('message', '')}\n")
            if report.get("agent_fix_hint"):
                sys.stdout.write(f"  agent_fix_hint: {report['agent_fix_hint']}\n")
    sys.stdout.flush()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
