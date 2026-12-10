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

import importlib
import importlib.util
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]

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
