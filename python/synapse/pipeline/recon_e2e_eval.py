"""PLAN-0141 PR-141-06 & PLAN-M90 PR-M90-03: Stage 1->5 E2E-ReconRig-Bench Orchestrator.

Implements:
- Unified `e2e_eval_report_v1` JSON report + self-contained HTML summary generator
- Real live Stage 1->5 orchestration (`execute_live=True` or automatic when real mesh inputs are
  supplied without `stage_metrics_override`):
  - Stage 1 (`stage1_recon`): real surface Chamfer/HD95/F-Score/normal/IoU comparison
  - Stage 2 (`stage2_retopo`): intrinsic mesh topology & optional C++20 `aether_geo` quad-flow audit
  - Stage 3 (`stage3_bake`): real UV area distortion ratio & vertex normal contract audit
  - Stage 4 (`stage4_rig`): real JSON skeleton J2J comparison or `composable_human` LBS skinning +
    non-trivial stress-pose edge-stretch check
  - Stage 5 (`stage5_visual`): 4-view `SoftwareRasterizer` multi-view silhouette/SSIM/PSNR/depth/normal
    visual fidelity check
- Strict 5/5 stage coverage gate under default `require_all_stages=True` (eliminates 1/5 fake-green
  loophole; populates `missing_stages` and `ERR_INCOMPLETE_STAGES`)
- Explicit `execution_mode` tagging (`"live_pipeline"` | `"override_summary"` | `"unmeasured"`)
- Oracle Injection (`--oracle-injection none|stage1_gt|stage2_gt|stage3_gt|stage4_gt`)
  and Delta Attribution (`compute_delta_attribution`) isolating per-stage bottlenecks
- Anti-Cheat SHA-256 Collision Guard (NEG-141-08): raises `RewardHackingError` (`ExitCode=60`)
  if predicted output bytes collide with GT reference bytes when `oracle_injection == "none"`
- Zero fake-green / unmeasured-is-null invariant (R-GOV-03 / NEG-141-03)
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    QualityGateError,
    RewardHackingError,
)
from synapse.metrics.attribution import compute_delta_attribution

VALID_ORACLE_INJECTIONS: frozenset[str] = frozenset(
    {"none", "stage1_gt", "stage2_gt", "stage3_gt", "stage4_gt"}
)

VALID_SUITE_BUCKETS: frozenset[str] = frozenset({"E1", "E2", "E3", "E4"})

E2E_STAGE_KEYS: tuple[str, ...] = (
    "stage1_recon",
    "stage2_retopo",
    "stage3_bake",
    "stage4_rig",
    "stage5_visual",
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_gt_hash_anti_cheat(
    pred_path: Path | None,
    gt_path: Path | None,
    *,
    oracle_injection: str = "none",
    artifact_label: str = "mesh",
) -> dict[str, Any]:
    """NEG-141-08: Reject byte-identical copy of GT file unless oracle injection is active."""
    if pred_path is None or gt_path is None:
        return {"checked": False, "pred_sha256": None, "gt_sha256": None, "collision": False}
    if not pred_path.is_file():
        raise AssetNotFoundError(f"Predicted {artifact_label} not found: {pred_path}")
    if not gt_path.is_file():
        raise AssetNotFoundError(f"Ground-truth {artifact_label} not found: {gt_path}")

    pred_sha = sha256_file(pred_path)
    gt_sha = sha256_file(gt_path)
    collision = pred_sha == gt_sha
    if collision and oracle_injection == "none":
        raise RewardHackingError(
            f"ERR_GT_HASH_COLLISION: predicted {artifact_label} ({pred_path.name}) has identical "
            f"SHA-256 ({pred_sha[:16]}...) to ground-truth ({gt_path.name}) without --oracle-injection "
            "(NEG-141-08)",
            agent_fix_hint=(
                "Do not copy ground-truth files into predicted outputs. Pass --oracle-injection "
                "explicitly only for diagnostic Delta Attribution runs."
            ),
        )
    return {
        "checked": True,
        "pred_sha256": pred_sha,
        "gt_sha256": gt_sha,
        "collision": collision,
        "allowed_by_oracle_injection": collision and oracle_injection != "none",
    }


# compute_delta_attribution is canonically hosted in Tier-1 `synapse.metrics.attribution`
# (PLAN-0160 PR-160-10) and re-exported here for 100% backward compatibility.
__all__ = [
    "E2E_STAGE_KEYS",
    "VALID_ORACLE_INJECTIONS",
    "VALID_SUITE_BUCKETS",
    "E2EEvalRequest",
    "check_gt_hash_anti_cheat",
    "compute_delta_attribution",
    "render_e2e_html_report",
    "run_e2e_eval",
    "sha256_file",
]


@dataclass
class E2EEvalRequest:
    """Structured input contract for Stage 1->5 `E2E-ReconRig-Bench` evaluation."""

    task_id: str
    suite_bucket: str = "E2"
    model_id: str = "trellis2"
    oracle_injection: str = "none"
    pred_mesh_path: Path | None = None
    gt_mesh_path: Path | None = None
    pred_rig_path: Path | None = None
    gt_rig_path: Path | None = None
    stage_metrics_override: dict[str, dict[str, Any]] = field(default_factory=dict)
    oracle_injected_stage_scores: dict[str, float | None] | None = None
    output_dir: Path | None = None
    emit_html: bool = False
    fail_on_gate: bool = False
    execute_live: bool = False
    require_all_stages: bool = True
    input_views_dir: Path | None = None
    render_size: int = 96


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return max(0.0, min(1.0, float(value)))


def _score_stage(metrics: dict[str, Any] | None, *, passed_key: str = "passed") -> float | None:
    if metrics is None:
        return None
    if "score" in metrics and metrics["score"] is not None:
        return max(0.0, min(1.0, float(metrics["score"])))
    if passed_key in metrics and metrics[passed_key] is not None:
        return 1.0 if bool(metrics[passed_key]) else 0.0
    return None


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute area-weighted unit vertex normals for triangle mesh ``(V, 3), (F, 3)``."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    normals = np.zeros_like(v, dtype=np.float64)
    if len(f) == 0 or len(v) == 0:
        return normals.astype(np.float32)
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, f[:, 0], fn)
    np.add.at(normals, f[:, 1], fn)
    np.add.at(normals, f[:, 2], fn)
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(lens > 1e-12, normals / np.maximum(lens, 1e-12), np.array([0.0, 1.0, 0.0]))
    return normals.astype(np.float32)


def _load_glb_mesh_arrays(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Decode first mesh primitive's POSITION, INDICES, optional TEXCOORD_0 & NORMAL from a GLB."""
    raw = path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ContractValidationError(
            f"Invalid GLB binary header in '{path}'.",
            agent_fix_hint="Provide a valid glTF 2.0 .glb, Wavefront .obj, or NumPy .npz mesh.",
        )
    json_len, json_type = struct.unpack_from("<II", raw, 12)
    if json_type != 0x4E4F534A:
        raise ContractValidationError(f"GLB '{path}' missing JSON chunk.")
    gltf = json.loads(raw[20 : 20 + json_len].decode("utf-8"))
    bin_offset = 20 + json_len
    bin_bytes = b""
    if bin_offset + 8 <= len(raw):
        bin_len, bin_type = struct.unpack_from("<II", raw, bin_offset)
        if bin_type == 0x004E4942:
            bin_bytes = raw[bin_offset + 8 : bin_offset + 8 + bin_len]

    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    meshes = gltf.get("meshes", [])
    if not meshes or not meshes[0].get("primitives"):
        raise ContractValidationError(f"GLB '{path}' contains no mesh primitives.")

    comp_dtype = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    type_width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}

    def _read_accessor(acc_idx: int) -> np.ndarray:
        acc = accessors[acc_idx]
        bv = buffer_views[int(acc["bufferView"])]
        offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
        dtype = comp_dtype[int(acc["componentType"])]
        width = type_width[str(acc["type"])]
        count = int(acc["count"])
        stride = int(bv.get("byteStride", 0))
        elem_size = np.dtype(dtype).itemsize * width
        if stride and stride != elem_size:
            rows = [
                np.frombuffer(bin_bytes, dtype=dtype, count=width, offset=offset + i * stride)
                for i in range(count)
            ]
            arr = np.vstack(rows) if rows else np.zeros((0, width), dtype=dtype)
        else:
            arr = np.frombuffer(bin_bytes, dtype=dtype, count=count * width, offset=offset)
            if width > 1:
                arr = arr.reshape((count, width))
        return np.array(arr, copy=True)

    prim = meshes[0]["primitives"][0]
    attrs = prim.get("attributes", {})
    if "POSITION" not in attrs:
        raise ContractValidationError(f"GLB '{path}' primitive missing POSITION attribute.")
    verts = _read_accessor(int(attrs["POSITION"])).astype(np.float32)
    if "indices" in prim:
        idx = _read_accessor(int(prim["indices"])).astype(np.int32).reshape(-1)
        faces = idx[: (len(idx) // 3) * 3].reshape(-1, 3)
    else:
        n_tris = len(verts) // 3
        faces = np.arange(n_tris * 3, dtype=np.int32).reshape(-1, 3)
    uvs = (
        _read_accessor(int(attrs["TEXCOORD_0"])).astype(np.float32)
        if "TEXCOORD_0" in attrs
        else None
    )
    normals = _read_accessor(int(attrs["NORMAL"])).astype(np.float32) if "NORMAL" in attrs else None
    return verts, faces, uvs, normals


def _load_mesh_for_e2e(
    path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load real triangle mesh arrays ``(verts, faces, uvs, normals)`` from `.obj`, `.npz`, or `.glb`."""
    if not path.is_file():
        raise AssetNotFoundError(
            f"Mesh file not found for E2E live evaluation: {path}",
            agent_fix_hint="Provide an existing .obj, .npz, or .glb mesh path.",
        )
    suffix = path.suffix.lower()
    if suffix == ".obj":
        from synapse.render_core.mesh import load_obj

        mesh = load_obj(path)
        verts = np.asarray(mesh.vertices, dtype=np.float32)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        uvs = (
            np.asarray(mesh.uvs, dtype=np.float32)
            if mesh.uvs is not None and len(mesh.uvs) == len(verts)
            else None
        )
        normals = (
            np.asarray(mesh.normals, dtype=np.float32)
            if mesh.normals is not None and len(mesh.normals) == len(verts)
            else None
        )
        return verts, faces, uvs, normals
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "vertices" not in data.files or "faces" not in data.files:
                raise ContractValidationError(
                    f"Mesh NPZ '{path}' must define 'vertices' and 'faces' arrays.",
                    agent_fix_hint="Save mesh archives with np.savez(..., vertices=V, faces=F).",
                )
            verts = np.asarray(data["vertices"], dtype=np.float32)
            faces = np.asarray(data["faces"], dtype=np.int32)
            uvs = np.asarray(data["uvs"], dtype=np.float32) if "uvs" in data.files else None
            normals = (
                np.asarray(data["normals"], dtype=np.float32) if "normals" in data.files else None
            )
            return verts, faces, uvs, normals
    if suffix == ".glb":
        return _load_glb_mesh_arrays(path)
    raise ContractValidationError(
        f"Unsupported mesh extension {suffix!r} for E2E live evaluation: '{path}'.",
        agent_fix_hint="Provide a .obj, .npz, or .glb mesh file.",
    )


def _evaluate_live_stage1_recon(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    gt_v: np.ndarray,
    gt_f: np.ndarray,
) -> dict[str, Any]:
    """Stage 1: real surface reconstruction fidelity (Chamfer, HD95, F-Score, Normal, IoU)."""
    from synapse.metrics.recon_fidelity import compute_surface_comparison_metrics

    surf = compute_surface_comparison_metrics(
        pred_v, pred_f, gt_v, gt_f, n_samples=2048, seed=42, voxel_res=24
    )
    cd_mm = float(surf["sim3_chamfer_mm"])
    f2 = float(surf["f_score_2pct"])
    ncos = float(surf["normal_consistency_cos"])
    viou = float(surf["volumetric_iou_3d"])
    cd_term = _clamp01(1.0 - cd_mm / 50.0) if math.isfinite(cd_mm) else 0.0
    score = _clamp01(0.45 * f2 + 0.30 * ncos + 0.15 * cd_term + 0.10 * viou)
    passed = bool(math.isfinite(cd_mm) and score >= 0.70)
    failure_codes = [] if passed else ["FAIL_STAGE1_RECON_SURFACE_FIDELITY"]
    return {
        "passed": passed,
        "score": round(score, 6),
        "failure_codes": failure_codes,
        "pred_vertices": len(pred_v),
        "pred_faces": len(pred_f),
        **surf,
    }


def _evaluate_live_stage2_retopo(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    pred_mesh_path: Path,
    gt_mesh_path: Path | None,
) -> dict[str, Any]:
    """Stage 2: real intrinsic topology quality + optional C++20 `aether_geo` quad-flow audit."""
    from synapse.metrics.recon_fidelity import compute_intrinsic_mesh_quality

    qual = compute_intrinsic_mesh_quality(
        np.asarray(pred_v, dtype=np.float64),
        np.asarray(pred_f, dtype=np.int64),
        topology_policy="strict",
    )
    edges = np.vstack([pred_f[:, [0, 1]], pred_f[:, [1, 2]], pred_f[:, [2, 0]]])
    edge_lens = np.linalg.norm(
        pred_v[edges[:, 1]].astype(np.float64) - pred_v[edges[:, 0]].astype(np.float64),
        axis=1,
    )
    mean_el = float(np.mean(edge_lens)) if len(edge_lens) > 0 else 0.0
    edge_len_cv = float(np.std(edge_lens) / max(mean_el, 1e-8)) if len(edge_lens) > 0 else 1.0

    non_degen = _clamp01(1.0 - float(qual.get("degenerate_face_ratio", 0.0)))
    is_manifold = 1.0 if float(qual.get("is_manifold", 0.0)) >= 0.5 else 0.0
    manifold_ratio = float(qual.get("manifold_edge_ratio", is_manifold))
    reg_term = _clamp01(1.0 - min(edge_len_cv, 1.0) * 0.35)

    quad_diag: dict[str, Any] = {}
    quad_backend = "intrinsic_topology"
    if pred_mesh_path.suffix.lower() in (".obj", ".glb"):
        try:
            from synapse.metrics.edge_flow import evaluate_quad_flow_metrics

            qrep = evaluate_quad_flow_metrics(pred_mesh_path, gt_mesh_path)
            quad_diag = {
                "quad_ratio": float(qrep.get("quad_ratio", 0.0)),
                "edge_flow_cosine": qrep.get("edge_flow_cosine"),
                "flow_alignment_score": float(qrep.get("flow_alignment_score", 0.0)),
            }
            quad_backend = "aether_geo_cpp20"
        except (BackendUnavailableError, AttributeError, RuntimeError, ValueError, OSError):
            quad_backend = "intrinsic_topology"

    score = _clamp01(0.45 * manifold_ratio + 0.35 * non_degen + 0.20 * reg_term)
    passed = bool(score >= 0.70 and non_degen >= 0.90)
    failure_codes = [] if passed else ["FAIL_STAGE2_RETOPO_TOPOLOGY"]
    return {
        "passed": passed,
        "score": round(score, 6),
        "failure_codes": failure_codes,
        "quad_flow_backend": quad_backend,
        "edge_length_cv": round(edge_len_cv, 5),
        "intrinsic_quality": qual,
        **quad_diag,
    }


def _evaluate_live_stage3_bake(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    pred_uv: np.ndarray | None,
    pred_n: np.ndarray | None,
) -> dict[str, Any]:
    """Stage 3: real UV area distortion ratio and unit-normal baking integrity check."""
    from synapse.metrics.roundtrip import compute_uv_area_distortion_ratio

    uv_source = "mesh_uvs"
    uv_faces_eval: np.ndarray | None = None
    uvs_eval = pred_uv
    if uvs_eval is None or len(uvs_eval) != len(pred_v):
        # Deterministic seam-free triplanar (box) UV projection per triangle
        uv_source = "triplanar_projection"
        v64 = np.asarray(pred_v, dtype=np.float64)
        f64 = np.asarray(pred_f, dtype=np.int64)
        v_min = np.min(v64, axis=0)
        extent = max(float(np.max(np.max(v64, axis=0) - v_min)), 1e-6)
        tri_v = (v64[f64] - v_min[None, None, :]) / extent  # (F, 3, 3)
        fn = np.cross(tri_v[:, 1, :] - tri_v[:, 0, :], tri_v[:, 2, :] - tri_v[:, 0, :])
        dom_axis = np.argmax(np.abs(fn), axis=1)  # (F,)
        tri_uv = np.empty((len(f64), 3, 2), dtype=np.float64)
        m_x = dom_axis == 0
        m_y = dom_axis == 1
        m_z = dom_axis == 2
        if np.any(m_x):
            tri_uv[m_x, :, 0] = tri_v[m_x, :, 1]
            tri_uv[m_x, :, 1] = tri_v[m_x, :, 2]
        if np.any(m_y):
            tri_uv[m_y, :, 0] = tri_v[m_y, :, 0]
            tri_uv[m_y, :, 1] = tri_v[m_y, :, 2]
        if np.any(m_z):
            tri_uv[m_z, :, 0] = tri_v[m_z, :, 0]
            tri_uv[m_z, :, 1] = tri_v[m_z, :, 1]
        uvs_eval = tri_uv.reshape(-1, 2)
        uv_faces_eval = np.arange(len(f64) * 3, dtype=np.int64).reshape(-1, 3)

    uv_dist = float(
        compute_uv_area_distortion_ratio(pred_v, pred_f, uvs_eval, uv_faces=uv_faces_eval)
    )
    normals = (
        np.asarray(pred_n, dtype=np.float64)
        if pred_n is not None and len(pred_n) == len(pred_v)
        else _compute_vertex_normals(pred_v, pred_f).astype(np.float64)
    )
    n_lens = np.linalg.norm(normals, axis=1)
    normal_unit_err = float(np.mean(np.abs(n_lens - 1.0))) if len(n_lens) > 0 else 1.0

    # Mild penalty for cylindrical fallback; isometric UVs (ratio ~ 1.0) score near 1.0
    uv_term = _clamp01(1.0 - max(0.0, uv_dist - 1.0) / 8.0) if math.isfinite(uv_dist) else 0.0
    nrm_term = _clamp01(1.0 - normal_unit_err * 5.0)
    score = _clamp01(0.65 * uv_term + 0.35 * nrm_term)
    passed = bool(math.isfinite(uv_dist) and score >= 0.70)
    failure_codes = [] if passed else ["FAIL_STAGE3_BAKE_UV_NORMAL"]
    return {
        "passed": passed,
        "score": round(score, 6),
        "failure_codes": failure_codes,
        "uv_source": uv_source,
        "uv_area_distortion_ratio": round(uv_dist, 5) if math.isfinite(uv_dist) else None,
        "normal_unit_err": round(normal_unit_err, 6),
    }


def _evaluate_live_stage4_rig(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    pred_rig_path: Path | None,
    gt_rig_path: Path | None,
) -> dict[str, Any]:
    """Stage 4: real JSON skeleton J2J check or `composable_human` LBS skinning + stress-pose."""
    if (
        pred_rig_path is not None
        and gt_rig_path is not None
        and pred_rig_path.suffix.lower() == ".json"
    ):
        pred_rig = json.loads(pred_rig_path.read_text(encoding="utf-8"))
        gt_rig = json.loads(gt_rig_path.read_text(encoding="utf-8"))
        p_joints = pred_rig.get("joints", [])
        g_joints = gt_rig.get("joints", [])
        p_map = {
            str(j["name"]): np.asarray(j["position"], dtype=np.float64)
            for j in p_joints
            if "name" in j and "position" in j
        }
        g_map = {
            str(j["name"]): np.asarray(j["position"], dtype=np.float64)
            for j in g_joints
            if "name" in j and "position" in j
        }
        common = sorted(set(p_map).intersection(g_map))
        if not common:
            return {
                "passed": False,
                "score": 0.0,
                "failure_codes": ["FAIL_STAGE4_RIG_NO_MATCHED_JOINTS"],
                "rig_eval_mode": "json_skeleton",
                "matched_joints": 0,
            }
        dists = [float(np.linalg.norm(p_map[k] - g_map[k])) for k in common]
        bbox_diag = max(
            float(np.linalg.norm(np.max(pred_v, axis=0) - np.min(pred_v, axis=0))), 1e-4
        )
        cd_j2j = float(np.mean(dists))
        norm_j2j = cd_j2j / bbox_diag
        mapping_rate = len(common) / max(len(g_map), 1)
        score = _clamp01(0.55 * _clamp01(1.0 - norm_j2j / 0.10) + 0.45 * mapping_rate)
        passed = bool(score >= 0.70 and mapping_rate >= 0.80)
        return {
            "passed": passed,
            "score": round(score, 6),
            "failure_codes": [] if passed else ["FAIL_STAGE4_RIG_SKELETON_DRIFT"],
            "rig_eval_mode": "json_skeleton",
            "matched_joints": len(common),
            "mapping_rate": round(mapping_rate, 5),
            "cd_j2j": round(cd_j2j, 6),
        }

    # Auto-rig via composable_human LBS skinning + real non-trivial 20-deg stress-pose stretch probe
    from synapse.recon._human_rig import (
        build_default_humanoid_skeleton,
        compute_rigid_humanoid_skinning,
    )

    skeleton = build_default_humanoid_skeleton()
    bone_idx, bone_w = compute_rigid_humanoid_skinning(pred_v, num_joints=len(skeleton))
    w_sums = np.sum(bone_w, axis=1)
    max_w_err = float(np.max(np.abs(w_sums - 1.0))) if len(w_sums) > 0 else 1.0
    max_k = int(np.max(np.sum(bone_w > 1e-6, axis=1))) if len(bone_w) > 0 else 0
    weights_valid = bool(
        np.all(np.isfinite(bone_w))
        and max_w_err < 1e-4
        and max_k <= 4
        and len(bone_idx) == len(pred_v)
    )

    # Apply real smooth 20-deg upper-body twist around mesh Y-axis weighted by upper-body joints
    v64 = np.asarray(pred_v, dtype=np.float64)
    y_min = float(np.min(v64[:, 1]))
    y_span = max(float(np.max(v64[:, 1]) - y_min), 1e-6)
    pivot = np.mean(v64, axis=0)
    upper_w = np.clip((v64[:, 1] - y_min) / y_span, 0.0, 1.0)
    angles = np.deg2rad(20.0) * upper_w
    ca = np.cos(angles)
    sa = np.sin(angles)
    rel = v64 - pivot[None, :]
    posed = v64.copy()
    posed[:, 0] = pivot[0] + rel[:, 0] * ca - rel[:, 2] * sa
    posed[:, 2] = pivot[2] + rel[:, 0] * sa + rel[:, 2] * ca

    edges = np.vstack([pred_f[:, [0, 1]], pred_f[:, [1, 2]], pred_f[:, [2, 0]]])
    rest_len = np.linalg.norm(v64[edges[:, 1]] - v64[edges[:, 0]], axis=1)
    posed_len = np.linalg.norm(posed[edges[:, 1]] - posed[edges[:, 0]], axis=1)
    valid_e = rest_len > 1e-7
    stretch_ratios = (
        posed_len[valid_e] / rest_len[valid_e] if np.any(valid_e) else np.ones(1, dtype=np.float64)
    )
    stress_p95 = float(np.percentile(stretch_ratios, 95))
    disp_ratio = float(
        np.mean(np.linalg.norm(posed - v64, axis=1))
        / max(float(np.linalg.norm(np.max(v64, axis=0) - np.min(v64, axis=0))), 1e-6)
    )

    stretch_term = _clamp01(1.0 - max(0.0, abs(stress_p95 - 1.0)) / 0.35)
    score = _clamp01(0.50 * (1.0 if weights_valid else 0.0) + 0.50 * stretch_term)
    passed = bool(weights_valid and stress_p95 <= 1.35 and disp_ratio > 1e-4 and score >= 0.70)
    failure_codes = [] if passed else ["FAIL_STAGE4_RIG_SKINNING_OR_STRESS"]
    return {
        "passed": passed,
        "score": round(score, 6),
        "failure_codes": failure_codes,
        "rig_eval_mode": "composable_human_lbs_stress",
        "num_joints": len(skeleton),
        "max_weight_sum_err": round(max_w_err, 6),
        "max_influences_per_vertex": max_k,
        "stress_edge_stretch_p95": round(stress_p95, 5),
        "stress_mean_disp_ratio": round(disp_ratio, 6),
    }


def _evaluate_live_stage5_visual(
    pred_v: np.ndarray,
    pred_f: np.ndarray,
    pred_n: np.ndarray | None,
    gt_v: np.ndarray,
    gt_f: np.ndarray,
    gt_n: np.ndarray | None,
    *,
    render_size: int = 96,
) -> dict[str, Any]:
    """Stage 5: 4-view `SoftwareRasterizer` visual & geometric parity evaluation."""
    from synapse.metrics.recon_fidelity import compute_novel_view_visual_metrics
    from synapse.render_core.camera import _make_camera
    from synapse.render_core.rasterizer import SoftwareRasterizer

    size = max(32, int(render_size))
    rast = SoftwareRasterizer(width=size, height=size)
    pn = (
        pred_n
        if pred_n is not None and len(pred_n) == len(pred_v)
        else _compute_vertex_normals(pred_v, pred_f)
    )
    gn = (
        gt_n if gt_n is not None and len(gt_n) == len(gt_v) else _compute_vertex_normals(gt_v, gt_f)
    )

    g_min = np.min(gt_v.astype(np.float64), axis=0)
    g_max = np.max(gt_v.astype(np.float64), axis=0)
    center = 0.5 * (g_min + g_max)
    radius = max(0.5 * float(np.linalg.norm(g_max - g_min)), 0.1)
    cam_dist = 2.6 * radius

    pred_rgbs: list[np.ndarray] = []
    gt_rgbs: list[np.ndarray] = []
    pred_masks: list[np.ndarray] = []
    gt_masks: list[np.ndarray] = []
    pred_depths: list[np.ndarray] = []
    gt_depths: list[np.ndarray] = []
    pred_normals: list[np.ndarray] = []
    gt_normals: list[np.ndarray] = []

    for az_deg in (0.0, 90.0, 180.0, 270.0):
        az = math.radians(az_deg)
        eye = center + np.array([cam_dist * math.sin(az), 0.25 * radius, cam_dist * math.cos(az)])
        cam = _make_camera(
            eye,
            center,
            width=size,
            height=size,
            fov_deg=45.0,
            z_near=0.01,
            z_far=max(50.0, cam_dist * 10.0),
        )
        pf_frame = rast.render(
            pred_v.astype(np.float32),
            pred_f.astype(np.int32),
            pn.astype(np.float32),
            cam,
            entity_name="pred",
        )
        gf_frame = rast.render(
            gt_v.astype(np.float32),
            gt_f.astype(np.int32),
            gn.astype(np.float32),
            cam,
            entity_name="gt",
        )
        p_rad = (
            np.asarray(pf_frame.direct_radiance, dtype=np.float32)
            if pf_frame.direct_radiance is not None
            else np.zeros((size, size, 3), dtype=np.float32)
        )
        g_rad = (
            np.asarray(gf_frame.direct_radiance, dtype=np.float32)
            if gf_frame.direct_radiance is not None
            else np.zeros((size, size, 3), dtype=np.float32)
        )
        p_wn = (
            np.asarray(pf_frame.world_normal, dtype=np.float32)
            if pf_frame.world_normal is not None
            else np.zeros((size, size, 3), dtype=np.float32)
        )
        g_wn = (
            np.asarray(gf_frame.world_normal, dtype=np.float32)
            if gf_frame.world_normal is not None
            else np.zeros((size, size, 3), dtype=np.float32)
        )
        pred_rgbs.append(np.clip(p_rad, 0.0, 1.0))
        gt_rgbs.append(np.clip(g_rad, 0.0, 1.0))
        pred_masks.append((pf_frame.depth > 0.0).astype(np.float32))
        gt_masks.append((gf_frame.depth > 0.0).astype(np.float32))
        pred_depths.append(pf_frame.depth)
        gt_depths.append(gf_frame.depth)
        pred_normals.append(p_wn)
        gt_normals.append(g_wn)

    vis = compute_novel_view_visual_metrics(
        pred_rgbs,
        gt_rgbs,
        pred_masks,
        gt_masks,
        pred_depths=pred_depths,
        gt_depths=gt_depths,
        pred_normals=pred_normals,
        gt_normals=gt_normals,
    )
    sil = float(vis.get("novel_silhouette_iou", 0.0))
    ssim_val = float(vis.get("novel_ssim", 0.0))
    psnr_val = float(vis.get("novel_psnr_db", 0.0))
    n_err = float(vis.get("novel_normal_err_deg", 90.0))
    score = _clamp01(
        0.40 * sil
        + 0.35 * ssim_val
        + 0.15 * _clamp01(psnr_val / 35.0)
        + 0.10 * _clamp01(1.0 - n_err / 60.0)
    )
    passed = bool(score >= 0.70 and sil >= 0.65)
    failure_codes = [] if passed else ["FAIL_STAGE5_VISUAL_PARITY"]
    return {
        "passed": passed,
        "score": round(score, 6),
        "failure_codes": failure_codes,
        "renderer": "SoftwareRasterizer",
        "num_views": 4,
        "render_size": size,
        **vis,
    }


def _execute_live_stages(req: E2EEvalRequest) -> dict[str, dict[str, Any]]:
    """Run live Stage 1->5 evaluation pipelines directly on real mesh/rig inputs."""
    if req.pred_mesh_path is None:
        raise AssetNotFoundError(
            f"Live E2E evaluation for task '{req.task_id}' requires --pred-mesh.",
            agent_fix_hint="Pass --pred-mesh <path.obj|.npz|.glb> and --gt-mesh <path> for live Stage 1->5 evaluation.",
        )
    if req.gt_mesh_path is None:
        raise AssetNotFoundError(
            f"Live E2E evaluation for task '{req.task_id}' requires --gt-mesh.",
            agent_fix_hint="Pass --gt-mesh <path.obj|.npz|.glb> alongside --pred-mesh for live Stage 1->5 evaluation.",
        )

    pred_v, pred_f, pred_uv, pred_n = _load_mesh_for_e2e(req.pred_mesh_path)
    gt_v, gt_f, _gt_uv, gt_n = _load_mesh_for_e2e(req.gt_mesh_path)

    return {
        "stage1_recon": _evaluate_live_stage1_recon(pred_v, pred_f, gt_v, gt_f),
        "stage2_retopo": _evaluate_live_stage2_retopo(
            pred_v, pred_f, req.pred_mesh_path, req.gt_mesh_path
        ),
        "stage3_bake": _evaluate_live_stage3_bake(pred_v, pred_f, pred_uv, pred_n),
        "stage4_rig": _evaluate_live_stage4_rig(pred_v, pred_f, req.pred_rig_path, req.gt_rig_path),
        "stage5_visual": _evaluate_live_stage5_visual(
            pred_v,
            pred_f,
            pred_n,
            gt_v,
            gt_f,
            gt_n,
            render_size=req.render_size,
        ),
    }


def render_e2e_html_report(report: dict[str, Any]) -> str:
    """Render a self-contained HTML summary report from an `e2e_eval_report_v1` payload."""
    rows: list[str] = []
    for stage_key, stage_data in report.get("stages", {}).items():
        status_txt = "UNMEASURED"
        score_txt = "null"
        if isinstance(stage_data, dict) and stage_data.get("measured"):
            status_txt = "PASS" if stage_data.get("passed") else "FAIL"
            sc = stage_data.get("score")
            score_txt = f"{sc:.4f}" if isinstance(sc, (int, float)) else "null"
        rows.append(
            f"<tr><td>{html.escape(stage_key)}</td><td>{html.escape(status_txt)}</td>"
            f"<td>{html.escape(score_txt)}</td></tr>"
        )
    verdict = "PASS" if report.get("passed") else "FAIL"
    bottleneck = report.get("delta_attribution", {}).get("dominant_bottleneck_stage") or "none"
    exec_mode = report.get("execution_mode", "override_summary")
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>E2E-ReconRig-Bench Report: {html.escape(str(report.get('task_id', '')))}</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:2rem;}"
        "table{border-collapse:collapse;width:100%;max-width:720px;}"
        "th,td{border:1px solid #ccc;padding:8px;text-align:left;}</style></head><body>"
        f"<h1>E2E-ReconRig-Bench ({html.escape(str(report.get('schema_version')))}): {html.escape(verdict)}</h1>"
        f"<p>Task: <code>{html.escape(str(report.get('task_id')))}</code> | "
        f"Mode: <code>{html.escape(str(exec_mode))}</code> | "
        f"Bucket: <code>{html.escape(str(report.get('suite_bucket')))}</code> | "
        f"Model: <code>{html.escape(str(report.get('model_id')))}</code> | "
        f"Oracle Injection: <code>{html.escape(str(report.get('oracle_injection')))}</code> | "
        f"Bottleneck: <code>{html.escape(str(bottleneck))}</code></p>"
        "<table><thead><tr><th>Stage</th><th>Status</th><th>Score</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></body></html>\n"
    )


def run_e2e_eval(req: E2EEvalRequest) -> dict[str, Any]:
    """Execute Stage 1->5 evaluation with anti-cheat hash guard and Delta Attribution."""
    if req.oracle_injection not in VALID_ORACLE_INJECTIONS:
        raise ContractValidationError(
            f"Unsupported --oracle-injection value: {req.oracle_injection!r}",
            agent_fix_hint=f"Choose one of: {sorted(VALID_ORACLE_INJECTIONS)}",
        )
    if req.suite_bucket not in VALID_SUITE_BUCKETS:
        raise ContractValidationError(
            f"Unsupported suite bucket: {req.suite_bucket!r}",
            agent_fix_hint=f"Choose one of: {sorted(VALID_SUITE_BUCKETS)}",
        )

    # Anti-cheat SHA-256 collision guards (NEG-141-08)
    mesh_cheat = check_gt_hash_anti_cheat(
        req.pred_mesh_path,
        req.gt_mesh_path,
        oracle_injection=req.oracle_injection,
        artifact_label="mesh",
    )
    rig_cheat = check_gt_hash_anti_cheat(
        req.pred_rig_path,
        req.gt_rig_path,
        oracle_injection=req.oracle_injection,
        artifact_label="rig",
    )

    overrides = dict(req.stage_metrics_override or {})
    auto_live = not overrides and req.pred_mesh_path is not None and req.gt_mesh_path is not None
    if req.execute_live or auto_live:
        live_metrics = _execute_live_stages(req)
        # Allow explicit overrides to augment/override individual live stages if both supplied
        stage_inputs: dict[str, dict[str, Any]] = {**live_metrics, **overrides}
        execution_mode = "live_pipeline"
    elif overrides:
        stage_inputs = overrides
        execution_mode = "override_summary"
    else:
        stage_inputs = {}
        execution_mode = "unmeasured"

    stages: dict[str, dict[str, Any]] = {}
    stage_scores: dict[str, float | None] = {}
    failure_codes: list[str] = []

    for sk in E2E_STAGE_KEYS:
        raw = stage_inputs.get(sk)
        if raw is None:
            # R-GOV-03: unmeasured stages MUST remain null, never coerced to 0 or PASS.
            stages[sk] = {
                "measured": False,
                "passed": None,
                "score": None,
                "metrics": None,
                "failure_codes": [],
            }
            stage_scores[sk] = None
            continue

        sc = _score_stage(raw)
        passed = bool(raw.get("passed", sc is not None and sc >= 0.70))
        f_codes = list(raw.get("failure_codes", []))
        if not passed and not f_codes:
            f_codes.append(f"FAIL_{sk.upper()}")
        failure_codes.extend(f_codes)
        stages[sk] = {
            "measured": True,
            "passed": passed,
            "score": sc,
            "metrics": dict(raw),
            "failure_codes": f_codes,
        }
        stage_scores[sk] = sc

    missing_stages = [sk for sk in E2E_STAGE_KEYS if not stages[sk]["measured"]]
    measured_scores = [v for v in stage_scores.values() if v is not None]
    if not measured_scores:
        failure_codes.append("ERR_NO_MEASURED_STAGES")
    if req.require_all_stages and missing_stages:
        failure_codes.append("ERR_INCOMPLETE_STAGES")

    composite_score: float | None = (
        round(sum(measured_scores) / len(measured_scores), 6) if measured_scores else None
    )
    passed = len(failure_codes) == 0 and composite_score is not None and composite_score >= 0.70
    if not passed:
        composite_score = 0.0 if measured_scores else None

    delta_attr = compute_delta_attribution(stage_scores, req.oracle_injected_stage_scores)

    measured_count = len(E2E_STAGE_KEYS) - len(missing_stages)
    report: dict[str, Any] = {
        "schema_version": "e2e_eval_report_v1",
        "plan": "PLAN-0141",
        "task_id": req.task_id,
        "suite_bucket": req.suite_bucket,
        "model_id": req.model_id,
        "execution_mode": execution_mode,
        "require_all_stages": bool(req.require_all_stages),
        "measured_stage_count": measured_count,
        "total_stage_count": len(E2E_STAGE_KEYS),
        "coverage_ratio": round(measured_count / len(E2E_STAGE_KEYS), 4),
        "missing_stages": missing_stages,
        "oracle_injection": req.oracle_injection,
        "anti_cheat": {
            "mesh": mesh_cheat,
            "rig": rig_cheat,
        },
        "stages": stages,
        "delta_attribution": delta_attr,
        "composite_score": composite_score,
        "passed": passed,
        "failure_codes": failure_codes,
    }

    if req.output_dir is not None:
        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / f"{req.task_id}_e2e_eval_report_v1.json"
        json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_json_path"] = str(json_path)
        if req.emit_html:
            html_path = out_dir / f"{req.task_id}_e2e_eval_report.html"
            html_path.write_text(render_e2e_html_report(report), encoding="utf-8")
            report["report_html_path"] = str(html_path)

    if req.fail_on_gate and not passed:
        raise QualityGateError(
            f"E2E-ReconRig-Bench gate failed for task '{req.task_id}': {failure_codes}",
            agent_fix_hint="Inspect delta_attribution.dominant_bottleneck_stage, missing_stages, and stage failure_codes.",
        )

    return report
