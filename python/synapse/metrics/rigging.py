"""PLAN-0141 PR-141-05: C++20-backed skeletal accuracy, skin-weight, Stress-Pose & anima wrappers.

Zero imperative Python loops (R-PY-01 / NEG-141-04): all skeletal Hungarian matching,
CD-J2J/J2B/B2B, skin-weight health, 4-Pose/E3 local-bone-frame Jacobian stress deformation,
and static posed-mesh baking delegate directly to compiled C++20 `aether_geo` and `anima_rig_eval`.
"""

from __future__ import annotations

import importlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from synapse.errors import BackendUnavailableError


def _require_aether_geo() -> Any:
    try:
        return importlib.import_module("aether_geo")
    except ImportError as exc:
        raise BackendUnavailableError(
            f"Compiled C++20 aether_geo extension is required for rigging metrics: {exc}",
            agent_fix_hint="Build //python:aether_geo in dervgen/aether and add to PYTHONPATH.",
        ) from exc


def canonicalize_humanoid_bone_name(raw_name: str) -> str:
    """Map raw Mixamo/SMPL/VRM/UniRig joint name to canonical DervGen 15+2 humanoid bone name."""
    ag = _require_aether_geo()
    return str(ag.canonicalize_humanoid_bone_name(str(raw_name)))


def evaluate_skeleton_metrics(
    pred_skeleton: Any,
    gt_skeleton: Any,
    *,
    bbox_diagonal: float = 0.0,
    match_radius_ratio: float = 0.05,
    require_full_humanoid_mapping: bool = True,
    bone_segment_samples: int = 16,
) -> dict[str, Any]:
    """Evaluate skeleton tree validity, 15-bone mapping, Joint P/R, CD-J2J/J2B/B2B via C++ aether_geo."""
    ag = _require_aether_geo()
    rep = dict(
        ag.evaluate_skeleton_accuracy(
            pred_skeleton,
            gt_skeleton,
            bbox_diagonal=float(bbox_diagonal),
            match_radius_ratio=float(match_radius_ratio),
            require_full_humanoid_mapping=bool(require_full_humanoid_mapping),
            bone_segment_samples=int(bone_segment_samples),
        )
    )
    rep["metrics_backend"] = "aether_geo_cpp20"
    return rep


def evaluate_skin_weight_metrics(
    vertices: Any,
    faces: Any,
    bone_indices: Any,
    bone_weights: Any,
    *,
    gt_bone_indices: Any = None,
    gt_bone_weights: Any = None,
) -> dict[str, Any]:
    """Evaluate skin-weight sparsity (K<=4), normalization, optional L1 & smoothness (NEG-141-05)."""
    ag = _require_aether_geo()
    rep = dict(
        ag.evaluate_skin_weights(
            vertices,
            faces,
            bone_indices,
            bone_weights,
            gt_bone_indices=gt_bone_indices,
            gt_bone_weights=gt_bone_weights,
        )
    )
    rep["metrics_backend"] = "aether_geo_cpp20"
    return rep


def evaluate_stress_pose_metrics(
    vertices: Any,
    faces: Any,
    bone_indices: Any,
    bone_weights: Any,
    skeleton: Any,
    *,
    mode: str = "humanoid_4pose",
    custom_poses: list[dict[str, Any]] | None = None,
    bone_capsule_radii: Any = None,
    max_edge_stretch_limit: float = 1.35,
    min_triangle_area: float = 1e-10,
    min_nontrivial_angle_deg: float = 20.0,
    min_nontrivial_disp_ratio: float = 1e-4,
) -> dict[str, Any]:
    """Evaluate 4-Pose humanoid (E2) or general articulated (E3) Jacobian Stress-Pose (G141-09, NEG-141-09)."""
    ag = _require_aether_geo()
    rep = dict(
        ag.evaluate_rig_stress_deformation(
            vertices,
            faces,
            bone_indices,
            bone_weights,
            skeleton,
            mode=str(mode),
            custom_poses=custom_poses,
            bone_capsule_radii=bone_capsule_radii,
            max_edge_stretch_limit=float(max_edge_stretch_limit),
            min_triangle_area=float(min_triangle_area),
            min_nontrivial_angle_deg=float(min_nontrivial_angle_deg),
            min_nontrivial_disp_ratio=float(min_nontrivial_disp_ratio),
        )
    )
    rep["metrics_backend"] = "aether_geo_cpp20"
    return rep


def bake_static_posed_mesh(
    vertices: Any,
    faces: Any,
    bone_indices: Any,
    bone_weights: Any,
    skeleton: Any,
    pose: dict[str, Any],
    *,
    normals: Any = None,
    uvs: Any = None,
) -> dict[str, Any]:
    """Bake a single posed mesh with recomputed outward unit normals via C++ aether_geo for Stage 5."""
    ag = _require_aether_geo()
    return dict(
        ag.deform_skinned_mesh_for_pose(
            vertices,
            faces,
            bone_indices,
            bone_weights,
            skeleton,
            pose,
            normals=normals,
            uvs=uvs,
        )
    )


def run_anima_rig_eval(
    rig_glb_path: str | Path,
    clips_manifest_path: str | Path,
    *,
    anima_rig_eval_bin: str | Path | None = None,
    min_mapping_rate: float = 0.85,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Invoke headless C++ `//tools:anima_rig_eval` CLI and return parsed `anima_rig_eval_v1` JSON."""
    bin_path = (
        Path(anima_rig_eval_bin)
        if anima_rig_eval_bin is not None
        else Path(shutil.which("anima_rig_eval") or "")
    )
    if not bin_path.is_file():
        raise BackendUnavailableError(
            f"Headless anima_rig_eval binary not found: {bin_path}",
            agent_fix_hint="Build //tools:anima_rig_eval in dervgen/anima or pass anima_rig_eval_bin.",
        )
    cmd = [
        str(bin_path),
        "--rig",
        str(rig_glb_path),
        "--clips-manifest",
        str(clips_manifest_path),
        "--min-mapping-rate",
        str(float(min_mapping_rate)),
        "--json",
    ]
    proc = subprocess.run(  # noqa: S603
        cmd,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    stdout = proc.stdout.strip()
    if not stdout.startswith("{"):
        raise RuntimeError(
            f"anima_rig_eval exited with {proc.returncode} and non-JSON stdout: {proc.stderr.strip()[:300]}"
        )
    report = json.loads(stdout)
    report["process_exit_code"] = int(proc.returncode)
    return dict(report)
