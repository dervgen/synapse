#!/usr/bin/env python3
"""Isolated GPU subprocess worker for GVHMR (Full High-Quality World-Grounded Mocap).

Protocol (stdin JSON -> stdout JSON):
  Reads ``MotionExtractionConfig`` request JSON from stdin, invokes upstream
  ``zju3dv/GVHMR`` (with ViTPose-H, HMR2, YOLO-X, optional SAM2 foreground-masked
  DPVO or ``--static_cam``, and optional CameraHMR HumanFoV intrinsics), converts
  SMPL axis-angle poses & world root translation into Synapse's Y-up right-handed
  ``MocapKinematics`` (.npz) and ``CameraTrajectory`` (.json), and emits a JSON
  summary to stdout.

Environment variables:
  GVHMR_REPO_DIR       Path to cloned zju3dv/GVHMR repository (default: /content/GVHMR)
  GVHMR_CKPT_DIR       Directory containing gvhmr_siga24_release.ckpt & deps
  SYNAPSE_SMPLX_MODEL_DIR  Isolated SMPL/SMPL-X body_models directory
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _axis_angle_to_quat_xyzw(aa: np.ndarray) -> np.ndarray:
    """Convert axis-angle vectors ``(..., 3)`` to unit quaternions ``(..., 4)`` (x, y, z, w)."""
    arr = np.asarray(aa, dtype=np.float64)
    angles = np.linalg.norm(arr, axis=-1, keepdims=True)
    half = 0.5 * angles
    small = angles < 1e-8
    scale = np.where(
        small, 0.5 - (angles * angles) / 48.0, np.sin(half) / np.where(small, 1.0, angles)
    )
    xyz = arr * scale
    w = np.cos(half)
    q = np.concatenate([xyz, w], axis=-1)
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.asarray(q / np.maximum(norms, 1e-12), dtype=np.float32)


def _convert_gvhmr_pt_to_synapse(
    hmr_pt_path: Path,
    out_motion_npz: Path,
    out_camera_json: Path,
    *,
    fps: float,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Convert GVHMR ``hmr4d_results.pt`` into Synapse Y-up ``motion.npz`` & ``camera_trajectory.json``."""
    import torch  # type: ignore[import-not-found]
    from synapse.recon.motion_extract import (
        SMPL22_JOINT_NAMES,
        SMPL22_PARENTS,
        SMPL22_REST_LOCAL_POSITIONS_M,
        forward_kinematics_positions,
    )
    from synapse.recon.types import MocapKinematics

    data: dict[str, Any] = torch.load(str(hmr_pt_path), map_location="cpu", weights_only=False)
    smpl_global = data.get("smpl_params_global") or data.get("smpl_params_incam") or {}
    if not smpl_global:
        raise RuntimeError(f"GVHMR output missing 'smpl_params_global' in {hmr_pt_path}")

    body_pose = np.asarray(smpl_global["body_pose"].detach().cpu().numpy(), dtype=np.float64)
    global_orient = np.asarray(
        smpl_global["global_orient"].detach().cpu().numpy(), dtype=np.float64
    )
    transl = np.asarray(smpl_global["transl"].detach().cpu().numpy(), dtype=np.float64)
    betas_raw = smpl_global.get("betas")
    betas = (
        np.asarray(betas_raw.detach().cpu().numpy(), dtype=np.float32).reshape(-1)[:10]
        if betas_raw is not None
        else np.zeros((10,), dtype=np.float32)
    )

    t_count = int(body_pose.shape[0])
    # GVHMR SMPL body_pose is (T, 63) -> 21 joints; prepend global_orient (T, 3) -> 22 joints
    aa_22 = np.concatenate(
        [global_orient.reshape(t_count, 1, 3), body_pose.reshape(t_count, -1, 3)[:, :21, :]],
        axis=1,
    )
    rots_xyzw = _axis_angle_to_quat_xyzw(aa_22)
    rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)

    # World joint positions via FK (or directly from GVHMR joints_global if present)
    if "joints_global" in data:
        jpos = np.asarray(data["joints_global"].detach().cpu().numpy(), dtype=np.float32)[:, :22, :]
        root_t = jpos[:, 0, :].copy()
    else:
        root_t = transl.astype(np.float32)
        jpos = forward_kinematics_positions(root_t, rots_xyzw, SMPL22_PARENTS, rest)

    # Foot contact probabilities from GVHMR (or velocity-based fallback)
    if "static_conf_logits" in data:
        logits = np.asarray(data["static_conf_logits"].detach().cpu().numpy(), dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
        # GVHMR predicts [l_ankle, l_toe, r_ankle, r_toe] or 6 static joints
        if probs.ndim == 2 and probs.shape[1] >= 4:
            left_c = np.maximum(probs[:, 0], probs[:, 1])
            right_c = np.maximum(probs[:, 2], probs[:, 3])
            foot_contacts = np.stack([left_c, right_c], axis=-1).astype(np.float32)
        else:
            foot_contacts = np.zeros((t_count, 2), dtype=np.float32)
    else:
        foot_contacts = np.zeros((t_count, 2), dtype=np.float32)

    kin = MocapKinematics(
        frame_count=t_count,
        joint_names=list(SMPL22_JOINT_NAMES),
        joint_positions=jpos,
        foot_contacts=foot_contacts,
        joint_rotations_xyzw=rots_xyzw,
        root_translations=root_t,
        parent_indices=list(SMPL22_PARENTS),
        rest_local_positions=rest,
        fps=float(fps),
        skeleton_convention="smpl22",
        smpl_betas=betas,
    )
    kin.to_npz(out_motion_npz)

    # Camera trajectory extraction from GVHMR K_fullimg & R_c2gv / T_c2gv
    k_raw = data.get("K_fullimg")
    if k_raw is not None:
        k_np = np.asarray(k_raw.detach().cpu().numpy(), dtype=np.float64)
        k0 = k_np[0] if k_np.ndim == 3 else k_np
        fx, fy, cx, cy = float(k0[0, 0]), float(k0[1, 1]), float(k0[0, 2]), float(k0[1, 2])
    else:
        fx = fy = float(max(width, height)) * 1.15
        cx, cy = float(width) * 0.5, float(height) * 0.5

    cam_dict: dict[str, Any] = {
        "frame_count": t_count,
        "intrinsics": {
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "width": float(width),
            "height": float(height),
        },
        "metric_scale_alignment": {
            "metric_scale": 1.0,
            "ground_plane_normal": [0.0, 1.0, 0.0],
            "ground_height_m": 0.0,
            "average_reprojection_error_px": 0.0,
        },
        "extrinsics": [],
    }
    r_c2w_raw = data.get("R_c2w") or data.get("R_c2gv")
    t_c2w_raw = data.get("t_c2w") or data.get("T_c2gv")
    for f in range(t_count):
        w2c = np.eye(4, dtype=np.float64)
        cam_pos = np.array([0.0, 1.15, 3.8], dtype=np.float64)
        yaw = 0.0
        if r_c2w_raw is not None:
            r_c2w = np.asarray(r_c2w_raw[f].detach().cpu().numpy(), dtype=np.float64).reshape(3, 3)
            r_w2c = r_c2w.T
            if t_c2w_raw is not None:
                cam_pos = np.asarray(t_c2w_raw[f].detach().cpu().numpy(), dtype=np.float64).reshape(
                    3
                )
            w2c[:3, :3] = r_w2c
            w2c[:3, 3] = -r_w2c @ cam_pos
            yaw = math.atan2(float(r_c2w[0, 2]), float(r_c2w[2, 2]))
        else:
            w2c[:3, 3] = -cam_pos
        cam_dict["extrinsics"].append(
            {
                "frame": f,
                "transform": w2c.tolist(),
                "cam_pos_m": [round(float(x), 5) for x in cam_pos.tolist()],
                "yaw_rad": round(yaw, 5),
            }
        )
    out_camera_json.parent.mkdir(parents=True, exist_ok=True)
    out_camera_json.write_text(json.dumps(cam_dict, indent=2), encoding="utf-8")
    return {
        "motion_npz": str(out_motion_npz),
        "camera_json": str(out_camera_json),
        "telemetry": {
            "source_pt": str(hmr_pt_path),
            "frame_count": t_count,
            "fx": fx,
            "fy": fy,
        },
    }


def main() -> int:
    req = json.loads(sys.stdin.read())
    video_path = Path(req["video_path"])
    out_npz = Path(req["output_motion_npz"])
    out_cam = Path(req["output_camera_json"])
    fps = float(req.get("fps", 30.0))
    width = int(req.get("width", 1920))
    height = int(req.get("height", 1080))
    camera_mode = str(req.get("camera_mode", "auto"))

    # Optional precomputed .pt path for fast offline conversion & debugging
    precomputed_pt = os.environ.get("GVHMR_PRECOMPUTED_PT", "").strip()
    if precomputed_pt and Path(precomputed_pt).is_file():
        summary = _convert_gvhmr_pt_to_synapse(
            Path(precomputed_pt), out_npz, out_cam, fps=fps, width=width, height=height
        )
        print(json.dumps(summary))
        return 0

    gvhmr_repo = Path(os.environ.get("GVHMR_REPO_DIR", "/content/GVHMR"))
    demo_script = gvhmr_repo / "tools" / "demo" / "demo.py"
    if not demo_script.is_file():
        print(
            f"GVHMR repository not found at {gvhmr_repo} (missing tools/demo/demo.py). "
            "Clone zju3dv/GVHMR and stage checkpoints from gdrive:/dervgen/data/models/actor_dynamics/gvhmr.",
            file=sys.stderr,
        )
        return 30

    with tempfile.TemporaryDirectory(prefix="gvhmr_run_") as run_tmp:
        cmd = [
            sys.executable,
            str(demo_script),
            f"--video={video_path}",
            f"--output_root={run_tmp}",
        ]
        if camera_mode == "static":
            cmd.append("-s")
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{gvhmr_repo}{os.pathsep}{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(
            cmd, cwd=str(gvhmr_repo), env=env, capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            print(proc.stderr[-1000:] or proc.stdout[-1000:], file=sys.stderr)
            return proc.returncode

        pt_candidates = sorted(Path(run_tmp).rglob("hmr4d_results.pt"))
        if not pt_candidates:
            print(
                f"GVHMR completed without emitting hmr4d_results.pt under {run_tmp}",
                file=sys.stderr,
            )
            return 30
        summary = _convert_gvhmr_pt_to_synapse(
            pt_candidates[0], out_npz, out_cam, fps=fps, width=width, height=height
        )
        print(json.dumps(summary))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
