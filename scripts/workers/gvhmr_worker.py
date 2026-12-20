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

import importlib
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


def _find_smplx_model_root() -> Path | None:
    """Locate staged SMPL-X body_models root directory if available."""
    candidates: list[Path] = []
    env_dir = os.environ.get("SYNAPSE_SMPLX_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    gvhmr_repo = Path(os.environ.get("GVHMR_REPO_DIR", "/content/GVHMR"))
    candidates.append(gvhmr_repo / "inputs" / "checkpoints" / "body_models")
    ckpt_dir = os.environ.get("GVHMR_CKPT_DIR", "").strip()
    if ckpt_dir:
        candidates.append(Path(ckpt_dir) / "body_models")

    for root in candidates:
        if (root / "smplx" / "SMPLX_NEUTRAL.npz").is_file() or (
            root / "smplx" / "SMPLX_NEUTRAL.pkl"
        ).is_file():
            return root
        if (root / "SMPLX_NEUTRAL.npz").is_file() or (root / "SMPLX_NEUTRAL.pkl").is_file():
            return root.parent
    return None


def _evaluate_smplx_joints_and_rest(
    body_pose: np.ndarray,
    global_orient: np.ndarray,
    transl: np.ndarray,
    betas_raw: np.ndarray | None,
    smpl22_parents: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray] | None:
    """Evaluate real SMPL-X J_regressor world joints ``(T, 22, 3)`` and subject T-pose rest offsets."""
    bm_root = _find_smplx_model_root()
    if bm_root is None:
        return None
    try:
        smplx = importlib.import_module("smplx")
        torch = importlib.import_module("torch")
    except Exception:
        return None

    t_count = int(body_pose.shape[0])
    bp = body_pose.reshape(t_count, -1)[:, :63].astype(np.float32)
    go = global_orient.reshape(t_count, 3).astype(np.float32)
    tr = transl.reshape(t_count, 3).astype(np.float32)
    if betas_raw is not None:
        b_arr = np.asarray(betas_raw, dtype=np.float32)
        if b_arr.ndim == 1:
            b_t = np.repeat(b_arr[:10][None, :], t_count, axis=0)
        elif b_arr.shape[0] == 1:
            b_t = np.repeat(b_arr[:, :10], t_count, axis=0)
        else:
            b_t = b_arr[:t_count, :10]
    else:
        b_t = np.zeros((t_count, 10), dtype=np.float32)
    if b_t.shape[1] < 10:
        b_t = np.pad(b_t, ((0, 0), (0, 10 - b_t.shape[1])))

    smplx_file = bm_root / "smplx" / "SMPLX_NEUTRAL.npz"
    if not smplx_file.is_file():
        smplx_file = bm_root / "smplx" / "SMPLX_NEUTRAL.pkl"
    if not smplx_file.is_file():
        return None

    try:
        layer = smplx.SMPLX(
            model_path=str(smplx_file),
            gender="neutral",
            num_betas=10,
            use_pca=False,
            flat_hand_mean=True,
        )
        with torch.no_grad():
            out = layer(
                global_orient=torch.from_numpy(go),
                body_pose=torch.from_numpy(bp),
                transl=torch.from_numpy(tr),
                betas=torch.from_numpy(b_t),
                left_hand_pose=torch.zeros((t_count, 45), dtype=torch.float32),
                right_hand_pose=torch.zeros((t_count, 45), dtype=torch.float32),
                jaw_pose=torch.zeros((t_count, 3), dtype=torch.float32),
                leye_pose=torch.zeros((t_count, 3), dtype=torch.float32),
                reye_pose=torch.zeros((t_count, 3), dtype=torch.float32),
                expression=torch.zeros((t_count, 10), dtype=torch.float32),
            )
            jpos = np.asarray(out.joints[:, :22, :].detach().cpu().numpy(), dtype=np.float32)

            # Evaluate zero-pose T-pose with mean subject betas for exact rest_local_positions
            b_mean = np.mean(b_t, axis=0, keepdims=True).astype(np.float32)
            out0 = layer(
                global_orient=torch.zeros((1, 3), dtype=torch.float32),
                body_pose=torch.zeros((1, 63), dtype=torch.float32),
                transl=torch.zeros((1, 3), dtype=torch.float32),
                betas=torch.from_numpy(b_mean),
                left_hand_pose=torch.zeros((1, 45), dtype=torch.float32),
                right_hand_pose=torch.zeros((1, 45), dtype=torch.float32),
                jaw_pose=torch.zeros((1, 3), dtype=torch.float32),
                leye_pose=torch.zeros((1, 3), dtype=torch.float32),
                reye_pose=torch.zeros((1, 3), dtype=torch.float32),
                expression=torch.zeros((1, 10), dtype=torch.float32),
            )
            tpose = np.asarray(out0.joints[0, :22, :].detach().cpu().numpy(), dtype=np.float32)
    except Exception:
        return None

    if jpos.shape != (t_count, 22, 3) or not bool(np.all(np.isfinite(jpos))):
        return None

    rest = np.zeros((22, 3), dtype=np.float32)
    floor_y = float(min(tpose[10, 1], tpose[11, 1], tpose[7, 1], tpose[8, 1]))
    rest[0] = np.array([0.0, float(tpose[0, 1] - floor_y), 0.0], dtype=np.float32)
    for j in range(1, 22):
        rest[j] = (tpose[j] - tpose[smpl22_parents[j]]).astype(np.float32)
    return jpos, rest


def _extract_static_conf_logits(data: dict[str, Any]) -> np.ndarray | None:
    """Resolve GVHMR static foot-contact logits from top-level or nested ``net_outputs``."""
    raw = data.get("static_conf_logits")
    if raw is None and isinstance(data.get("net_outputs"), dict):
        net_out = data["net_outputs"]
        raw = net_out.get("static_conf_logits")
        if raw is None:
            raw = net_out.get("pred_static_conf_logits")
    if raw is None:
        return None
    arr = np.asarray(
        raw.detach().cpu().numpy() if hasattr(raw, "detach") else raw, dtype=np.float64
    )
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    return arr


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
    import torch
    from synapse.mocap.motion_extract import (
        SMPL22_JOINT_NAMES,
        SMPL22_PARENTS,
        SMPL22_REST_LOCAL_POSITIONS_M,
        forward_kinematics_positions,
    )
    from synapse.recon.types import MocapKinematics

    data: dict[str, Any] = torch.load(str(hmr_pt_path), map_location="cpu", weights_only=True)
    smpl_global = data.get("smpl_params_global") or data.get("smpl_params_incam") or {}
    if not smpl_global:
        raise RuntimeError(f"GVHMR output missing 'smpl_params_global' in {hmr_pt_path}")

    body_pose = np.asarray(smpl_global["body_pose"].detach().cpu().numpy(), dtype=np.float64)
    global_orient = np.asarray(
        smpl_global["global_orient"].detach().cpu().numpy(), dtype=np.float64
    )
    transl = np.asarray(smpl_global["transl"].detach().cpu().numpy(), dtype=np.float64)
    betas_raw = smpl_global.get("betas")
    betas_np = (
        np.asarray(betas_raw.detach().cpu().numpy(), dtype=np.float32)
        if betas_raw is not None
        else None
    )
    betas = (
        np.mean(betas_np.reshape(-1, betas_np.shape[-1]), axis=0)[:10].astype(np.float32)
        if betas_np is not None and betas_np.ndim >= 2
        else (
            betas_np.reshape(-1)[:10].astype(np.float32)
            if betas_np is not None
            else np.zeros((10,), dtype=np.float32)
        )
    )

    t_count = int(body_pose.shape[0])
    # GVHMR SMPL body_pose is (T, 63) -> 21 joints; prepend global_orient (T, 3) -> 22 joints
    aa_22 = np.concatenate(
        [global_orient.reshape(t_count, 1, 3), body_pose.reshape(t_count, -1, 3)[:, :21, :]],
        axis=1,
    )
    rots_xyzw = _axis_angle_to_quat_xyzw(aa_22)
    rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)
    joints_source = "nominal_fk"

    # Prefer explicit joints_global -> real SMPL-X betas J_regressor -> nominal FK fallback
    if "joints_global" in data:
        jpos = np.asarray(data["joints_global"].detach().cpu().numpy(), dtype=np.float32)[:, :22, :]
        root_t = jpos[:, 0, :].copy()
        joints_source = "joints_global"
    else:
        smplx_eval = _evaluate_smplx_joints_and_rest(
            body_pose, global_orient, transl, betas_np, SMPL22_PARENTS
        )
        if smplx_eval is not None:
            jpos, rest = smplx_eval
            root_t = jpos[:, 0, :].copy()
            joints_source = "smplx_betas"
        else:
            root_t = transl.astype(np.float32)
            jpos = forward_kinematics_positions(root_t, rots_xyzw, SMPL22_PARENTS, rest)

    # Foot contact probabilities from GVHMR (top-level or net_outputs.static_conf_logits)
    logits = _extract_static_conf_logits(data)
    if (
        logits is not None
        and logits.ndim == 2
        and logits.shape[0] >= t_count
        and logits.shape[1] >= 4
    ):
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits[:t_count], -20.0, 20.0)))
        # GVHMR predicts [l_ankle, l_toe, r_ankle, r_toe, ...]
        left_c = np.maximum(probs[:, 0], probs[:, 1])
        right_c = np.maximum(probs[:, 2], probs[:, 3])
        foot_contacts = np.stack([left_c, right_c], axis=-1).astype(np.float32)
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
            "joints_source": joints_source,
            "foot_contact_mean": [round(float(x), 4) for x in foot_contacts.mean(axis=0).tolist()],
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
