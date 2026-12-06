#!/usr/bin/env python3
"""Isolated GPU subprocess worker for PromptHMR-Vid + TRAM Metric SLAM (SOTA Upper-Bound).

Implements the same stdin/stdout JSON+NPZ IPC contract as ``gvhmr_worker.py`` so
Experiment E1 can benchmark GVHMR Full vs PromptHMR-Vid + TRAM head-to-head on
identical Google Flow test videos with zero pipeline changes.

Environment variables:
  PROMPTHMR_REPO_DIR   Path to cloned yufu-wang/PromptHMR repository (default: /content/PromptHMR)
  PROMPTHMR_PRECOMPUTED_NPZ  Optional precomputed PromptHMR output for conversion testing
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def _axis_angle_to_quat_xyzw(aa: np.ndarray) -> np.ndarray:
    arr = np.asarray(aa, dtype=np.float64)
    angles = np.linalg.norm(arr, axis=-1, keepdims=True)
    half = 0.5 * angles
    small = angles < 1e-8
    scale = np.where(
        small, 0.5 - (angles * angles) / 48.0, np.sin(half) / np.where(small, 1.0, angles)
    )
    q = np.concatenate([arr * scale, np.cos(half)], axis=-1)
    return np.asarray(
        q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12), dtype=np.float32
    )


def _convert_prompthmr_output(
    result_file: Path,
    out_motion_npz: Path,
    out_camera_json: Path,
    *,
    fps: float,
    width: int,
    height: int,
) -> dict[str, Any]:
    from synapse.recon.motion_extract import (
        SMPL22_JOINT_NAMES,
        SMPL22_PARENTS,
        SMPL22_REST_LOCAL_POSITIONS_M,
        forward_kinematics_positions,
    )
    from synapse.recon.types import MocapKinematics

    if result_file.suffix.lower() == ".npz":
        raw = dict(np.load(str(result_file), allow_pickle=False))
    else:
        import torch  # type: ignore[import-not-found]

        raw = torch.load(str(result_file), map_location="cpu", weights_only=False)

    def _np(key: str) -> np.ndarray | None:
        v = raw.get(key)
        if v is None:
            return None
        if hasattr(v, "detach"):
            return np.asarray(v.detach().cpu().numpy())
        return np.asarray(v)

    body_pose = _np("body_pose")
    global_orient = _np("global_orient")
    transl = _np("transl")
    if body_pose is None or global_orient is None or transl is None:
        raise RuntimeError(
            f"PromptHMR output missing body_pose/global_orient/transl in {result_file}"
        )

    t_count = int(body_pose.shape[0])
    aa_22 = np.concatenate(
        [global_orient.reshape(t_count, 1, 3), body_pose.reshape(t_count, -1, 3)[:, :21, :]],
        axis=1,
    )
    rots_xyzw = _axis_angle_to_quat_xyzw(aa_22)
    rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)
    root_t = transl.astype(np.float32).reshape(t_count, 3)
    joints = _np("joints_world")
    jpos = (
        joints.astype(np.float32)[:, :22, :]
        if joints is not None
        else forward_kinematics_positions(root_t, rots_xyzw, SMPL22_PARENTS, rest)
    )
    fc = _np("foot_contacts")
    foot_contacts = (
        fc.astype(np.float32).reshape(t_count, 2)
        if fc is not None and fc.size == t_count * 2
        else np.zeros((t_count, 2), dtype=np.float32)
    )
    betas_raw = _np("betas")
    betas = (
        betas_raw.astype(np.float32).reshape(-1)[:10]
        if betas_raw is not None
        else np.zeros((10,), dtype=np.float32)
    )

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

    fx = float(raw.get("fx", float(max(width, height)) * 1.15))
    fy = float(raw.get("fy", fx))
    cam_w2c = _np("camera_w2c")
    extrinsics: list[dict[str, Any]] = []
    for f in range(t_count):
        mat = cam_w2c[f].astype(np.float64).reshape(4, 4) if cam_w2c is not None else np.eye(4)
        if cam_w2c is None:
            mat[:3, 3] = np.array([0.0, -1.15, -3.8], dtype=np.float64)
        rot = mat[:3, :3]
        pos = (-rot.T @ mat[:3, 3]).tolist()
        extrinsics.append({"frame": f, "transform": mat.tolist(), "cam_pos_m": pos, "yaw_rad": 0.0})

    out_camera_json.parent.mkdir(parents=True, exist_ok=True)
    out_camera_json.write_text(
        json.dumps(
            {
                "frame_count": t_count,
                "intrinsics": {
                    "fx": fx,
                    "fy": fy,
                    "cx": float(width) * 0.5,
                    "cy": float(height) * 0.5,
                    "width": float(width),
                    "height": float(height),
                },
                "metric_scale_alignment": {
                    "metric_scale": 1.0,
                    "ground_plane_normal": [0.0, 1.0, 0.0],
                    "ground_height_m": 0.0,
                    "average_reprojection_error_px": 0.0,
                },
                "extrinsics": extrinsics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "motion_npz": str(out_motion_npz),
        "camera_json": str(out_camera_json),
        "telemetry": {
            "source_file": str(result_file),
            "frame_count": t_count,
            "backend": "prompthmr",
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

    precomputed = os.environ.get("PROMPTHMR_PRECOMPUTED_NPZ", "").strip()
    if precomputed and Path(precomputed).is_file():
        summary = _convert_prompthmr_output(
            Path(precomputed), out_npz, out_cam, fps=fps, width=width, height=height
        )
        print(json.dumps(summary))
        return 0

    repo_dir = Path(os.environ.get("PROMPTHMR_REPO_DIR", "/content/PromptHMR"))
    script = repo_dir / "scripts" / "demo_video.py"
    if not script.is_file():
        print(
            f"PromptHMR repository not found at {repo_dir} (missing scripts/demo_video.py). "
            "Clone yufu-wang/PromptHMR and stage weights from gdrive:/dervgen/data/models/actor_dynamics/prompthmr.",
            file=sys.stderr,
        )
        return 30

    with tempfile.TemporaryDirectory(prefix="prompthmr_run_") as run_tmp:
        cmd = [
            sys.executable,
            str(script),
            "--input_video",
            str(video_path),
            "--output_folder",
            run_tmp,
        ]
        if camera_mode == "static":
            cmd.append("--static_camera")
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{env.get('PYTHONPATH', '')}"
        proc = subprocess.run(
            cmd, cwd=str(repo_dir), env=env, capture_output=True, text=True, check=False
        )
        if proc.returncode != 0:
            print(proc.stderr[-1000:] or proc.stdout[-1000:], file=sys.stderr)
            return proc.returncode

        candidates = sorted(Path(run_tmp).rglob("*.npz")) + sorted(Path(run_tmp).rglob("*.pt"))
        if not candidates:
            print(f"PromptHMR produced no .npz/.pt result under {run_tmp}", file=sys.stderr)
            return 30
        summary = _convert_prompthmr_output(
            candidates[0], out_npz, out_cam, fps=fps, width=width, height=height
        )
        print(json.dumps(summary))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
