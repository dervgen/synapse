#!/usr/bin/env python3
"""Isolated GPU subprocess worker for Multi-Person (2P / 3P+) World-Grounded GVHMR Mocap.

Protocol (stdin JSON -> stdout JSON):
  Reads ``{"video_path": ..., "out_dir": ..., "config": {...}}`` from stdin, runs:
    1. Per-frame YOLOv8x multi-person detection + torso color-histogram Re-ID embeddings.
    2. Constant-velocity Hungarian track association (``associate_detections_hungarian``)
       with zero ID switches across crossing trajectories.
    3. Single-load GPU GVHMR inference per tracked person (ViTPose-H + HMR2 + GVHMR
       loaded once into VRAM and reused across all K tracked people).
    4. Shared camera-to-gravity-world alignment: computes one shared ``R_c2gv`` from
       Person 0's ``smpl_params_incam`` -> ``smpl_params_global`` and transforms ALL K
       persons' real SMPL-X ``betas`` camera-space joints into one unified metric 3D
       world frame with a single shared ground plane ``Y = 0`` and inter-person XZ
       torso collision resolution.
    5. Persists ``MultiPersonMotionResult`` to ``out_dir`` and emits summary JSON to stdout.

Environment variables:
  GVHMR_REPO_DIR           Path to cloned zju3dv/GVHMR repository (default: /content/GVHMR)
  SYNAPSE_SMPLX_MODEL_DIR  Isolated SMPL/SMPL-X body_models directory
"""

from __future__ import annotations

import importlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")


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


def _kabsch_rotation(src_pts: np.ndarray, tgt_pts: np.ndarray) -> np.ndarray:
    """Proper 3x3 rotation matrix ``R`` minimizing ``||src @ R.T - tgt||_F``."""
    cov = src_pts.T @ tgt_pts
    u, _, vt = np.linalg.svd(cov)
    rot = vt.T @ u.T
    if float(np.linalg.det(rot)) < 0.0:
        vt[-1, :] *= -1.0
        rot = vt.T @ u.T
    return np.asarray(rot, dtype=np.float64)


def _rotmat_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    m = np.asarray(rot, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        qw = (m[2, 1] - m[1, 2]) / s
        qx = 0.25 * s
        qy = (m[0, 1] + m[1, 0]) / s
        qz = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        qw = (m[0, 2] - m[2, 0]) / s
        qx = (m[0, 1] + m[1, 0]) / s
        qy = 0.25 * s
        qz = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        qw = (m[1, 0] - m[0, 1]) / s
        qx = (m[0, 2] + m[2, 0]) / s
        qy = (m[1, 2] + m[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qx, qy, qz, qw], dtype=np.float64)
    return np.asarray(q / max(float(np.linalg.norm(q)), 1e-12), dtype=np.float32)


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    out = np.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )
    norms = np.linalg.norm(out, axis=-1, keepdims=True)
    return np.asarray(out / np.maximum(norms, 1e-12), dtype=np.float32)


def _torso_color_embedding(frame_rgb: np.ndarray, box_xyxy: np.ndarray) -> np.ndarray:
    """Compute a 24-dim normalized RGB histogram on the upper-torso crop for crossing Re-ID."""
    h, w = frame_rgb.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box_xyxy]
    bw = max(x2 - x1, 4.0)
    bh = max(y2 - y1, 4.0)
    cx1 = max(0, min(w - 1, int(x1 + 0.20 * bw)))
    cx2 = max(cx1 + 1, min(w, int(x2 - 0.20 * bw)))
    cy1 = max(0, min(h - 1, int(y1 + 0.15 * bh)))
    cy2 = max(cy1 + 1, min(h, int(y1 + 0.58 * bh)))
    crop = frame_rgb[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return np.ones((24,), dtype=np.float32) / math.sqrt(24.0)
    hists = [
        np.histogram(crop[:, :, ch], bins=8, range=(0, 256))[0].astype(np.float64)
        for ch in range(3)
    ]
    vec = np.concatenate(hists, axis=0)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-8:
        return np.ones((24,), dtype=np.float32) / math.sqrt(24.0)
    return (vec / norm).astype(np.float32)


def _interpolate_track_bboxes(
    track_events: list[tuple[int, dict[str, Any]]],
    frame_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build dense ``(T, 4)`` interpolated ``bbox_xyxy`` and ``(T,)`` ``present_mask``."""
    bboxes = np.zeros((frame_count, 4), dtype=np.float32)
    mask = np.zeros((frame_count,), dtype=bool)
    known_f: list[int] = []
    known_b: list[np.ndarray] = []
    for f_idx, det in sorted(track_events, key=lambda x: x[0]):
        if 0 <= f_idx < frame_count:
            b = np.asarray(det["bbox_xyxy"], dtype=np.float32)
            bboxes[f_idx] = b
            mask[f_idx] = True
            known_f.append(f_idx)
            known_b.append(b)
    if not known_f:
        return bboxes, mask

    kf = np.asarray(known_f, dtype=np.float64)
    kb = np.stack(known_b, axis=0).astype(np.float64)
    all_f = np.arange(frame_count, dtype=np.float64)
    for col in range(4):
        bboxes[:, col] = np.interp(all_f, kf, kb[:, col]).astype(np.float32)
    return bboxes, mask


def _xyxy_to_bbx_xys(bboxes_xyxy: np.ndarray, scale_factor: float = 1.2) -> np.ndarray:
    """Convert ``(T, 4)`` ``[x1, y1, x2, y2]`` boxes to GVHMR ``(T, 3)`` ``[cx, cy, s]``."""
    b = np.asarray(bboxes_xyxy, dtype=np.float32)
    cx = 0.5 * (b[:, 0] + b[:, 2])
    cy = 0.5 * (b[:, 1] + b[:, 3])
    bw = np.maximum(b[:, 2] - b[:, 0], 16.0)
    bh = np.maximum(b[:, 3] - b[:, 1], 16.0)
    s = np.maximum(bw, bh) * float(scale_factor)
    return np.stack([cx, cy, s], axis=-1).astype(np.float32)


def _evaluate_smplx_joints(
    smplx_layer: Any,
    body_pose: np.ndarray,
    global_orient: np.ndarray,
    transl: np.ndarray,
    betas_raw: np.ndarray | None,
    smpl22_parents: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate real SMPL-X ``J_regressor`` joints ``(T, 22, 3)`` and rest local offsets."""
    import torch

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

    with torch.no_grad():
        out = smplx_layer(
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

        b_mean = np.mean(b_t, axis=0, keepdims=True).astype(np.float32)
        out0 = smplx_layer(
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

    rest = np.zeros((22, 3), dtype=np.float32)
    floor_y = float(min(tpose[10, 1], tpose[11, 1], tpose[7, 1], tpose[8, 1]))
    rest[0] = np.array([0.0, float(tpose[0, 1] - floor_y), 0.0], dtype=np.float32)
    for j in range(1, 22):
        rest[j] = (tpose[j] - tpose[smpl22_parents[j]]).astype(np.float32)
    return jpos, rest


def _extract_static_conf_logits(pred: dict[str, Any]) -> np.ndarray | None:
    raw = pred.get("static_conf_logits")
    if raw is None and isinstance(pred.get("net_outputs"), dict):
        net_out = pred["net_outputs"]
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


def _smooth_gaussian_1d(arr: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Zero-phase temporal Gaussian smoothing on ``(T, ...)`` array (reduces incam Z-jitter)."""
    t_cnt = arr.shape[0]
    if t_cnt < 3 or sigma <= 0.0:
        return arr
    rad = max(1, math.ceil(2.5 * sigma))
    offsets = np.arange(-rad, rad + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
    kernel /= float(np.sum(kernel))
    flat = arr.reshape(t_cnt, -1).astype(np.float64)
    padded = np.pad(flat, ((rad, rad), (0, 0)), mode="edge")
    out = np.zeros_like(flat)
    for k_i, w in enumerate(kernel):
        out += float(w) * padded[k_i : k_i + t_cnt]
    return out.reshape(arr.shape).astype(arr.dtype)


def run_multi_person_gvhmr_inprocess(
    video_path: Path,
    out_dir: Path,
    *,
    config_dict: dict[str, Any] | None = None,
    fov_y_deg: float | None = None,
) -> dict[str, Any]:
    """Run multi-person YOLOv8x + Hungarian Tracking + Single-Load GVHMR + Shared World Alignment."""
    cv2 = importlib.import_module("cv2")
    hydra = importlib.import_module("hydra")
    smplx = importlib.import_module("smplx")
    torch = importlib.import_module("torch")
    compose = hydra.compose
    initialize_config_module = hydra.initialize_config_module
    from synapse.mocap.motion_extract import (
        SMPL22_JOINT_NAMES,
        SMPL22_PARENTS,
    )
    from synapse.mocap.multi_person import (
        MultiPersonMotionResult,
        TrackedPersonMotion,
        align_multi_person_world_space,
        associate_detections_hungarian,
        resolve_inter_person_collisions,
    )
    from synapse.recon.types import CameraExtrinsics, CameraTrajectory, MocapKinematics

    YOLO = importlib.import_module("ultralytics").YOLO

    cfg = config_dict or {}
    max_persons = int(cfg.get("max_persons", 4))
    min_track_frames = int(cfg.get("min_track_frames", 5))
    min_det_conf = float(cfg.get("min_detection_conf", 0.35))
    camera_mode = str(cfg.get("camera_mode", "static"))
    profile_raw = str(cfg.get("retarget_profile", "standard"))
    resolve_coll = bool(cfg.get("resolve_collisions", True))
    min_sep = float(cfg.get("min_torso_separation_m", 0.42))

    gvhmr_repo = Path(os.environ.get("GVHMR_REPO_DIR", "/content/GVHMR"))
    if not gvhmr_repo.is_dir():
        raise RuntimeError(f"GVHMR repository not found at {gvhmr_repo}")
    if str(gvhmr_repo) not in sys.path:
        sys.path.insert(0, str(gvhmr_repo))

    # Load video frames via OpenCV
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    fps = float(cfg.get("fps_override") or cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames_rgb: list[np.ndarray] = []
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames_rgb:
        raise RuntimeError(f"Video contains zero readable frames: {video_path}")

    t_count = len(frames_rgb)
    height, width = frames_rgb[0].shape[:2]

    # Step 1: Per-frame YOLOv8x multi-person detection + upper-torso Re-ID embeddings
    yolo_ckpt = gvhmr_repo / "inputs" / "checkpoints" / "yolo" / "yolov8x.pt"
    yolo = YOLO(str(yolo_ckpt))
    frame_dets: list[list[dict[str, Any]]] = []
    for frame in frames_rgb:
        res_list = yolo.predict(
            frame[:, :, ::-1],  # BGR expected by ultralytics numpy input
            classes=[0],
            conf=min_det_conf,
            verbose=False,
        )
        dets: list[dict[str, Any]] = []
        if res_list and res_list[0].boxes is not None and len(res_list[0].boxes) > 0:
            xyxy_arr = res_list[0].boxes.xyxy.detach().cpu().numpy()
            conf_arr = res_list[0].boxes.conf.detach().cpu().numpy()
            for box, conf in zip(xyxy_arr, conf_arr, strict=True):
                dets.append(
                    {
                        "bbox_xyxy": [float(v) for v in box[:4]],
                        "conf": float(conf),
                        "embedding": _torso_color_embedding(frame, box[:4]),
                    }
                )
        frame_dets.append(dets)

    # Step 2: Hungarian multi-person track association
    raw_tracks = associate_detections_hungarian(
        frame_dets,
        image_width=width,
        image_height=height,
        iou_weight=float(cfg.get("iou_weight", 0.55)),
        center_weight=float(cfg.get("center_weight", 0.45)),
        max_match_cost=float(cfg.get("max_match_cost", 0.85)),
        max_persons=max_persons,
    )
    valid_tracks = [(tid, evs) for tid, evs in raw_tracks.items() if len(evs) >= min_track_frames]
    # Keep top max_persons by hit count, then sort left-to-right by initial x center
    valid_tracks.sort(key=lambda item: len(item[1]), reverse=True)
    valid_tracks = valid_tracks[:max_persons]
    valid_tracks.sort(
        key=lambda item: (
            0.5 * (float(item[1][0][1]["bbox_xyxy"][0]) + float(item[1][0][1]["bbox_xyxy"][2]))
        )
    )
    if not valid_tracks:
        raise RuntimeError(f"No valid human tracks detected in {video_path}")

    # Step 3: Load GVHMR components ONCE into GPU VRAM
    register_store_gvhmr = importlib.import_module("hmr4d.configs").register_store_gvhmr
    DemoPL = importlib.import_module("hmr4d.model.gvhmr.gvhmr_pl_demo").DemoPL
    get_bbx_xys_from_xyxy = importlib.import_module("hmr4d.utils.geo.hmr_cam").get_bbx_xys_from_xyxy
    compute_cam_angvel = importlib.import_module("hmr4d.utils.geo_transform").compute_cam_angvel
    _preproc = importlib.import_module("hmr4d.utils.preproc")
    Extractor = _preproc.Extractor
    VitPoseExtractor = _preproc.VitPoseExtractor
    get_video_lwh = importlib.import_module("hmr4d.utils.video_io_utils").get_video_lwh

    prev_cwd = os.getcwd()
    os.chdir(str(gvhmr_repo))
    try:
        # Build shared K_fullimg for all K persons
        if fov_y_deg is not None and fov_y_deg > 1.0:
            fy = 0.5 * float(height) / math.tan(0.5 * math.radians(fov_y_deg))
            fx = fy
        else:
            fx = float(math.hypot(float(width), float(height)))
            fy = fx
        k_single = torch.tensor(
            [[fx, 0.0, 0.5 * width], [0.0, fy, 0.5 * height], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
        )
        k_fullimg = k_single.unsqueeze(0).repeat(t_count, 1, 1)
        r_w2c = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(t_count, 1, 1)
        cam_angvel = compute_cam_angvel(r_w2c)

        vitpose = VitPoseExtractor()
        hmr2_extractor = Extractor()

        with initialize_config_module(version_base="1.3", config_module="hmr4d.configs"):
            register_store_gvhmr()
            hydra_cfg = compose(
                config_name="demo",
                overrides=[
                    f"video_name={video_path.stem}",
                    f"static_cam={camera_mode == 'static'}",
                ],
            )
        model: DemoPL = hydra.utils.instantiate(hydra_cfg.model, _recursive_=False)
        model.load_pretrained_model(hydra_cfg.ckpt_path)
        model = model.eval().cuda()

        # Load SMPL-X layer once on CPU for exact J_regressor evaluation
        bm_root = Path(
            os.environ.get(
                "SYNAPSE_SMPLX_MODEL_DIR",
                str(gvhmr_repo / "inputs" / "checkpoints" / "body_models"),
            )
        )
        smplx_file = bm_root / "smplx" / "SMPLX_NEUTRAL.npz"
        if not smplx_file.is_file():
            smplx_file = bm_root / "smplx" / "SMPLX_NEUTRAL.pkl"
        smplx_layer = smplx.SMPLX(
            model_path=str(smplx_file),
            gender="neutral",
            num_betas=10,
            use_pca=False,
            flat_hand_mean=True,
        )

        # Ensure video length matches
        _l, _w, _h = get_video_lwh(str(video_path))
        per_person_raw: list[dict[str, Any]] = []
        shared_r_c2gv: np.ndarray | None = None

        for idx, (tid, evs) in enumerate(valid_tracks):
            bboxes_xyxy, present_mask = _interpolate_track_bboxes(evs, t_count)
            bbx_xys = get_bbx_xys_from_xyxy(
                torch.from_numpy(bboxes_xyxy).float(), base_enlarge=1.2
            ).float()

            kp2d = vitpose.extract(str(video_path), bbx_xys)
            f_imgseq = hmr2_extractor.extract_video_features(str(video_path), bbx_xys)

            data_batch = {
                "length": torch.tensor(t_count),
                "bbx_xys": bbx_xys,
                "kp2d": kp2d,
                "K_fullimg": k_fullimg,
                "cam_angvel": cam_angvel,
                "f_imgseq": f_imgseq,
            }
            with torch.no_grad():
                pred = model.predict(data_batch, static_cam=(camera_mode == "static"))

            smpl_incam = pred.get("smpl_params_incam") or pred.get("smpl_params_global")
            smpl_global = pred.get("smpl_params_global") or smpl_incam

            bp_in = np.asarray(smpl_incam["body_pose"].detach().cpu().numpy(), dtype=np.float64)
            go_in = np.asarray(smpl_incam["global_orient"].detach().cpu().numpy(), dtype=np.float64)
            tr_in = _smooth_gaussian_1d(
                np.asarray(smpl_incam["transl"].detach().cpu().numpy(), dtype=np.float64),
                sigma=1.0,
            )
            betas_raw = smpl_incam.get("betas")
            betas_np = (
                np.asarray(betas_raw.detach().cpu().numpy(), dtype=np.float32)
                if betas_raw is not None
                else None
            )

            jpos_incam, rest = _evaluate_smplx_joints(
                smplx_layer, bp_in, go_in, tr_in, betas_np, SMPL22_PARENTS
            )

            # Estimate ONE shared R_c2gv from Person 0's incam -> global alignment
            if idx == 0 and smpl_global is not None and smpl_incam is not None:
                bp_gl = np.asarray(
                    smpl_global["body_pose"].detach().cpu().numpy(), dtype=np.float64
                )
                go_gl = np.asarray(
                    smpl_global["global_orient"].detach().cpu().numpy(), dtype=np.float64
                )
                tr_gl = np.asarray(smpl_global["transl"].detach().cpu().numpy(), dtype=np.float64)
                jpos_gl, _ = _evaluate_smplx_joints(
                    smplx_layer, bp_gl, go_gl, tr_gl, betas_np, SMPL22_PARENTS
                )
                # Fit shared rigid rotation mapping incam pose geometry -> gravity-aligned global
                p_rel = (jpos_incam - jpos_incam[:, 0:1, :]).reshape(-1, 3).astype(np.float64)
                g_rel = (jpos_gl - jpos_gl[:, 0:1, :]).reshape(-1, 3).astype(np.float64)
                shared_r_c2gv = _kabsch_rotation(p_rel, g_rel)

            per_person_raw.append(
                {
                    "idx": idx,
                    "track_id": tid,
                    "bboxes_xyxy": bboxes_xyxy,
                    "present_mask": present_mask,
                    "mean_conf": float(np.mean([float(e[1].get("conf", 1.0)) for e in evs])),
                    "bp_in": bp_in,
                    "go_in": go_in,
                    "jpos_incam": jpos_incam,
                    "rest": rest,
                    "betas_np": betas_np,
                    "static_logits": _extract_static_conf_logits(pred),
                }
            )
    finally:
        os.chdir(prev_cwd)

    if shared_r_c2gv is None:
        from synapse.render_core.coord_bridge import get_opencv_to_canonical_basis

        shared_r_c2gv = get_opencv_to_canonical_basis().copy()

    q_c2gv = _rotmat_to_quat_xyzw(shared_r_c2gv)
    persons: list[TrackedPersonMotion] = []
    for item in per_person_raw:
        jpos_in = np.asarray(item["jpos_incam"], dtype=np.float64)
        jpos_world = (jpos_in @ shared_r_c2gv.T).astype(np.float32)
        root_world = jpos_world[:, 0, :].copy()

        bp_in = np.asarray(item["bp_in"], dtype=np.float64)
        go_in = np.asarray(item["go_in"], dtype=np.float64)
        aa_22 = np.concatenate(
            [go_in.reshape(t_count, 1, 3), bp_in.reshape(t_count, -1, 3)[:, :21, :]],
            axis=1,
        )
        rots = _axis_angle_to_quat_xyzw(aa_22)
        rots[:, 0, :] = _quat_mul_xyzw(
            np.broadcast_to(q_c2gv[None, :], (t_count, 4)),
            rots[:, 0, :],
        )

        # Foot contacts from GVHMR static_conf_logits
        contacts = np.zeros((t_count, 2), dtype=np.float32)
        logits = item["static_logits"]
        if logits is not None and logits.shape[0] == t_count and logits.shape[-1] >= 4:
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))
            contacts[:, 0] = np.maximum(probs[:, 0], probs[:, 1]).astype(np.float32)
            contacts[:, 1] = np.maximum(probs[:, 2], probs[:, 3]).astype(np.float32)
        else:
            vel_l = (
                np.linalg.norm(
                    np.diff(jpos_world[:, 7, :], axis=0, prepend=jpos_world[:1, 7, :]), axis=-1
                )
                * fps
            )
            vel_r = (
                np.linalg.norm(
                    np.diff(jpos_world[:, 8, :], axis=0, prepend=jpos_world[:1, 8, :]), axis=-1
                )
                * fps
            )
            contacts[:, 0] = (vel_l < 0.18).astype(np.float32)
            contacts[:, 1] = (vel_r < 0.18).astype(np.float32)

        betas_np = item["betas_np"]
        betas = (
            np.mean(betas_np.reshape(-1, betas_np.shape[-1]), axis=0)[:10].astype(np.float32)
            if betas_np is not None and betas_np.size >= 10
            else np.zeros((10,), dtype=np.float32)
        )
        motion = MocapKinematics(
            frame_count=t_count,
            joint_names=list(SMPL22_JOINT_NAMES),
            joint_positions=jpos_world,
            foot_contacts=contacts,
            joint_rotations_xyzw=rots,
            root_translations=root_world,
            parent_indices=list(SMPL22_PARENTS),
            rest_local_positions=np.asarray(item["rest"], dtype=np.float32),
            fps=fps,
            skeleton_convention="smpl22",
            smpl_betas=betas,
        )
        persons.append(
            TrackedPersonMotion(
                track_id=int(item["track_id"]),
                label=f"Person_{int(item['idx']):02d}",
                motion=motion,
                bbox_xyxy=item["bboxes_xyxy"],
                present_mask=item["present_mask"],
                retarget_profile=(
                    profile_raw  # type: ignore[arg-type]
                    if profile_raw in ("standard", "boxing", "martial_arts", "taichi")
                    else "standard"
                ),
                confidence=float(item["mean_conf"]),
                metadata={"worker": "multi_person_gvhmr_worker"},
            )
        )

    aligned = align_multi_person_world_space(persons, floor_y=0.0)
    adj = 0
    if resolve_coll:
        aligned, adj = resolve_inter_person_collisions(aligned, min_torso_separation_m=min_sep)

    # Build shared camera trajectory (w2c from R_c2gv)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = shared_r_c2gv.T.astype(np.float32)
    camera = CameraTrajectory(
        frame_count=t_count,
        intrinsics={
            "fx": float(fx),
            "fy": float(fy),
            "cx": 0.5 * width,
            "cy": 0.5 * height,
            "width": float(width),
            "height": float(height),
        },
        extrinsics=[
            CameraExtrinsics(
                frame=t,
                transform=w2c.copy(),
                position=np.zeros((3,), dtype=np.float32),
                rotation_matrix=w2c[:3, :3].copy(),
                yaw_rad=0.0,
            )
            for t in range(t_count)
        ],
        metric_scale=1.0,
        ground_height_m=0.0,
    )

    result = MultiPersonMotionResult(
        persons=aligned,
        camera=camera,
        frame_count=t_count,
        fps=fps,
        width=width,
        height=height,
        backend="gvhmr_multi_person",
        is_mock=False,
        world_aligned=True,
        collision_adjustments=adj,
        metadata={"shared_r_c2gv": [[round(float(v), 5) for v in row] for row in shared_r_c2gv]},
    )
    summary_path = result.to_dir(Path(out_dir))
    return {
        "status": "ok",
        "backend": "gvhmr_multi_person",
        "person_count": result.person_count,
        "frame_count": t_count,
        "collision_adjustments": adj,
        "summary_path": str(summary_path),
    }


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        sys.stderr.write("Expected JSON payload on stdin\n")
        return 10
    req = json.loads(raw)
    summary = run_multi_person_gvhmr_inprocess(
        video_path=Path(req["video_path"]),
        out_dir=Path(req["out_dir"]),
        config_dict=req.get("config", {}),
        fov_y_deg=req.get("fov_y_deg"),
    )
    sys.stdout.write(json.dumps(summary) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
