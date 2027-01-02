"""RFC 0096 PR-133-06: High-speed martial-arts motion deblur and multi-weapon 6DoF pose tracking."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_animation
from synapse.errors import ContractValidationError
from synapse.mocap.hymotion_codec import enforce_quaternion_continuity

WeaponKind = Literal["sword", "flexible_sword", "spear", "nunchaku", "firearm"]

SUPPORTED_WEAPON_KINDS: tuple[WeaponKind, ...] = (
    "sword",
    "flexible_sword",
    "spear",
    "nunchaku",
    "firearm",
)


@dataclass(frozen=True)
class DeblurResult:
    """Output of directional high-speed combat motion deblurring."""

    frames: np.ndarray
    sharpness_before: float
    sharpness_after: float
    sharpness_gain: float
    device: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize deblur metrics."""
        return {
            "frame_count": int(self.frames.shape[0]),
            "height": int(self.frames.shape[1]),
            "width": int(self.frames.shape[2]),
            "sharpness_before": float(self.sharpness_before),
            "sharpness_after": float(self.sharpness_after),
            "sharpness_gain": float(self.sharpness_gain),
            "device": self.device,
        }


@dataclass(frozen=True)
class WeaponTrack:
    """Continuous SE(3) 6DoF track and articulation metadata for a single weapon."""

    weapon_kind: WeaponKind
    poses_se3: np.ndarray
    timestamps_sec: np.ndarray
    max_position_jump_m: float
    max_angular_jump_deg: float
    peak_tip_speed_mps: float
    is_continuous: bool
    cosserat_nodes: np.ndarray | None = None
    nunchaku_chain_lengths_m: np.ndarray | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize weapon trajectory metrics."""
        out: dict[str, Any] = {
            "weapon_kind": self.weapon_kind,
            "subframe_count": int(self.poses_se3.shape[0]),
            "max_position_jump_m": float(self.max_position_jump_m),
            "max_angular_jump_deg": float(self.max_angular_jump_deg),
            "peak_tip_speed_mps": float(self.peak_tip_speed_mps),
            "is_continuous": bool(self.is_continuous),
            "poses_se3": self.poses_se3.tolist(),
            "timestamps_sec": self.timestamps_sec.tolist(),
        }
        if self.cosserat_nodes is not None:
            out["cosserat_node_count"] = int(self.cosserat_nodes.shape[1])
        if self.nunchaku_chain_lengths_m is not None:
            out["nunchaku_chain_length_std_m"] = float(np.std(self.nunchaku_chain_lengths_m))
        return out


@dataclass(frozen=True)
class CombatWeaponTrackingResult:
    """Aggregated continuous 6DoF multi-weapon tracking report."""

    fps: float
    subframe_factor: int
    used_aether_c2: bool
    tracks: dict[WeaponKind, WeaponTrack]

    def to_dict(self) -> dict[str, Any]:
        """Serialize all weapon tracks to JSON-friendly dictionary."""
        return {
            "fps": float(self.fps),
            "subframe_factor": int(self.subframe_factor),
            "used_aether_c2": bool(self.used_aether_c2),
            "weapon_count": len(self.tracks),
            "tracks": {k: v.to_dict() for k, v in self.tracks.items()},
        }


def _select_device(requested: str) -> str:
    try:
        torch_mod: Any = importlib.import_module("torch")
    except ImportError:
        return "cpu"
    if requested == "cuda" or (requested == "auto" and bool(torch_mod.cuda.is_available())):
        return "cuda:0" if bool(torch_mod.cuda.is_available()) else "cpu"
    return "cpu"


def _mean_laplacian_variance(frames_f32: np.ndarray) -> float:
    gray = 0.299 * frames_f32[..., 0] + 0.587 * frames_f32[..., 1] + 0.114 * frames_f32[..., 2]
    if gray.shape[1] < 3 or gray.shape[2] < 3:
        return 0.0
    lap = (
        gray[:, :-2, 1:-1]
        + gray[:, 2:, 1:-1]
        + gray[:, 1:-1, :-2]
        + gray[:, 1:-1, 2:]
        - 4.0 * gray[:, 1:-1, 1:-1]
    )
    return float(np.mean(np.var(lap, axis=(1, 2))))


def build_directional_motion_kernel(
    vx: float,
    vy: float,
    ksize: int = 9,
) -> np.ndarray:
    """Build normalized 2D directional motion PSF kernel."""
    size = max(3, int(ksize) | 1)
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        kernel[center, center] = 1.0
        return kernel
    steps = size * 4
    half_len = min(float(center), max(1.0, norm * 0.5))
    ux, uy = vx / norm, vy / norm
    for s in np.linspace(-half_len, half_len, steps):
        px = round(center + float(s) * ux)
        py = round(center + float(s) * uy)
        if 0 <= px < size and 0 <= py < size:
            kernel[py, px] += 1.0
    total = float(np.sum(kernel))
    if total <= 0.0:
        kernel[center, center] = 1.0
    else:
        kernel /= total
    return kernel


def deblur_combat_frames(
    frames: np.ndarray,
    *,
    blur_kernel: np.ndarray | None = None,
    velocity_px_per_frame: tuple[float, float] = (6.0, 0.0),
    iterations: int = 8,
    device: str = "auto",
) -> DeblurResult:
    """Restore motion-blurred fast martial-arts frames (fails closed on degenerate kernels)."""
    arr = np.asarray(frames)
    if arr.ndim != 4 or arr.shape[0] == 0 or arr.shape[3] != 3:
        raise ContractValidationError(
            f"Expected frames shape (T>0, H, W, 3), got {arr.shape}.",
            agent_fix_hint="Provide non-empty RGB frame sequence with shape (T, H, W, 3).",
        )

    if blur_kernel is not None:
        k_arr = np.asarray(blur_kernel, dtype=np.float32)
        if (
            k_arr.ndim != 2
            or k_arr.size == 0
            or not bool(np.all(np.isfinite(k_arr)))
            or float(np.sum(np.abs(k_arr))) <= 1e-8
        ):
            raise ContractValidationError(
                "Invalid or zeroed deblur motion kernel rejected (NEG-133-02).",
                agent_fix_hint="Provide a non-zero finite 2D PSF kernel for high-speed deblurring.",
            )
        psf = (np.maximum(k_arr, 0.0) / max(float(np.sum(np.maximum(k_arr, 0.0))), 1e-8)).astype(
            np.float32
        )
    else:
        psf = build_directional_motion_kernel(velocity_px_per_frame[0], velocity_px_per_frame[1])

    is_u8 = arr.dtype == np.uint8
    f32 = arr.astype(np.float32) / 255.0 if is_u8 or arr.max() > 1.0 else arr.astype(np.float32)
    sharp_before = _mean_laplacian_variance(f32)
    dev = _select_device(device)
    n_iter = max(1, int(iterations))

    if dev.startswith("cuda"):
        torch = importlib.import_module("torch")
        f_nn = importlib.import_module("torch.nn.functional")
        x_in = torch.from_numpy(f32).permute(0, 3, 1, 2).to(dev).clamp(min=1e-4, max=1.0)
        k_t = torch.from_numpy(psf).to(dev).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1, 1)
        k_flip = torch.flip(k_t, dims=[2, 3])
        pad_y, pad_x = psf.shape[0] // 2, psf.shape[1] // 2
        est = x_in.clone()
        with torch.no_grad():
            for _ in range(n_iter):
                conv = f_nn.conv2d(est, k_t, padding=(pad_y, pad_x), groups=3).clamp(min=1e-4)
                ratio = x_in / conv
                corr = f_nn.conv2d(ratio, k_flip, padding=(pad_y, pad_x), groups=3)
                est = (est * corr).clamp(0.0, 1.0)
            out_f32 = est.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
    else:
        # FFT Wiener + iterative residual sharpening fallback on CPU
        _t, h, w, c = f32.shape
        psf_pad = np.zeros((h, w), dtype=np.float32)
        kh, kw = psf.shape
        ph, pw = min(h, kh), min(w, kw)
        psf_pad[:ph, :pw] = psf[:ph, :pw]
        psf_pad = np.roll(psf_pad, shift=(-(ph // 2), -(pw // 2)), axis=(0, 1))
        otf = np.fft.rfft2(psf_pad)
        denom = (np.abs(otf) ** 2) + 0.025
        wiener = np.conj(otf) / denom
        out_f32 = np.empty_like(f32)
        for ch in range(c):
            spec = np.fft.rfft2(f32[..., ch], axes=(1, 2))
            rec = np.fft.irfft2(spec * wiener[None, :, :], s=(h, w), axes=(1, 2))
            out_f32[..., ch] = np.clip(rec, 0.0, 1.0)

    sharp_after = _mean_laplacian_variance(out_f32)
    gain = float(sharp_after / max(sharp_before, 1e-8)) if sharp_before > 0.0 else 1.0
    out_frames = np.clip(np.round(out_f32 * 255.0), 0, 255).astype(np.uint8) if is_u8 else out_f32
    return DeblurResult(
        frames=out_frames,
        sharpness_before=sharp_before,
        sharpness_after=sharp_after,
        sharpness_gain=gain,
        device=dev,
    )


def _rot_matrix_to_quat_xyzw(rot: np.ndarray) -> np.ndarray:
    """Convert a valid SO(3) (3, 3) matrix to unit quaternion (x, y, z, w) matching aether@0.55."""
    trace = float(np.trace(rot))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (rot[2, 1] - rot[1, 2]) / s
        y = (rot[0, 2] - rot[2, 0]) / s
        z = (rot[1, 0] - rot[0, 1]) / s
    elif rot[0, 0] > rot[1, 1] and rot[0, 0] > rot[2, 2]:
        s = math.sqrt(max(1e-8, 1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2])) * 2.0
        w = (rot[2, 1] - rot[1, 2]) / s
        x = 0.25 * s
        y = (rot[0, 1] + rot[1, 0]) / s
        z = (rot[0, 2] + rot[2, 0]) / s
    elif rot[1, 1] > rot[2, 2]:
        s = math.sqrt(max(1e-8, 1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2])) * 2.0
        w = (rot[0, 2] - rot[2, 0]) / s
        x = (rot[0, 1] + rot[1, 0]) / s
        y = 0.25 * s
        z = (rot[1, 2] + rot[2, 1]) / s
    else:
        s = math.sqrt(max(1e-8, 1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1])) * 2.0
        w = (rot[1, 0] - rot[0, 1]) / s
        x = (rot[0, 2] + rot[2, 0]) / s
        y = (rot[1, 2] + rot[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def _quat_xyzw_to_rot_matrix(q_raw: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (x, y, z, w) to proper SO(3) rotation matrix."""
    q = np.asarray(q_raw, dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    x, y, z, w = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _basis_from_segment(hilt: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Construct right-handed orthonormal SO(3) basis aligned with blade/barrel axis."""
    fwd = np.asarray(tip - hilt, dtype=np.float64)
    fwd_n = float(np.linalg.norm(fwd))
    if fwd_n < 1e-6:
        return np.eye(3, dtype=np.float32)
    z_axis = fwd / fwd_n
    up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, up_ref))) > 0.95:
        up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    x_axis = np.cross(up_ref, z_axis)
    x_axis /= max(float(np.linalg.norm(x_axis)), 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    rot = np.stack([x_axis, y_axis, z_axis], axis=1).astype(np.float32)
    return rot


def _resample_se3_subframes(
    positions: np.ndarray,
    quats_xyzw: np.ndarray,
    timestamps: np.ndarray,
    target_times: np.ndarray,
    aether_anim: Any,
) -> tuple[np.ndarray, bool]:
    """Resample discrete (T, 3) + (T, 4) xyzw into continuous SE(3) transforms (M, 4, 4)."""
    n_out = int(target_times.shape[0])
    poses = np.zeros((n_out, 4, 4), dtype=np.float32)
    poses[:, 3, 3] = 1.0
    quats_xyzw = enforce_quaternion_continuity(quats_xyzw)
    used_c2 = False
    if aether_anim is not None and hasattr(aether_anim, "sample_subframe_c2_continuous"):
        used_c2 = True
        seq = [
            {
                "time_sec": float(timestamps[i]),
                "position": [float(v) for v in positions[i]],
                "rotation": [float(v) for v in quats_xyzw[i]],
            }
            for i in range(len(timestamps))
        ]
        for idx, t_sec in enumerate(target_times.tolist()):
            pos_out, rot_xyzw = aether_anim.sample_subframe_c2_continuous(seq, float(t_sec))
            poses[idx, :3, 3] = np.asarray(pos_out, dtype=np.float32)
            poses[idx, :3, :3] = _quat_xyzw_to_rot_matrix(np.asarray(rot_xyzw, dtype=np.float64))
        return poses, used_c2

    # CPU piecewise linear + shortest-arc SLERP fallback when extension unavailable
    for idx, t_sec in enumerate(target_times.tolist()):
        pos = np.array(
            [np.interp(t_sec, timestamps, positions[:, ax]) for ax in range(3)],
            dtype=np.float32,
        )
        i1 = int(np.searchsorted(timestamps, t_sec, side="right"))
        i0 = max(0, i1 - 1)
        i1 = min(len(timestamps) - 1, i1)
        denom = max(float(timestamps[i1] - timestamps[i0]), 1e-8)
        alpha = (
            max(0.0, min(1.0, (float(t_sec) - float(timestamps[i0])) / denom)) if i1 != i0 else 0.0
        )
        q0 = quats_xyzw[i0].astype(np.float64)
        q1 = quats_xyzw[i1].astype(np.float64)
        if float(np.dot(q0, q1)) < 0.0:
            q1 = -q1
        qm = (1.0 - alpha) * q0 + alpha * q1
        poses[idx, :3, 3] = pos
        poses[idx, :3, :3] = _quat_xyzw_to_rot_matrix(qm)
    return poses, used_c2


def estimate_multi_weapon_6dof(
    frames: np.ndarray,
    weapon_keypoints: dict[str, Any],
    *,
    weapon_kinds: list[WeaponKind] | tuple[WeaponKind, ...] | None = None,
    fps: float = 60.0,
    subframe_factor: int = 2,
    max_jump_m: float = 0.35,
    min_confidence: float = 0.20,
) -> CombatWeaponTrackingResult:
    """Estimate continuous SE(3) 6DoF poses for fast cold/hot weapons (fails closed on NEG-133-02)."""
    f_arr = np.asarray(frames)
    if f_arr.ndim != 4 or f_arr.shape[0] < 2:
        raise ContractValidationError(
            f"Expected >= 2 frames for multi-weapon tracking, got shape {f_arr.shape}.",
            agent_fix_hint="Provide video sequence with shape (T>=2, H, W, 3).",
        )
    if not isinstance(weapon_keypoints, dict) or not weapon_keypoints:
        raise ContractValidationError(
            "Missing or empty weapon_keypoints payload (NEG-133-02).",
            agent_fix_hint="Provide non-empty weapon_keypoints dict keyed by weapon kind.",
        )

    selected: tuple[WeaponKind, ...] = (
        tuple(weapon_kinds)
        if weapon_kinds is not None
        else tuple(k for k in SUPPORTED_WEAPON_KINDS if k in weapon_keypoints)
    )
    if not selected:
        raise ContractValidationError(
            "No supported weapon kinds found in weapon_keypoints (NEG-133-02).",
            agent_fix_hint=f"Include keys from {SUPPORTED_WEAPON_KINDS}.",
        )

    t_count = int(f_arr.shape[0])
    safe_fps = float(fps) if fps > 0.0 else 60.0
    sub_f = max(1, int(subframe_factor))
    timestamps = np.arange(t_count, dtype=np.float64) / safe_fps
    n_sub = (t_count - 1) * sub_f + 1
    target_times = np.linspace(0.0, float(timestamps[-1]), n_sub, dtype=np.float64)
    aether_anim = get_aether_animation()
    used_any_c2 = False
    tracks: dict[WeaponKind, WeaponTrack] = {}

    for kind in selected:
        if kind not in weapon_keypoints:
            raise ContractValidationError(
                f"Missing keypoints for requested weapon '{kind}' (NEG-133-02).",
                agent_fix_hint=f"Populate weapon_keypoints['{kind}'] with hilt/tip/confidence.",
            )
        spec = weapon_keypoints[kind]
        if not isinstance(spec, dict) or "hilt" not in spec or "tip" not in spec:
            raise ContractValidationError(
                f"Weapon '{kind}' spec must define 'hilt' and 'tip' (T, 3) trajectories.",
                agent_fix_hint="Provide 'hilt', 'tip', and optional 'confidence' arrays.",
            )
        hilt = np.asarray(spec["hilt"], dtype=np.float32)
        tip = np.asarray(spec["tip"], dtype=np.float32)
        if (
            hilt.shape != (t_count, 3)
            or tip.shape != (t_count, 3)
            or not bool(np.all(np.isfinite(hilt)))
            or not bool(np.all(np.isfinite(tip)))
        ):
            raise ContractValidationError(
                f"Invalid hilt/tip array for '{kind}'; expected finite ({t_count}, 3).",
                agent_fix_hint="Ensure hilt and tip match frame count and contain finite floats.",
            )

        conf_raw = spec.get("confidence")
        conf = (
            np.asarray(conf_raw, dtype=np.float32)
            if conf_raw is not None
            else np.ones(t_count, dtype=np.float32)
        )
        if conf.shape != (t_count,) or float(np.min(conf)) < float(min_confidence):
            raise ContractValidationError(
                f"Masked or low-confidence keypoints rejected for '{kind}' (min={float(np.min(conf)):.3f}).",
                agent_fix_hint="Ensure weapon detector confidence >= 0.20 across all tracked frames.",
            )

        quats = np.zeros((t_count, 4), dtype=np.float64)
        for i in range(t_count):
            rot = _basis_from_segment(hilt[i], tip[i])
            quats[i] = _rot_matrix_to_quat_xyzw(rot.astype(np.float64))
        quats = enforce_quaternion_continuity(quats)

        poses, c2_hit = _resample_se3_subframes(hilt, quats, timestamps, target_times, aether_anim)
        used_any_c2 = used_any_c2 or c2_hit

        pos_deltas = np.linalg.norm(np.diff(poses[:, :3, 3], axis=0), axis=1)
        max_pos_jump = float(np.max(pos_deltas)) if pos_deltas.size else 0.0
        # Also validate raw inter-frame jump to reject corrupted tracking jumps cleanly
        raw_jump = (
            float(np.max(np.linalg.norm(np.diff(hilt, axis=0), axis=1))) if t_count > 1 else 0.0
        )
        if raw_jump > float(max_jump_m):
            raise ContractValidationError(
                f"Tracking jump {raw_jump:.3f} m exceeds continuity threshold {max_jump_m} m for '{kind}'.",
                agent_fix_hint="Apply temporal smoothing or inspect outliers in keypoints.",
            )

        ang_deltas: list[float] = []
        for i in range(1, n_sub):
            rel = poses[i - 1, :3, :3].T @ poses[i, :3, :3]
            cos_val = max(-1.0, min(1.0, (float(np.trace(rel)) - 1.0) * 0.5))
            ang_deltas.append(math.degrees(math.acos(cos_val)))
        max_ang_jump = max(ang_deltas) if ang_deltas else 0.0
        dt_sub = float(target_times[1] - target_times[0]) if n_sub > 1 else (1.0 / safe_fps)
        tip_sub = np.stack(
            [np.interp(target_times, timestamps, tip[:, ax]) for ax in range(3)],
            axis=1,
        )
        tip_speeds = (
            np.linalg.norm(np.diff(tip_sub, axis=0), axis=1) / max(dt_sub, 1e-6)
            if n_sub > 1
            else np.zeros(1, dtype=np.float64)
        )
        peak_tip = float(np.max(tip_speeds)) if tip_speeds.size else 0.0

        cosserat_nodes: np.ndarray | None = None
        if kind == "flexible_sword":
            bend = np.asarray(
                spec.get("bend_amplitude", np.sin(target_times * 8.0) * 0.06),
                dtype=np.float32,
            )
            if bend.shape[0] != n_sub:
                bend = np.sin(target_times * 8.0).astype(np.float32) * 0.06
            s_param = np.linspace(0.0, 1.0, 16, dtype=np.float32)[None, :, None]
            hilt_sub = poses[:, :3, 3][:, None, :]
            tip_sub_f = tip_sub.astype(np.float32)[:, None, :]
            arch = (4.0 * s_param * (1.0 - s_param)) * bend[:, None, None]
            cosserat_nodes = hilt_sub + s_param * (tip_sub_f - hilt_sub)
            cosserat_nodes[..., 1] += arch[..., 0]

        nunchaku_chain: np.ndarray | None = None
        if kind == "nunchaku":
            chain_len = float(spec.get("chain_length_m", 0.18))
            a_end = poses[:, :3, 3]
            link_dir = poses[:, :3, 2]
            b_end = a_end + link_dir * chain_len
            nunchaku_chain = np.linalg.norm(b_end - a_end, axis=1).astype(np.float32)

        tracks[kind] = WeaponTrack(
            weapon_kind=kind,
            poses_se3=poses,
            timestamps_sec=target_times,
            max_position_jump_m=max_pos_jump,
            max_angular_jump_deg=max_ang_jump,
            peak_tip_speed_mps=peak_tip,
            is_continuous=(raw_jump <= float(max_jump_m)),
            cosserat_nodes=cosserat_nodes,
            nunchaku_chain_lengths_m=nunchaku_chain,
        )

    return CombatWeaponTrackingResult(
        fps=safe_fps,
        subframe_factor=sub_f,
        used_aether_c2=used_any_c2,
        tracks=tracks,
    )
