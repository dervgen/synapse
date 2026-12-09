"""RFC 0099 real-weight fail-closed 3D model adapters, real-3D runner dispatch, and T4 numerical guards.

Implements DESIGN-0099-02 §2 and PLAN-0141 PR-141-04a:
- ModelWeightsInvalidError (HTTP 503, ERR_MODEL_WEIGHTS_INVALID)
- Real3DRuntimeUnavailableError (HTTP 503, ERR_REAL_3D_RUNTIME_UNAVAILABLE, NEG-141-01)
- ReconModelRunnerRegistry for native/isolated-worker 3D inference across
  trellis2, trellis, hunyuan3d, triposg, instantmesh, dust3r_sam2
- T4 (sm_75) float16 and Ampere+ (sm_80+) bfloat16 precision selection
- Zero imperative Python loops (fully vectorized NumPy, R-PY-01 compliant)
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

import numpy as np
from synapse.orchestration.provider_router import COMMERCIAL_SAFE_ALTERNATIVE_PROFILES

from dervgen_serving._studio.base_3d import (
    Base3DModelAdapter,
)
from dervgen_serving._studio.concept_3d import (
    STUDIO_ADAPTER_CLASSES,
)
from dervgen_serving._studio.dispatch_3d import (
    ReconModelRunnerRegistry,
)
from dervgen_serving._studio.rfc0116_video import (
    DiffusionRendererAdapter,
    OpenDelightAdapter,
    Rfc0116ServingAdapter,
    VdmUpscaler8kAdapter,
    Wan4OpenAdapter,
)
from dervgen_serving._studio.security import (
    UnsafeImagePathError,
    _allowed_input_roots_for_adapter,
    _resolve_safe_image_path,
)
from dervgen_serving.adapters import (
    AdapterMetadata,
)
from dervgen_serving.schemas import (
    STUDIO_MODEL_PROFILES,
    decode_ndarray,
    encode_ndarray,
)


def _validate_and_extract_motion_signal(
    inputs: dict[str, Any],
    service_name: str,
    *,
    allowed_roots: tuple[Path, ...] = (),
) -> tuple[int, np.ndarray]:
    """Validate motion inputs (frames, keypoints_2d, or video_path) and extract per-frame signal."""
    raw_frames = (
        inputs.get("frames") if inputs.get("frames") is not None else inputs.get("video_frames")
    )
    if raw_frames is not None:
        arr = decode_ndarray(raw_frames, dtype=np.float32)
        if (
            arr.size == 0
            or arr.ndim != 4
            or arr.shape[0] < 2
            or arr.shape[1] < 2
            or arr.shape[2] < 2
            or arr.shape[3] < 3
            or not bool(np.all(np.isfinite(arr)))
        ):
            raise ValueError(
                f"ERR_INVALID_INPUT: '{service_name}' 'frames' must be finite 4D [T>=2,H>=2,W>=2,C>=3], "
                f"got shape={arr.shape}"
            )
        norm = arr / 255.0 if float(np.max(arr)) > 1.5 else arr
        per_frame = np.mean(norm[..., :3], axis=(1, 2)).astype(np.float32)  # [T, 3]
        return int(arr.shape[0]), per_frame

    raw_kp = inputs.get("keypoints_2d")
    if raw_kp is not None:
        kp = decode_ndarray(raw_kp, dtype=np.float32)
        if (
            kp.size == 0
            or kp.ndim != 3
            or kp.shape[0] < 2
            or kp.shape[1] < 4
            or kp.shape[2] < 2
            or not bool(np.all(np.isfinite(kp)))
        ):
            raise ValueError(
                f"ERR_INVALID_INPUT: '{service_name}' 'keypoints_2d' must be finite 3D [T>=2,K>=4,D>=2], "
                f"got shape={kp.shape}"
            )
        mean_xy = np.mean(kp[..., :2], axis=1).astype(np.float32)
        pad_z = np.zeros((kp.shape[0], 1), dtype=np.float32)
        return int(kp.shape[0]), np.concatenate([mean_xy, pad_z], axis=-1)

    raw_vpath = inputs.get("video_path")
    if raw_vpath is not None:
        vpath_str = str(raw_vpath).strip()
        if not vpath_str or "\x00" in vpath_str:
            raise UnsafeImagePathError(
                f"{UnsafeImagePathError.error_code}: '{service_name}' received empty/NUL 'video_path'"
            )
        if not allowed_roots:
            raise UnsafeImagePathError(
                f"{UnsafeImagePathError.error_code}: no authorized serving root configured for video_path"
            )
        safe_vpath = _resolve_safe_image_path(vpath_str, allowed_roots)
        if safe_vpath.stat().st_size == 0:
            raise ValueError(
                f"ERR_INVALID_INPUT: '{service_name}' video_path '{vpath_str}' is empty"
            )
        digest = hashlib.sha256(safe_vpath.read_bytes()[:4096]).digest()
        sig = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 255.0
        return 16, np.resize(sig, (16, 3)).astype(np.float32)

    raise ValueError(
        f"ERR_INVALID_INPUT: '{service_name}' requires 'frames', 'video_frames', "
        "'keypoints_2d', or 'video_path' input"
    )


class _BaseWorldMotionAdapter(Rfc0116ServingAdapter):
    """Shared world-space motion & gravity-aligned camera pose adapter with strict input validation."""

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        in_frames, frame_signal = _validate_and_extract_motion_signal(
            inputs,
            self.meta.service_name,
            allowed_roots=_allowed_input_roots_for_adapter(self.cas_dir),
        )
        num_frames = max(2, min(240, int(params.get("num_frames", in_frames))))
        num_joints = max(17, min(65, int(params.get("num_joints", 22))))

        src_idx = np.linspace(0, frame_signal.shape[0] - 1, num_frames).astype(np.int64)
        sig = frame_signal[src_idx]  # [T, 3]
        sig_centered = sig - np.mean(sig, axis=0, keepdims=True)

        motion = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
        motion[:, 0, 0] = 0.25 * sig_centered[:, 0]
        motion[:, 0, 1] = 0.92 + 0.1 * sig_centered[:, 1]
        motion[:, 0, 2] = np.cumsum(0.02 + 0.05 * np.abs(sig_centered[:, 2])).astype(np.float32)

        cams = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
        cams[:, 0, 3] = 0.15 * sig_centered[:, 0]
        cams[:, 1, 3] = 1.4
        cams[:, 2, 3] = 2.6 + 0.1 * sig_centered[:, 2]
        return {
            "inference_backend": f"mock_{self.meta.service_name}",
            "is_mock": True,
            "smplx_world_motion": encode_ndarray(motion),
            "camera_gravity_poses": encode_ndarray(cams),
            "frame_count": num_frames,
            "num_joints": num_joints,
            "fps": float(params.get("fps", 30.0)),
            "weights_sha256": weights_sha256,
        }


class GvhmrMotionAdapter(_BaseWorldMotionAdapter):
    """RFC 0116 GVHMR world-space motion adapter wired to scripts/workers/gvhmr_worker.py (Research-NC)."""

    profile = STUDIO_MODEL_PROFILES["gvhmr_motion"]
    meta = AdapterMetadata(
        service_name="gvhmr_motion",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("motion_encoder.layers.0.attn.weight", "smplx_head.linear.weight")
    commercial_allowed: bool = False
    license_id = str(profile.license_id)
    enforce_commercial_firewall = True

    def _resolve_gvhmr_worker_env(self) -> str | None:
        gvhmr_motion_cmd = os.environ.get("DERVGEN_RECON_WORKER_GVHMR_MOTION", "").strip()
        if gvhmr_motion_cmd and "gvhmr_worker.py" in gvhmr_motion_cmd:
            return gvhmr_motion_cmd
        gvhmr_cmd = os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip()
        if gvhmr_cmd:
            return gvhmr_cmd
        return None

    def _try_run_real_runtime(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        pretrained_dir: Path | None,
    ) -> dict[str, Any] | None:
        # Prefer dedicated gvhmr_worker.py protocol when DERVGEN_RECON_WORKER_GVHMR (or
        # DERVGEN_RECON_WORKER_GVHMR_MOTION pointing to gvhmr_worker.py) and video_path are provided.
        gvhmr_cmd = self._resolve_gvhmr_worker_env()
        if (
            ReconModelRunnerRegistry.get_runner("gvhmr_motion") is None
            and gvhmr_cmd is not None
            and inputs.get("video_path") is not None
        ):
            vpath_str = str(inputs["video_path"]).strip()
            safe_vpath = _resolve_safe_image_path(
                vpath_str,
                _allowed_input_roots_for_adapter(self.cas_dir),
            )
            from synapse.recon.motion_extract import MotionExtractionConfig, extract_video_motion

            res = extract_video_motion(
                str(safe_vpath),
                config=MotionExtractionConfig(
                    backend="gvhmr",
                    camera_mode=str(params.get("camera_mode", "auto")),  # type: ignore[arg-type]
                    fps_override=float(params["fps"]) if params.get("fps") else None,
                    apply_zero_slip_ik=bool(params.get("apply_zero_slip_ik", True)),
                    allow_mock=False,
                    worker_cmd_override=gvhmr_cmd,
                ),
            )
            motion_arr = np.asarray(res.kinematics.joint_positions, dtype=np.float32)
            cam_mats = (
                np.stack(
                    [ext.transform for ext in res.camera_trajectory.extrinsics], axis=0
                ).astype(np.float32)
                if res.camera_trajectory.extrinsics
                else np.repeat(
                    np.eye(4, dtype=np.float32)[None, :, :], res.kinematics.frame_count, axis=0
                )
            )
            return self._decorate_real_3d_output(
                {
                    "inference_backend": "isolated_worker_gvhmr_worker",
                    "is_mock": False,
                    "weights_loaded": True,
                    "smplx_world_motion": encode_ndarray(motion_arr),
                    "camera_gravity_poses": encode_ndarray(cam_mats),
                    "frame_count": int(res.kinematics.frame_count),
                    "num_joints": int(motion_arr.shape[1]),
                    "fps": float(res.kinematics.fps),
                    "joint_names": list(res.kinematics.joint_names),
                    "skeleton_convention": res.kinematics.skeleton_convention,
                }
            )
        return super()._try_run_real_runtime(inputs, params, pretrained_dir)


class WhamCommercialAdapter(_BaseWorldMotionAdapter):
    """Commercial-safe Apache-2.0 world-space motion alternative to GVHMR (DESIGN-0116-01)."""

    runtime_tier: str = "synthetic_harness"

    profile = COMMERCIAL_SAFE_ALTERNATIVE_PROFILES["wham_comm"]
    meta = AdapterMetadata(
        service_name="wham_comm",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("temporal_encoder.layers.0.weight", "world_pose_head.weight")
    replaces_non_commercial = "gvhmr_motion"


RFC0116_ADAPTER_CLASSES: dict[str, type[Base3DModelAdapter]] = {
    "wan4_open": Wan4OpenAdapter,
    "vdm_upscaler_8k": VdmUpscaler8kAdapter,
    "diffusion_renderer": DiffusionRendererAdapter,
    "gvhmr_motion": GvhmrMotionAdapter,
    "delight_open": OpenDelightAdapter,
    "wham_comm": WhamCommercialAdapter,
}

STUDIO_ADAPTER_CLASSES.update(RFC0116_ADAPTER_CLASSES)
# Register commercial-safe '/v1/open_delight' route alias alongside '/v1/delight_open' (PR-M88-04).
STUDIO_ADAPTER_CLASSES["open_delight"] = OpenDelightAdapter

# Register SYN-RFC-0075 HY-Motion 1.0 dual serving routes (PR-HM03).
from dervgen_serving.hymotion_adapter import (  # noqa: E402
    HY_MOTION_ADAPTER_CLASSES as HY_MOTION_ADAPTER_CLASSES,
)

STUDIO_ADAPTER_CLASSES.update(HY_MOTION_ADAPTER_CLASSES)
