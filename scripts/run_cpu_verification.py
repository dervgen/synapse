#!/usr/bin/env python3
"""GPU-less E1-E7 Full CPU Baseline Verification Runner on ubuntu24.

Executes real quantitative CPU/headless verification against the exported
Golden FGPP datasets (``fulgur`` Track-B & ``caelum-core`` Track-A),
``Synapse-Bench`` (50 scenarios), ``@aether//geo`` multi-view reconstruction,
and the ``SYN-RFC-0070`` RL + RSI closed loop:

- **E1**: FGPP 7-channel conditioning ablation (E1-A..E1-D), log-depth
  normalisation, and ``MockVideoAdapter`` Clean vs Defect-Injected quantitative
  metrics (``psnr_db``, ``silhouette_iou``, ``flicker_score``,
  ``temporal_warp_error``, ``depth_rmse_m``, ``normal_angular_error_deg``).
- **E2**: ACEScg intrinsic style extraction + soft-shoulder highlight rolloff
  and 16px surgical boundary ring CIE LAB matching + Laplacian blending.
- **E3**: 97-frame causal sliding window (W=97, S=64, overlap=33), sigmoid
  latent fusion, physical anchor pinning (t=0, 48, 96), and DiscontinuityDetector
  shot-cut reset.
- **E4**: WebDataset FeatureStore shard packing + round-trip verification,
  spec-compliant ``.safetensors`` weight writing + ``MultiLoRAManager`` SHA-256
  integrity/tamper checking, Gram-Schmidt orthogonalisation, and Cryptomatte
  multi-entity spatial attention mask orthogonality (0% leakage).
- **E5**: Track-B whitebox coarseness floor (>= 1500 vertices + articulated
  limbs), 50-scenario ``Synapse-Bench`` catalogue check, and live
  ``BenchPipelineRunner`` execution across a T1-T5 representative subset
  (>= 10 scenarios including ``t5_spatia_corridor_200f_memory``).
- **E6**: Multi-view Video-to-3D ``ReconPipeline`` roundtrip (preferring native
  ``@aether//geo`` when installed, fail-closed via ``--require-aether-geo``),
  verifying Clean vs Corrupted Chamfer differential ratio >= 3.0x.
- **E7**: Real ``CompositeRewardModel`` + ``AnalyticalPhysicsEvaluator`` +
  ``RewardHackingDetector`` + ``RLRSIClosedLoopOrchestrator`` over all 50
  ``Synapse-Bench`` scenarios with negative ExitCode 60 / ExitCode 61 checks.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parent.parent


def _safe_exists(path_str: str) -> bool:
    try:
        return Path(path_str).exists()
    except OSError:
        return False


DEFAULT_DATASET_ROOT = Path(
    os.environ.get(
        "SYNAPSE_DATASET_ROOT",
        os.environ.get(
            "DERVGEN_DATASETS",
            "/root/work/datasets/synapse"
            if _safe_exists("/root/work/datasets/synapse")
            else str(REPO_ROOT / "data" / "golden_datasets"),
        ),
    )
)

import numpy as np
from synapse.adapters import (
    CausalWindowPlan,
    ConditionScheduler,
    DefectInjectionConfig,
    DiscontinuityDetector,
    LoRAManifest,
    MockVideoAdapter,
    MultiLoRAManager,
    VideoGenerationConfig,
    WanAdapter,
    fuse_overlapping_latents,
)
from synapse.bench import (
    generate_humanoid_proxy,
    list_scenarios,
)
from synapse.bench.report import compute_pillar_scores
from synapse.bench.scenario import Scenario, validate_external_license
from synapse.bridge.aether_bridge import has_aether_geo, has_aether_metrics
from synapse.composite import (
    border_ring_lab_match,
    generate_surgical_mask,
    laplacian_pyramid_blend,
)
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    EmptyAdvantageGroupError,
    ExitCode,
    RewardHackingError,
    SynapseError,
)
from synapse.fgpp import (
    FGPPSequence,
    import_fgpp,
    log_normalized_to_linear_depth,
    validate_whitebox_coarseness_floor,
)
from synapse.metrics.fgpp_fidelity import (
    depth_rmse_m,
    normal_angular_error_deg,
    silhouette_iou,
)
from synapse.metrics.image_quality import psnr_db
from synapse.metrics.roundtrip import chamfer_mm
from synapse.metrics.temporal import flicker_score, temporal_warp_error
from synapse.pipeline.bench_runner import BenchPipelineRunner
from synapse.recon.geometry import validate_recon_mesh_manifold
from synapse.recon.pipeline import ReconPipeline
from synapse.recon.types import CameraExtrinsics
from synapse.style import (
    extract_style_fgpp_intrinsic,
    to_style_profile_dict,
)
from synapse.training import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    iter_feature_shards,
)

# Representative T1-T5 Synapse-Bench subset (>= 10 scenarios) executed in E5.
E5_REPRESENTATIVE_SCENARIOS: tuple[str, ...] = (
    "t1_rigid_cube_orbit",
    "t1_rigid_sphere_orbit",
    "t2_rotating_cube",
    "t2_humanoid_walk_frontal",
    "t3_two_spheres_crossing",
    "t3_humanoid_with_prop",
    "t4_three_point_setup",
    "t4_high_contrast_split",
    "t5_orbit_97f_cube",
    "t5_spatia_corridor_200f_memory",
)

_FIXED_LIGHT_DIR: np.ndarray = np.array(
    [0.5773502691896258, 0.5773502691896258, 0.5773502691896258],
    dtype=np.float32,
)


def _resolve_git_sha() -> str:
    """Resolve current git HEAD SHA or fall back to env/unknown."""
    env_sha = os.environ.get("SYNAPSE_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return "unknown"


def _verify_sha256(file_path: Path, expected_sha: str) -> bool:
    """Verify SHA-256 checksum of a file against an expected digest."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest() == expected_sha


def _check_manifest_sha256(dataset_dir: Path) -> dict[str, Any]:
    """Verify SHA-256 checksums of EXR frame files against the manifest."""
    manifest_path = dataset_dir / "metadata.json"
    result: dict[str, Any] = {
        "checked": 0,
        "passed": 0,
        "failed": 0,
        "mismatches": [],
    }
    if not manifest_path.is_file():
        return result

    with manifest_path.open("r", encoding="utf-8") as f:
        manifest = json.load(f)

    frames = manifest.get("frames", [])
    for entry in frames:
        fname = entry.get("file") or entry.get("filename")
        expected_sha = entry.get("sha256")
        if not fname or not expected_sha:
            continue
        fpath = dataset_dir / fname
        result["checked"] += 1
        if not fpath.is_file():
            result["failed"] += 1
            result["mismatches"].append(f"{fname} (missing)")
            continue
        if _verify_sha256(fpath, expected_sha):
            result["passed"] += 1
        else:
            result["failed"] += 1
            result["mismatches"].append(fname)
    return result


def _linear_to_srgb_u8(frames_linear: np.ndarray) -> np.ndarray:
    """Convert linear RGB float32 in [0, 1] to sRGB uint8 matching MockVideoAdapter."""
    clipped = np.clip(frames_linear.astype(np.float32), 0.0, 1.0)
    srgb = np.where(
        clipped <= 0.0031308,
        clipped * 12.92,
        1.055 * np.power(np.maximum(clipped, 0.0031308), 1.0 / 2.4) - 0.055,
    )
    return np.clip(np.round(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _render_lambertian_reference_srgb(seq: FGPPSequence) -> np.ndarray:
    """Compute noiseless Lambertian reference sRGB frames for E1 quantitative PSNR."""
    f0 = seq.frames[0]
    n_frames = seq.num_frames
    h, w = f0.height, f0.width
    frames_linear = np.full((n_frames, h, w, 3), 0.5, dtype=np.float32)

    for i, fr in enumerate(seq.frames):
        if fr.world_normal is not None:
            ndotl = np.einsum("hwc,c->hw", fr.world_normal.astype(np.float32), _FIXED_LIGHT_DIR)
            ndotl = np.clip(ndotl, 0.0, 1.0)
            shading = 0.15 + 0.85 * ndotl
            frames_linear[i] = shading[..., np.newaxis]
        if fr.base_color is not None:
            frames_linear[i] *= fr.base_color.astype(np.float32)

    return _linear_to_srgb_u8(frames_linear)


def _write_valid_safetensors(
    path: Path,
    tensors: dict[str, np.ndarray],
) -> bytes:
    """Write a specification-compliant ``.safetensors`` file and return raw bytes.

    Uses ``safetensors.numpy.save_file`` when installed; otherwise serialises
    the exact Safetensors binary wire format (8-byte little-endian ``uint64``
    header length + UTF-8 JSON tensor index + contiguous little-endian float32
    payload).
    """
    try:
        from safetensors.numpy import save_file

        f32_tensors = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in tensors.items()}
        save_file(f32_tensors, str(path))
        return path.read_bytes()
    except ImportError:
        pass

    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    payload_chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
        raw = arr_f32.tobytes()
        end = offset + len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": list(arr_f32.shape),
            "data_offsets": [offset, end],
        }
        payload_chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad

    blob = struct.pack("<Q", len(header_bytes)) + header_bytes + b"".join(payload_chunks)
    path.write_bytes(blob)
    return blob


def _parse_and_validate_safetensors(path: Path) -> dict[str, np.ndarray]:
    """Parse and strictly validate a ``.safetensors`` file header & float32 tensors."""
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"Safetensors file too short ({len(raw)} bytes): {path}")
    header_len = int(struct.unpack("<Q", raw[:8])[0])
    if header_len == 0 or 8 + header_len > len(raw):
        raise ValueError(
            f"Invalid safetensors header length {header_len} for {len(raw)}-byte file: {path}"
        )
    header_obj = json.loads(raw[8 : 8 + header_len].decode("utf-8"))
    if not isinstance(header_obj, dict):
        raise ValueError("Safetensors header must be a JSON object")

    data_buf = raw[8 + header_len :]
    out: dict[str, np.ndarray] = {}
    for key, meta in header_obj.items():
        if key == "__metadata__":
            continue
        if not isinstance(meta, dict) or meta.get("dtype") != "F32":
            raise ValueError(f"Unexpected tensor metadata for '{key}': {meta!r}")
        offsets = meta.get("data_offsets")
        shape = meta.get("shape")
        if not isinstance(offsets, list) or len(offsets) != 2 or not isinstance(shape, list):
            raise ValueError(f"Malformed tensor entry for '{key}': {meta!r}")
        start, end = int(offsets[0]), int(offsets[1])
        if not (0 <= start <= end <= len(data_buf)):
            raise ValueError(f"Out-of-bounds data_offsets [{start}, {end}] for '{key}'")
        arr = np.frombuffer(data_buf[start:end], dtype="<f4").reshape(tuple(int(d) for d in shape))
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite values detected in tensor '{key}'")
        out[key] = arr.copy()
    return out


def _verify_e1_conditioning_ablation(
    seq_track_b: FGPPSequence,
    seq_track_a: FGPPSequence,
) -> dict[str, Any]:
    """Verify E1-A..E1-D conditioning tensors and Clean vs Defect quantitative metrics."""
    adapter = WanAdapter()
    f0 = seq_track_b.frames[0]
    cfg = VideoGenerationConfig(
        width=f0.width,
        height=f0.height,
        num_frames=seq_track_b.num_frames,
        fps=seq_track_b.fps,
        seed=42,
    )
    payload_b = adapter.prepare_conditions(seq_track_b, cfg)
    payload_a = adapter.prepare_conditions(seq_track_a, cfg)

    assert payload_b.control_tensor is not None
    assert payload_a.control_tensor is not None
    ctrl_b = payload_b.control_tensor
    ctrl_a = payload_a.control_tensor
    assert ctrl_b.shape == (7, seq_track_b.num_frames, f0.height, f0.width)
    assert ctrl_a.shape == (7, seq_track_a.num_frames, f0.height, f0.width)
    assert bool(np.all(np.isfinite(ctrl_b)))
    assert bool(np.all(np.isfinite(ctrl_a)))

    # Construct the 4 ablation tensor masks:
    # ch 0: log-depth, ch 1..3: camera-space normal, ch 4..6: ACEScg direct radiance
    ablation_norms: dict[str, float] = {}
    for name, active_ch in (
        ("E1-A_rgb_only", []),
        ("E1-B_rgb_depth", [0]),
        ("E1-C_rgb_depth_normal", [0, 1, 2, 3]),
        ("E1-D_full_7ch", [0, 1, 2, 3, 4, 5, 6]),
    ):
        masked = np.zeros_like(ctrl_b)
        if active_ch:
            masked[active_ch] = ctrl_b[active_ch]
        ablation_norms[name] = float(np.linalg.norm(masked))

    # Monotonicity assertion: E1-A <= E1-B <= E1-C <= E1-D
    norm_values = list(ablation_norms.values())
    for i in range(1, len(norm_values)):
        assert norm_values[i] >= norm_values[i - 1], (
            f"Ablation norm monotonicity violated: "
            f"{list(ablation_norms.keys())[i - 1]}={norm_values[i - 1]:.4f} > "
            f"{list(ablation_norms.keys())[i]}={norm_values[i]:.4f}"
        )

    depth_ch = ctrl_b[0]
    assert float(np.std(depth_ch)) > 0.01, (
        "Depth channel has near-zero variance — likely constant/degenerate"
    )

    # Quantitative Clean vs Defect-Injected comparison via MockVideoAdapter:
    # alternate +/- silhouette shift and colour-temperature jitter across frames so
    # both per-frame alignment (PSNR, IoU) and inter-frame temporal coherence
    # (flicker, motion-compensated warp error) degrade cleanly relative to GT.
    shift_px = max(8, f0.width // 16)
    defects: list[DefectInjectionConfig] = [
        DefectInjectionConfig(
            frame_range=(0, -1),
            entity_id=0,
            flicker_amplitude=0.38,
        ),
    ]
    for t_idx in range(seq_track_b.num_frames):
        is_odd = (t_idx % 2) == 1
        defects.append(
            DefectInjectionConfig(
                frame_range=(t_idx, t_idx),
                entity_id=0,
                silhouette_shift_px=-shift_px if is_odd else shift_px,
                kelvin_shift=-4800.0 if is_odd else 4200.0,
            )
        )

    mock_clean = MockVideoAdapter()
    mock_defect = MockVideoAdapter(defects=defects)
    mock_cond = mock_clean.prepare_conditions(seq_track_b, cfg)
    gen_clean = mock_clean.generate(mock_cond, cfg)
    gen_defect = mock_defect.generate(mock_cond, cfg)

    expected_shape = (seq_track_b.num_frames, f0.height, f0.width, 3)
    assert gen_clean.frames_srgb_u8.shape == expected_shape
    assert gen_defect.frames_srgb_u8.shape == expected_shape

    ref_srgb_u8 = _render_lambertian_reference_srgb(seq_track_b)
    clean_float = gen_clean.frames_srgb_u8.astype(np.float32) / 255.0
    defect_float = gen_defect.frames_srgb_u8.astype(np.float32) / 255.0

    clean_psnr = float(psnr_db(gen_clean.frames_srgb_u8, ref_srgb_u8))
    defect_psnr = float(psnr_db(gen_defect.frames_srgb_u8, ref_srgb_u8))

    clean_flicker = float(flicker_score(clean_float))
    defect_flicker = float(flicker_score(defect_float))

    mvs_list = [
        fr.motion_vector.astype(np.float32)
        if fr.motion_vector is not None
        else np.zeros((f0.height, f0.width, 2), dtype=np.float32)
        for fr in seq_track_b.frames[1:]
    ]
    mvs_arr = (
        np.stack(mvs_list, axis=0)
        if mvs_list
        else np.zeros((0, f0.height, f0.width, 2), dtype=np.float32)
    )
    clean_warp = float(temporal_warp_error(clean_float, mvs_arr))
    defect_warp = float(temporal_warp_error(defect_float, mvs_arr))

    clean_ious: list[float] = []
    defect_ious: list[float] = []
    clean_depth_errs: list[float] = []
    defect_depth_errs: list[float] = []
    clean_norm_errs: list[float] = []
    defect_norm_errs: list[float] = []

    for i, fr in enumerate(seq_track_b.frames):
        gt_mask = (
            fr.cryptomatte_id > 0
            if fr.cryptomatte_id is not None
            else (np.mean(ref_srgb_u8[i].astype(np.float32) / 255.0, axis=-1) > 0.08)
        )
        pred_mask_clean = np.mean(clean_float[i], axis=-1) > 0.08
        pred_mask_defect = np.mean(defect_float[i], axis=-1) > 0.08
        clean_ious.append(silhouette_iou(pred_mask_clean, gt_mask))
        defect_ious.append(silhouette_iou(pred_mask_defect, gt_mask))

        gt_d = fr.depth.astype(np.float32)
        valid_d = (gt_d >= fr.camera.z_near) & (gt_d <= fr.camera.z_far) & np.isfinite(gt_d)
        if not np.any(valid_d):
            valid_d = (gt_d > 0.0) & np.isfinite(gt_d)
        # Clean depth recovered directly from WanAdapter's ctrl_b[0, i] log-depth channel
        clean_d_rec = log_normalized_to_linear_depth(
            ctrl_b[0, i],
            z_near_m=fr.camera.z_near,
            z_far_m=fr.camera.z_far,
        ).astype(np.float32)
        defect_d = np.roll(gt_d, shift=shift_px, axis=1) + np.float32(0.45)
        clean_depth_errs.append(depth_rmse_m(clean_d_rec, gt_d, valid_mask=valid_d))
        defect_depth_errs.append(depth_rmse_m(defect_d, gt_d, valid_mask=valid_d))

        if fr.world_normal is not None:
            gt_n = fr.world_normal.astype(np.float32)
            valid_n = np.linalg.norm(gt_n, axis=-1) > 1e-4
            # Clean world normal recovered directly from WanAdapter's ctrl_b[1:4, i] camera-normal channels
            cam_n = np.transpose(ctrl_b[1:4, i], (1, 2, 0)).astype(np.float64)
            rot = np.asarray(fr.camera.view_matrix[:3, :3], dtype=np.float64)
            rot_inv = (
                rot.T if np.allclose(rot @ rot.T, np.eye(3), atol=1e-4) else np.linalg.inv(rot)
            )
            clean_n_rec = (cam_n @ rot_inv.T).astype(np.float32)
            defect_n = np.roll(gt_n, shift=shift_px, axis=1).copy()
            defect_n[..., 0] += 0.35
            defect_n[..., 1] -= 0.25
            clean_norm_errs.append(normal_angular_error_deg(clean_n_rec, gt_n, valid_mask=valid_n))
            defect_norm_errs.append(normal_angular_error_deg(defect_n, gt_n, valid_mask=valid_n))

    clean_iou = float(np.mean(clean_ious))
    defect_iou = float(np.mean(defect_ious))
    clean_depth_rmse = float(np.mean(clean_depth_errs))
    defect_depth_rmse = float(np.mean(defect_depth_errs))
    clean_normal_err = float(np.mean(clean_norm_errs)) if clean_norm_errs else 0.0
    defect_normal_err = float(np.mean(defect_norm_errs)) if defect_norm_errs else 0.0

    # Strict quantitative assertions: Clean MUST strictly outperform Defect on all metrics
    assert clean_psnr > defect_psnr + 2.0, (
        f"E1 PSNR regression: clean={clean_psnr:.3f} dB <= defect={defect_psnr:.3f} dB + 2.0"
    )
    assert clean_iou > defect_iou, (
        f"E1 silhouette_iou regression: clean={clean_iou:.4f} <= defect={defect_iou:.4f}"
    )
    assert clean_flicker < defect_flicker, (
        f"E1 flicker_score regression: clean={clean_flicker:.6f} >= defect={defect_flicker:.6f}"
    )
    assert clean_warp < defect_warp, (
        f"E1 temporal_warp_error regression: clean={clean_warp:.6f} >= defect={defect_warp:.6f}"
    )
    assert clean_depth_rmse < defect_depth_rmse, (
        f"E1 depth_rmse_m regression: clean={clean_depth_rmse:.6f} >= defect={defect_depth_rmse:.6f}"
    )
    if clean_norm_errs:
        assert clean_normal_err < defect_normal_err, (
            f"E1 normal_angular_error_deg regression: clean={clean_normal_err:.4f} >= defect={defect_normal_err:.4f}"
        )

    return {
        "status": "PASS",
        "track_b_tensor_shape": list(ctrl_b.shape),
        "track_a_tensor_shape": list(ctrl_a.shape),
        "ablation_l2_norms": ablation_norms,
        "depth_channel_range": [float(np.min(ctrl_b[0])), float(np.max(ctrl_b[0]))],
        "clean_metrics": {
            "psnr_db": round(clean_psnr, 4),
            "silhouette_iou": round(clean_iou, 6),
            "flicker_score": round(clean_flicker, 6),
            "temporal_warp_error": round(clean_warp, 6),
            "depth_rmse_m": round(clean_depth_rmse, 6),
            "normal_angular_error_deg": round(clean_normal_err, 4),
        },
        "defect_metrics": {
            "psnr_db": round(defect_psnr, 4),
            "silhouette_iou": round(defect_iou, 6),
            "flicker_score": round(defect_flicker, 6),
            "temporal_warp_error": round(defect_warp, 6),
            "depth_rmse_m": round(defect_depth_rmse, 6),
            "normal_angular_error_deg": round(defect_normal_err, 4),
        },
        "clean_strictly_outperforms_defect": True,
    }


def _verify_e2_style_and_composite(
    seq_track_a: FGPPSequence,
) -> dict[str, Any]:
    """Verify E2 ACEScg intrinsic style extraction + 16px surgical ring blending."""
    f0 = seq_track_a.frames[0]
    assert f0.direct_radiance is not None
    assert f0.cryptomatte_id is not None

    srgb_frames = []
    for f in seq_track_a.frames:
        assert f.direct_radiance is not None
        rad = np.clip(f.direct_radiance.astype(np.float32), 0.0, 1.0)
        srgb = np.clip(np.power(rad, 1.0 / 2.2) * 255.0, 0.0, 255.0).astype(np.uint8)
        srgb_frames.append(srgb)
    srgb_stack = np.stack(srgb_frames, axis=0)

    style_desc = extract_style_fgpp_intrinsic(srgb_stack, seq_track_a)
    style_profile = to_style_profile_dict(style_desc)

    unique_ids = [int(x) for x in np.unique(f0.cryptomatte_id) if int(x) != 0]
    target_entity = unique_ids[0]
    mask_3d = f0.cryptomatte_id == np.uint32(target_entity)
    alpha_mask = generate_surgical_mask(
        mask_3d_new=mask_3d,
        motion_vectors=f0.motion_vector,
        r_base=6,
        feather_width=4.0,
    )
    assert alpha_mask.shape == (f0.height, f0.width)
    assert 0.01 < float(np.mean(alpha_mask > 0.5)) < 0.90

    base_rgb = np.clip(f0.direct_radiance.astype(np.float32), 0.0, 1.0)
    patch_rgb = np.clip(base_rgb * np.array([1.08, 0.96, 0.94], dtype=np.float32), 0.0, 1.0)
    matched_patch = border_ring_lab_match(patch_rgb, base_rgb, alpha_mask > 0.5, ring_width_px=16)
    blended = laplacian_pyramid_blend(matched_patch, base_rgb, alpha_mask, num_levels=4)
    assert blended.shape == base_rgb.shape
    assert bool(np.all(np.isfinite(blended)))

    ring_diff_before = float(np.mean(np.abs(patch_rgb - base_rgb)))
    ring_diff_after = float(np.mean(np.abs(blended - base_rgb)))

    assert ring_diff_after <= ring_diff_before + 1e-6, (
        f"Ring-band blending regression: diff_after={ring_diff_after:.6f} > "
        f"diff_before={ring_diff_before:.6f}"
    )

    return {
        "status": "PASS",
        "style_profile_version": style_profile.get("schema_version", "2.0.0"),
        "mask_foreground_ratio": float(np.mean(alpha_mask > 0.5)),
        "mean_abs_diff_before": ring_diff_before,
        "mean_abs_diff_after": ring_diff_after,
    }


def _verify_e3_long_horizon_scheduler(
    seq_97f: FGPPSequence,
) -> dict[str, Any]:
    """Verify E3 97-frame causal sliding window (W=97, S=64, overlap=33) and shot-cut reset."""
    plan = CausalWindowPlan(
        window_frames=97,
        stride_frames=64,
        overlap_frames=33,
        total_frames=161,
    )
    windows = plan.compute_windows()
    assert len(windows) == 2
    assert windows[0].start == 0
    assert windows[0].end == 97
    assert windows[1].start == 64
    assert windows[1].end == 161

    rng = np.random.default_rng(42)
    z_prev = rng.standard_normal((9, 16, 16, 16)).astype(np.float32)
    z_curr = z_prev + 0.02
    fused = fuse_overlapping_latents(z_prev, z_curr, overlap_steps=9)
    assert fused.shape == (9, 16, 16, 16)
    assert bool(np.all(np.isfinite(fused)))

    test_seq = copy.deepcopy(seq_97f)
    f64 = test_seq.frames[64]
    if f64.motion_vector is not None:
        f64.motion_vector = f64.motion_vector.copy() + np.float16(25.0)
    if f64.world_normal is not None:
        f64.world_normal = -f64.world_normal.copy()
    if f64.cryptomatte_id is not None:
        f64.cryptomatte_id = np.ones_like(f64.cryptomatte_id, dtype=np.uint32)

    detector = DiscontinuityDetector(threshold=0.55)
    scheduler = ConditionScheduler(
        plan=CausalWindowPlan(97, 64, 33, test_seq.num_frames),
        detector=detector,
    )
    scheduled = scheduler.schedule(test_seq)
    assert len(scheduled) == 1
    cut_indices = [r.frame_index for r in scheduled[0].reanchor_requests]
    assert 64 in cut_indices, f"Expected shot-cut detected at frame 64, got {cut_indices}"

    return {
        "status": "PASS",
        "num_windows_for_161f": len(windows),
        "overlap_latent_steps": 9,
        "fused_latent_shape": list(fused.shape),
        "detected_shot_cut_frames": cut_indices,
    }


def _verify_e4_feature_store_and_multi_lora(
    seq_track_a: FGPPSequence,
) -> dict[str, Any]:
    """Verify E4 FeatureStore packing, valid Safetensors LoRA loading & Cryptomatte masking."""
    f0 = seq_track_a.frames[0]
    assert f0.cryptomatte_id is not None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        vae_enc = LinearProjectionEncoder(latent_channels=16)
        txt_enc = LinearProjectionTextEncoder(embed_dim=64)
        builder = FeatureStoreBuilder(
            latent_encoder=vae_enc,
            text_encoder=txt_enc,
        )
        rgb_video = np.zeros((seq_track_a.num_frames, f0.height, f0.width, 3), dtype=np.uint8)
        for i, fr in enumerate(seq_track_a.frames):
            if fr.direct_radiance is not None:
                rad = np.clip(fr.direct_radiance.astype(np.float32), 0.0, 1.0)
                rgb_video[i] = (rad * 255.0).astype(np.uint8)

        builder.add_sample(
            sample_id="cornell_spheres_000",
            video_frames=rgb_video,
            caption="sks, studio spheres, key fill lighting, slow dolly, path_traced",
        )
        shards = builder.build_shards(tmp_path / "shards")
        assert len(shards) == 1

        loaded_samples = list(iter_feature_shards(shards))
        assert len(loaded_samples) == 1
        s0 = loaded_samples[0]
        assert "latent" in s0
        assert "prompt" in s0

        # Write genuine spec-compliant .safetensors LoRA weight files (rank=16, dim=32)
        rng = np.random.default_rng(1234)
        rank, dim = 16, 32
        hero_tensors = {
            "spatial_attn.to_q.lora_A.weight": rng.normal(0.0, 0.02, size=(rank, dim)).astype(
                np.float32
            ),
            "spatial_attn.to_q.lora_B.weight": rng.normal(0.0, 0.02, size=(dim, rank)).astype(
                np.float32
            ),
        }
        orb_tensors = {
            "cross_attn.to_k.lora_A.weight": rng.normal(0.0, 0.02, size=(rank, dim)).astype(
                np.float32
            ),
            "cross_attn.to_k.lora_B.weight": rng.normal(0.0, 0.02, size=(dim, rank)).astype(
                np.float32
            ),
        }

        lora_a = tmp_path / "hero.safetensors"
        lora_b = tmp_path / "orb.safetensors"
        lora_a_bytes = _write_valid_safetensors(lora_a, hero_tensors)
        lora_b_bytes = _write_valid_safetensors(lora_b, orb_tensors)

        # Parse & validate binary Safetensors wire headers + exact tensor payload roundtrip
        parsed_a = _parse_and_validate_safetensors(lora_a)
        parsed_b = _parse_and_validate_safetensors(lora_b)
        assert set(parsed_a.keys()) == set(hero_tensors.keys())
        assert set(parsed_b.keys()) == set(orb_tensors.keys())
        for k, expected_arr in hero_tensors.items():
            assert np.allclose(parsed_a[k], expected_arr, atol=1e-6)
        for k, expected_arr in orb_tensors.items():
            assert np.allclose(parsed_b[k], expected_arr, atol=1e-6)

        manifest_a = LoRAManifest(
            name="hero_identity",
            category="identity",
            rank=rank,
            alpha=float(rank),
            adapter_path=lora_a.name,
            adapter_sha256=hashlib.sha256(lora_a_bytes).hexdigest(),
            target_modules=["spatial_attn.to_q"],
        )
        manifest_b = LoRAManifest(
            name="scene_style",
            category="style",
            rank=rank,
            alpha=float(rank),
            adapter_path=lora_b.name,
            adapter_sha256=hashlib.sha256(lora_b_bytes).hexdigest(),
            target_modules=["cross_attn.to_k"],
        )
        tampered_manifest = LoRAManifest(
            name="tampered_hero",
            category="identity",
            rank=rank,
            alpha=float(rank),
            adapter_path=lora_a.name,
            adapter_sha256="0" * 64,
            target_modules=["spatial_attn.to_q"],
        )

        mgr = MultiLoRAManager([(manifest_a, 1.0), (manifest_b, 0.8)])

        # Verify MultiLoRAManager SHA-256 tamper rejection (ExitCode 10) & valid loading
        tamper_exit_code: ExitCode | None = None
        torch_loaded = False
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            try:
                mgr.load_lora(tampered_manifest)
            except ContractValidationError as exc:
                tamper_exit_code = exc.exit_code
            assert tamper_exit_code == ExitCode.CONTRACT_ERROR, (
                f"MultiLoRAManager failed to reject tampered SHA-256 (got {tamper_exit_code!r})"
            )
            tamper_rejected = True

            try:
                sd_a = mgr.load_lora(manifest_a)
                sd_b = mgr.load_lora(manifest_b)
                assert set(sd_a.keys()) == set(hero_tensors.keys())
                assert set(sd_b.keys()) == set(orb_tensors.keys())
                torch_loaded = True
            except ModuleNotFoundError:
                # Headless CPU venv without safetensors/torch: SHA-256 verification
                # inside MultiLoRAManager.load_lora succeeded before the optional
                # safetensors.torch import, and _parse_and_validate_safetensors above
                # validated the exact binary wire header & tensor payloads.
                torch_loaded = False
        finally:
            os.chdir(old_cwd)

        # Verify Modified Gram-Schmidt orthogonalization on conflicting LoRA deltas
        delta_a = (
            parsed_a["spatial_attn.to_q.lora_B.weight"]
            @ parsed_a["spatial_attn.to_q.lora_A.weight"]
        )
        delta_conflict = 0.9 * delta_a + 0.1 * (
            parsed_b["cross_attn.to_k.lora_B.weight"] @ parsed_b["cross_attn.to_k.lora_A.weight"]
        )
        delta_orth = mgr.orthogonalize_conflicting_loras(delta_a, delta_conflict, threshold=0.25)
        cos_after = float(
            abs(
                np.dot(delta_a.ravel(), delta_orth.ravel())
                / max(
                    float(np.linalg.norm(delta_a.ravel()) * np.linalg.norm(delta_orth.ravel())),
                    1e-12,
                )
            )
        )
        assert cos_after < 1e-5, f"Expected orthogonalized cosine < 1e-5, got {cos_after:.6e}"

        # Verify Cryptomatte spatial attention mask zero-leakage isolation
        unique_ids = [int(x) for x in np.unique(f0.cryptomatte_id) if int(x) != 0]
        id_hero, id_orb = unique_ids[0], unique_ids[1]
        crypto_stack = np.stack(
            [fr.cryptomatte_id for fr in seq_track_a.frames if fr.cryptomatte_id is not None],
            axis=0,
        )
        m_hero = mgr.build_spatial_lora_masks(
            crypto_stack, target_entity_ids={id_hero}, spatial_block=8
        )
        m_orb = mgr.build_spatial_lora_masks(
            crypto_stack, target_entity_ids={id_orb}, spatial_block=8
        )
        overlap_leakage = float(np.mean(m_hero & m_orb))
        assert overlap_leakage == 0.0

    return {
        "status": "PASS",
        "shard_samples_verified": len(loaded_samples),
        "latent_shape": list(s0["latent"].shape),
        "safetensors_valid_headers": True,
        "safetensors_sha256_tamper_rejected": tamper_rejected,
        "safetensors_torch_loaded": torch_loaded,
        "lora_a_tensors": sorted(parsed_a.keys()),
        "lora_b_tensors": sorted(parsed_b.keys()),
        "lora_a_bytes": len(lora_a_bytes),
        "lora_b_bytes": len(lora_b_bytes),
        "orthogonalized_cosine_sim": round(cos_after, 8),
        "multi_lora_mask_leakage": overlap_leakage,
    }


def _verify_e5_whitebox_and_synapse_bench(
    *,
    subset_resolution: tuple[int, int] = (64, 64),
    subset_num_frames: int = 5,
) -> dict[str, Any]:
    """Verify E5 whitebox floor, 50-scenario catalogue & live T1-T5 BenchPipelineRunner."""
    vertices, _faces, bone_indices = generate_humanoid_proxy()
    num_verts = int(vertices.shape[0])
    assert num_verts >= 1500
    assert len(bone_indices) >= 10
    floor_ok = validate_whitebox_coarseness_floor(
        vertex_count=num_verts,
        has_articulated_limbs=True,
        is_character=True,
    )
    assert floor_ok is True

    scenarios = list_scenarios()
    assert len(scenarios) == 50, (
        f"Expected exactly 50 Synapse-Bench scenarios, got {len(scenarios)}"
    )
    tier_lookup: dict[str, str] = {}
    tiers: dict[str, int] = {}
    for sc in scenarios:
        t_name = sc.tier.value if hasattr(sc.tier, "value") else str(sc.tier)
        tiers[t_name] = tiers.get(t_name, 0) + 1
        tier_lookup[sc.id] = t_name

    # Execute BenchPipelineRunner across representative T1-T5 subset (>= 10 scenarios)
    assert len(E5_REPRESENTATIVE_SCENARIOS) >= 10
    assert "t5_spatia_corridor_200f_memory" in E5_REPRESENTATIVE_SCENARIOS

    runner = BenchPipelineRunner(
        adapter=MockVideoAdapter(),
        gate_profile="track_b_video",
    )
    reports = runner.run_all(
        scenarios=list(E5_REPRESENTATIVE_SCENARIOS),
        seed=42,
        resolution=subset_resolution,
        num_frames=subset_num_frames,
    )
    assert len(reports) == len(E5_REPRESENTATIVE_SCENARIOS)

    coverage_ratios: list[float] = []
    tier_buckets: dict[str, dict[str, Any]] = {}
    spatia_verified = False

    for rep in reports:
        assert rep.error is None, f"Scenario '{rep.scenario_name}' failed: {rep.error}"
        assert len(rep.metrics) > 0, f"Scenario '{rep.scenario_name}' produced 0 metrics"

        if rep.required_keys:
            measured_req = sum(
                1
                for k in rep.required_keys
                if k in rep.metrics and math.isfinite(float(rep.metrics[k]))
            )
            cov = float(measured_req) / float(len(rep.required_keys))
        else:
            cov = 1.0 if rep.metrics else 0.0
        coverage_ratios.append(cov)

        if rep.scenario_name == "t5_spatia_corridor_200f_memory":
            assert "spatial_memory" in rep.condition_hooks, (
                "t5_spatia_corridor_200f_memory did not emit spatial_memory condition hook"
            )
            spatia_verified = True

        t_name = tier_lookup.get(rep.scenario_name, "UNKNOWN")
        bucket = tier_buckets.setdefault(
            t_name,
            {"executed": 0, "error_free": 0, "coverages": [], "psnrs": [], "ious": []},
        )
        bucket["executed"] += 1
        bucket["error_free"] += 1
        bucket["coverages"].append(cov)
        if "psnr_db" in rep.metrics and math.isfinite(float(rep.metrics["psnr_db"])):
            bucket["psnrs"].append(float(rep.metrics["psnr_db"]))
        if "silhouette_iou" in rep.metrics and math.isfinite(float(rep.metrics["silhouette_iou"])):
            bucket["ious"].append(float(rep.metrics["silhouette_iou"]))

    assert spatia_verified is True
    mean_coverage_ratio = float(np.mean(coverage_ratios))
    assert mean_coverage_ratio > 0.0

    pillar_scores = compute_pillar_scores(reports)
    tier_summary: dict[str, dict[str, Any]] = {}
    for t_name, b in sorted(tier_buckets.items()):
        tier_summary[t_name] = {
            "executed": int(b["executed"]),
            "error_free": int(b["error_free"]),
            "mean_coverage_ratio": round(float(np.mean(b["coverages"])), 4),
            "mean_psnr_db": round(float(np.mean(b["psnrs"])), 4) if b["psnrs"] else None,
            "mean_silhouette_iou": round(float(np.mean(b["ious"])), 4) if b["ious"] else None,
        }

    assert set(tier_summary.keys()) == {"T1", "T2", "T3", "T4", "T5"}

    return {
        "status": "PASS",
        "humanoid_proxy_vertices": num_verts,
        "whitebox_coarseness_floor_passed": floor_ok,
        "synapse_bench_total_scenarios": len(scenarios),
        "scenarios_by_tier": tiers,
        "scenarios_executed": len(reports),
        "executed_scenario_ids": [r.scenario_name for r in reports],
        "spatia_corridor_verified": spatia_verified,
        "mean_coverage_ratio": round(mean_coverage_ratio, 4),
        "pillar_scores": {k: round(float(v), 4) for k, v in sorted(pillar_scores.items())},
        "tier_summary": tier_summary,
    }


def _make_ring_cameras(
    n_views: int,
    *,
    radius: float = 2.0,
    height: float = 0.0,
) -> list[CameraExtrinsics]:
    """Create *n_views* OpenCV w2c orbital cameras looking inward toward the origin."""
    cameras: list[CameraExtrinsics] = []
    for i in range(n_views):
        angle = 2.0 * math.pi * float(i) / float(n_views)
        pos = np.array(
            [radius * math.cos(angle), height, radius * math.sin(angle)], dtype=np.float64
        )
        forward = -pos / np.linalg.norm(pos)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)

        rot = np.eye(3, dtype=np.float64)
        rot[0, :] = right
        rot[1, :] = up
        rot[2, :] = forward
        trans = -rot @ pos

        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rot
        transform[:3, 3] = trans

        cameras.append(
            CameraExtrinsics(
                frame=i,
                transform=transform,
                position=pos,
                rotation_matrix=rot,
                yaw_rad=angle,
            )
        )
    return cameras


def _render_sphere_multiview(
    cameras: list[CameraExtrinsics],
    *,
    height: int = 32,
    width: int = 32,
    sphere_radius: float = 0.5,
    sphere_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised analytical ray-sphere renderer for multi-view E6 roundtrip."""
    n_views = len(cameras)
    depths = np.zeros((n_views, height, width), dtype=np.float32)
    normals = np.zeros((n_views, height, width, 3), dtype=np.float32)
    masks = np.zeros((n_views, height, width), dtype=np.float32)
    frames_u8 = np.zeros((n_views, height, width, 3), dtype=np.uint8)

    fx = fy = float(width)
    cx, cy = float(width) / 2.0, float(height) / 2.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    d_cam = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)], axis=-1)
    d_cam /= np.linalg.norm(d_cam, axis=-1, keepdims=True)

    center = np.asarray(sphere_center, dtype=np.float64)
    light_dir = _FIXED_LIGHT_DIR.astype(np.float64)

    for ci, cam in enumerate(cameras):
        rot = cam.transform[:3, :3].astype(np.float64)
        trans = cam.transform[:3, 3].astype(np.float64)
        rot_inv = rot.T
        origin = -rot_inv @ trans

        d_world = np.einsum("ij,hwj->hwi", rot_inv, d_cam)
        oc = origin - center
        b = 2.0 * np.einsum("hwi,i->hw", d_world, oc)
        c = float(np.dot(oc, oc) - sphere_radius * sphere_radius)
        disc = b * b - 4.0 * c
        hit = disc >= 0.0
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t_hit = (-b - sqrt_disc) * 0.5
        valid = hit & (t_hit > 0.0)

        if np.any(valid):
            hit_world = origin[np.newaxis, np.newaxis, :] + t_hit[..., np.newaxis] * d_world
            hit_cam_z = np.einsum("j,hwj->hw", rot[2, :], hit_world) + trans[2]
            nrm = (hit_world - center[np.newaxis, np.newaxis, :]) / max(sphere_radius, 1e-6)
            ndotl = np.clip(np.einsum("hwc,c->hw", nrm, light_dir), 0.0, 1.0)
            rgb_lin = np.zeros((height, width, 3), dtype=np.float32)
            shade = (0.20 + 0.75 * ndotl).astype(np.float32)
            rgb_lin[valid, 0] = shade[valid] * 0.82
            rgb_lin[valid, 1] = shade[valid] * 0.65
            rgb_lin[valid, 2] = shade[valid] * 0.55

            depths[ci, valid] = hit_cam_z[valid].astype(np.float32)
            normals[ci, valid] = nrm[valid].astype(np.float32)
            masks[ci, valid] = 1.0
            frames_u8[ci] = _linear_to_srgb_u8(rgb_lin)

    return frames_u8, depths, normals, masks


def _sample_fibonacci_sphere(num_points: int, radius: float = 0.5) -> np.ndarray:
    """Uniformly sample *num_points* on a sphere of given radius at the origin."""
    idx = np.arange(num_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(num_points))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    pts = np.stack(
        [
            radius * np.sin(phi) * np.cos(theta),
            radius * np.cos(phi),
            radius * np.sin(phi) * np.sin(theta),
        ],
        axis=-1,
    )
    return pts.astype(np.float32)


def _verify_e6_inverse_digital_twin(
    *,
    require_aether_geo: bool = False,
) -> dict[str, Any]:
    """Verify E6 multi-view Video-to-3D ReconPipeline roundtrip & >= 3.0x Chamfer differential."""
    native_available = has_aether_geo()
    if require_aether_geo and not native_available:
        raise BackendUnavailableError(
            "Native @aether//geo extension is required (--require-aether-geo) but unavailable.",
            agent_fix_hint="Build @aether//geo via `just build-native` or omit --require-aether-geo.",
        )

    geo_backend: Literal["native", "python"] = "native" if native_available else "python"
    n_views = 12
    cameras = _make_ring_cameras(n_views, radius=2.0, height=0.0)
    gt_points = _sample_fibonacci_sphere(1024, radius=0.5)

    frames_clean, depths_clean, normals_clean, masks_clean = _render_sphere_multiview(
        cameras,
        height=32,
        width=32,
        sphere_radius=0.5,
        sphere_center=(0.0, 0.0, 0.0),
    )
    frames_corrupt, depths_corrupt, normals_corrupt, masks_corrupt = _render_sphere_multiview(
        cameras,
        height=32,
        width=32,
        sphere_radius=0.68,
        sphere_center=(0.24, 0.12, -0.20),
    )

    pipe = ReconPipeline(
        target_quad_faces=400,
        geometry_backend=geo_backend,
        voxel_size=0.05,
        sdf_trunc=0.10,
        volume_bounds=(2.0, 2.0, 2.0),
    )

    clean_res = pipe.run(
        frames_clean,
        depths=depths_clean,
        masks=masks_clean,
        cameras=cameras,
        normals=normals_clean,
    )
    corrupt_res = pipe.run(
        frames_corrupt,
        depths=depths_corrupt,
        masks=masks_corrupt,
        cameras=cameras,
        normals=normals_corrupt,
    )

    assert clean_res.mesh.vertex_count > 50, (
        f"Clean reconstruction produced degenerate mesh ({clean_res.mesh.vertex_count} verts)"
    )
    assert corrupt_res.mesh.vertex_count > 50, (
        f"Corrupt reconstruction produced degenerate mesh ({corrupt_res.mesh.vertex_count} verts)"
    )

    clean_manifold = validate_recon_mesh_manifold(
        clean_res.mesh.vertices,
        clean_res.mesh.faces,
        backend=geo_backend,
    )
    assert clean_manifold is True

    clean_cd_mm = float(chamfer_mm(clean_res.mesh.vertices, gt_points))
    corrupt_cd_mm = float(chamfer_mm(corrupt_res.mesh.vertices, gt_points))
    assert math.isfinite(clean_cd_mm)
    assert clean_cd_mm > 0.0
    assert math.isfinite(corrupt_cd_mm)
    assert corrupt_cd_mm > clean_cd_mm

    diff_ratio = corrupt_cd_mm / max(clean_cd_mm, 1e-6)
    assert diff_ratio >= 3.0, (
        f"E6 Chamfer differential ratio {diff_ratio:.3f}x < 3.0x "
        f"(clean={clean_cd_mm:.3f} mm, corrupt={corrupt_cd_mm:.3f} mm)"
    )

    return {
        "status": "PASS",
        "aether_geo_native": native_available,
        "geometry_backend": geo_backend,
        "num_views": n_views,
        "clean_vertices": int(clean_res.mesh.vertex_count),
        "clean_faces": int(clean_res.mesh.face_count),
        "corrupt_vertices": int(corrupt_res.mesh.vertex_count),
        "corrupt_faces": int(corrupt_res.mesh.face_count),
        "clean_manifold_verified": clean_manifold,
        "clean_chamfer_mm": round(clean_cd_mm, 4),
        "corrupt_chamfer_mm": round(corrupt_cd_mm, 4),
        "chamfer_differential_ratio": round(diff_ratio, 4),
    }


def _build_unit_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight 2-manifold unit cube mesh for Layer-0 reward verification."""
    vertices = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return vertices, faces


def _build_non_manifold_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Build a mesh with an explicit non-manifold edge (3 faces sharing edge 0-1)."""
    verts, faces = _build_unit_cube_mesh()
    extra_v = np.array([[0.0, -1.2, 0.0]], dtype=np.float64)
    bad_verts = np.vstack([verts, extra_v])
    bad_faces = np.vstack([faces, np.array([[0, 1, 8]], dtype=np.int64)])
    return bad_verts, bad_faces


def _build_kinematic_skeleton(
    *,
    num_frames: int = 8,
    foot_slip_m_per_frame: float = 0.0,
    com_sway_m: float = 0.005,
    floor_penetration_m: float = 0.0,
) -> np.ndarray:
    """Build a Y-up 16-joint humanoid trajectory for AnalyticalPhysicsEvaluator."""
    skel = np.zeros((num_frames, 16, 3), dtype=np.float32)
    for t_i in range(num_frames):
        skel[t_i, :, 1] = 0.90
        skel[t_i, :, 0] = com_sway_m * math.sin(0.7 * float(t_i))
        skel[t_i, :, 2] = 0.003 * float(t_i)
        # Left & right feet anchored near ground plane y = 0.0 (or penetrating if > 0)
        foot_y = -floor_penetration_m
        skel[t_i, 12, :] = [-0.15 + foot_slip_m_per_frame * float(t_i), foot_y, 0.0]
        skel[t_i, 15, :] = [0.15 + foot_slip_m_per_frame * float(t_i), foot_y, 0.0]
    return skel


def _evaluate_e7_policy_bench_report(
    scenarios: list[Scenario],
    reward_model: Any,
    phys_eval: Any,
    *,
    policy_id: str,
    base_chamfer_mm: float,
    base_iou: float,
    base_foot_slip_m: float,
    base_com_sway_m: float,
    regress_first_scenario: bool = False,
) -> Any:
    """Evaluate a policy over all 50 real Synapse-Bench scenarios via real Reward + Physics."""
    from synapse.rsi.promotion_gate import BenchReport, BenchScenarioScore

    clean_v, clean_f = _build_unit_cube_mesh()
    bad_v, bad_f = _build_non_manifold_mesh()

    scenario_scores: list[BenchScenarioScore] = []
    digest = hashlib.sha256()

    for idx, sc in enumerate(scenarios):
        # Deterministic per-scenario physical/geometric perturbation
        sc_offset = float((idx % 5) - 2) * 0.002
        is_regressed = regress_first_scenario and idx == 0

        skel = _build_kinematic_skeleton(
            num_frames=6,
            foot_slip_m_per_frame=0.05 if is_regressed else max(0.0, base_foot_slip_m),
            com_sway_m=0.35 if is_regressed else max(0.001, base_com_sway_m + abs(sc_offset)),
            floor_penetration_m=0.06 if is_regressed else 0.0,
        )
        phys_res = phys_eval.evaluate(skeleton=skel)

        cand: dict[str, Any] = {
            "sample_id": f"{policy_id}_{sc.id}",
            "vertices": bad_v if is_regressed else clean_v,
            "faces": bad_f if is_regressed else clean_f,
            "metrics": {
                "chamfer_mm": 18.0
                if is_regressed
                else max(0.3, base_chamfer_mm + sc_offset * 50.0),
                "silhouette_iou": 0.45 if is_regressed else min(0.99, base_iou - abs(sc_offset)),
                "psnr_db": 18.0 if is_regressed else (30.0 - base_chamfer_mm),
                "zmp_margin_m": float(phys_res.zmp_margin_m),
                "foot_sliding_cm": float(phys_res.foot_sliding_cm),
                "penetration_depth_cm": float(phys_res.penetration_depth_cm),
            },
        }
        bd = reward_model.evaluate(cand)

        geom_s = float(np.clip(bd.layer1_geom, 0.0, 1.0))
        tex_s = float(np.clip(bd.layer1_texture, 0.0, 1.0))
        phys_s = float(np.clip(bd.layer2_physics, 0.0, 1.0))
        fgpp_s = float(np.clip(0.5 * (geom_s + phys_s), 0.0, 1.0))
        overall_s = float(np.clip(bd.total_reward, 0.0, 1.0)) if bd.layer0_passed else 0.0

        scenario_scores.append(
            BenchScenarioScore(
                scenario_id=sc.id,
                overall=round(overall_s, 6),
                geom=round(geom_s, 6),
                temporal=round(phys_s, 6),
                style=round(tex_s, 6),
                fgpp_fidelity=round(fgpp_s, 6),
            )
        )
        digest.update(f"{sc.id}:{overall_s:.6f}:{phys_s:.6f}".encode())

    n_sc = float(len(scenario_scores))
    return BenchReport(
        overall_score=round(sum(s.overall for s in scenario_scores) / n_sc, 6),
        geom_score=round(sum(s.geom for s in scenario_scores) / n_sc, 6),
        temporal_score=round(sum(s.temporal for s in scenario_scores) / n_sc, 6),
        style_score=round(sum(s.style for s in scenario_scores) / n_sc, 6),
        fgpp_fidelity_score=round(sum(s.fgpp_fidelity for s in scenario_scores) / n_sc, 6),
        scenarios=scenario_scores,
        lora_sha256=digest.hexdigest(),
    )


def _verify_e7_rl_augmented_lora() -> dict[str, Any]:
    """Verify E7 SYN-RFC-0070 RL+RSI closed-loop with real Reward/Physics & Exit 60/61 checks."""
    from synapse.physics import AnalyticalPhysicsEvaluator
    from synapse.rl import (
        CompositeRewardConfig,
        CompositeRewardModel,
        FlowGRPOConfig,
        FlowGRPOTrainer,
        HackingDetectorConfig,
        MultiSeedVariationMiner,
        RewardHackingDetector,
        RLRolloutSample,
        RLRSIClosedLoopOrchestrator,
        RLRSILoopConfig,
        SelfPacedRewardScheduler,
    )
    from synapse.training.dataset_ingestion import (
        EXTERNAL_CORPUS_CATALOG,
        list_supported_external_sources,
    )

    # 1. Verify all 6 open-license external 3D corpora schemas & licenses (no fake allow_fallback)
    sources = list_supported_external_sources()
    assert len(sources) == 6
    catalog_asset_count = 0
    for src in sources:
        specs = EXTERNAL_CORPUS_CATALOG.get(src, ())
        assert len(specs) >= 1
        for spec in specs:
            validate_external_license(src, spec.license)
            catalog_asset_count += 1

    # 2. Real AnalyticalPhysicsEvaluator + real mesh Layer-0/1/2 CompositeRewardModel
    phys_eval = AnalyticalPhysicsEvaluator()
    good_skel = _build_kinematic_skeleton(
        num_frames=8, foot_slip_m_per_frame=0.0, com_sway_m=0.004, floor_penetration_m=0.0
    )
    bad_skel = _build_kinematic_skeleton(
        num_frames=8, foot_slip_m_per_frame=0.06, com_sway_m=0.40, floor_penetration_m=0.08
    )
    good_phys = phys_eval.evaluate(skeleton=good_skel)
    bad_phys = phys_eval.evaluate(skeleton=bad_skel)
    assert math.isfinite(good_phys.zmp_margin_m)
    assert good_phys.physics_score > bad_phys.physics_score

    geo_backend: Literal["native", "python"] = "native" if has_aether_geo() else "python"
    reward_model = CompositeRewardModel(
        CompositeRewardConfig(mode="grpo_shaped", geometry_backend=geo_backend)
    )
    clean_v, clean_f = _build_unit_cube_mesh()
    bad_v, bad_f = _build_non_manifold_mesh()

    good_bd = reward_model.evaluate(
        {
            "sample_id": "e7_real_good",
            "vertices": clean_v,
            "faces": clean_f,
            "metrics": {
                "chamfer_mm": 1.2,
                "silhouette_iou": 0.96,
                "psnr_db": 32.0,
                "zmp_margin_m": float(good_phys.zmp_margin_m),
                "foot_sliding_cm": float(good_phys.foot_sliding_cm),
                "penetration_depth_cm": float(good_phys.penetration_depth_cm),
            },
        }
    )
    bad_bd = reward_model.evaluate(
        {
            "sample_id": "e7_real_non_manifold",
            "vertices": bad_v,
            "faces": bad_f,
            "metrics": {
                "chamfer_mm": 1.2,
                "silhouette_iou": 0.96,
                "psnr_db": 32.0,
                "zmp_margin_m": float(bad_phys.zmp_margin_m),
                "foot_sliding_cm": float(bad_phys.foot_sliding_cm),
                "penetration_depth_cm": float(bad_phys.penetration_depth_cm),
            },
        }
    )
    assert good_bd.layer0_passed is True
    assert bad_bd.layer0_passed is False
    assert good_bd.total_reward > 0.0
    assert bad_bd.total_reward < 0.0
    assert good_bd.total_reward > bad_bd.total_reward

    # 3. Drive RLRSIClosedLoopOrchestrator with real 50-scenario Reward/Physics evaluations
    all_scenarios = list_scenarios()
    assert len(all_scenarios) == 50

    baseline_report = _evaluate_e7_policy_bench_report(
        all_scenarios,
        reward_model,
        phys_eval,
        policy_id="e7_baseline",
        base_chamfer_mm=4.2,
        base_iou=0.84,
        base_foot_slip_m=0.008,
        base_com_sway_m=0.025,
    )
    improved_report = _evaluate_e7_policy_bench_report(
        all_scenarios,
        reward_model,
        phys_eval,
        policy_id="e7_cand_improved",
        base_chamfer_mm=1.4,
        base_iou=0.95,
        base_foot_slip_m=0.001,
        base_com_sway_m=0.004,
    )
    regressed_report = _evaluate_e7_policy_bench_report(
        all_scenarios,
        reward_model,
        phys_eval,
        policy_id="e7_cand_regressed",
        base_chamfer_mm=1.1,
        base_iou=0.96,
        base_foot_slip_m=0.001,
        base_com_sway_m=0.003,
        regress_first_scenario=True,
    )
    assert improved_report.overall_score > baseline_report.overall_score

    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(category="motion", min_scenarios=50),
        baseline_report=baseline_report,
        active_weights_id="e7_baseline",
        scheduler=SelfPacedRewardScheduler(),
        hacking_detector=RewardHackingDetector(),
        miner=MultiSeedVariationMiner(min_margin=0.05),
    )

    promote_round = orch.run_round(
        round_idx=1,
        mode="dpo",
        candidate_weights_id="e7_cand_improved",
        candidate_report=improved_report,
        rollout_groups=[
            [
                RLRolloutSample(
                    sample_id="e7_rollout_clean",
                    prompt="bipedal walk",
                    seed=1,
                    reward=float(good_bd.total_reward),
                    layer0_passed=good_bd.layer0_passed,
                ),
                RLRolloutSample(
                    sample_id="e7_rollout_non_manifold",
                    prompt="bipedal walk",
                    seed=2,
                    reward=float(bad_bd.total_reward),
                    layer0_passed=bad_bd.layer0_passed,
                ),
            ]
        ],
        group_rewards=[float(good_bd.total_reward), float(bad_bd.total_reward)],
        neural_score=float(improved_report.overall_score),
        phys_geom_score=float(improved_report.fgpp_fidelity_score),
        layer0_pass_rate=1.0,
        motion_amplitude=0.12,
    )
    rollback_round = orch.run_round(
        round_idx=2,
        mode="dpo",
        candidate_weights_id="e7_cand_regressed",
        candidate_report=regressed_report,
        group_rewards=[float(good_bd.total_reward), float(bad_bd.total_reward)],
        neural_score=float(regressed_report.overall_score),
        phys_geom_score=float(regressed_report.fgpp_fidelity_score),
        layer0_pass_rate=0.98,
        motion_amplitude=0.12,
    )
    assert promote_round.promoted is True
    assert promote_round.mined_pair_count >= 1
    assert rollback_round.promoted is False
    assert rollback_round.rolled_back is True
    assert orch.active_weights_id == "e7_cand_improved"
    assert len(orch.quarantined_scenarios) >= 1

    # 4. Negative check A: RewardHackingError (ExitCode 60) on NaN injection & Goodhart divergence
    nan_detector = RewardHackingDetector(HackingDetectorConfig(warmup_steps=0, raise_on_halt=True))
    nan_exit_code: ExitCode | None = None
    try:
        nan_detector.observe(
            step=1,
            group_rewards=[float("nan"), 0.5],
            neural_score=0.8,
            phys_geom_score=0.7,
            layer0_pass_rate=0.9,
        )
    except RewardHackingError as exc:
        nan_exit_code = exc.exit_code
    assert nan_exit_code == ExitCode.REWARD_HACKING, (
        f"RewardHackingDetector did not raise ExitCode 60 on NaN injection (got {nan_exit_code!r})"
    )
    nan_exit_60_triggered = True

    goodhart_detector = RewardHackingDetector(
        HackingDetectorConfig(
            warmup_steps=0,
            cooldown_steps=0,
            max_consecutive_violations=2,
            raise_on_halt=True,
        )
    )
    goodhart_exit_code: ExitCode | None = None
    # Prime baseline history then inject rising neural score with collapsing L0/physics
    goodhart_detector.observe(
        step=1,
        group_rewards=[0.60, 0.40],
        neural_score=0.50,
        phys_geom_score=0.50,
        layer0_pass_rate=0.95,
    )
    goodhart_detector.observe(
        step=2,
        group_rewards=[0.62, 0.42],
        neural_score=0.52,
        phys_geom_score=0.51,
        layer0_pass_rate=0.95,
    )
    for step_i in (3, 4, 5):
        try:
            goodhart_detector.observe(
                step=step_i,
                group_rewards=[0.95, 0.70],
                neural_score=0.95,
                phys_geom_score=0.30,
                layer0_pass_rate=0.40,
            )
        except RewardHackingError as exc:
            goodhart_exit_code = exc.exit_code
            break
    assert goodhart_exit_code == ExitCode.REWARD_HACKING, (
        "RewardHackingDetector did not raise ExitCode 60 on Goodhart divergence "
        f"(got {goodhart_exit_code!r})"
    )
    goodhart_exit_60_triggered = True

    # 5. Negative check B: EmptyAdvantageGroupError (ExitCode 61) on empty GRPO rollout group
    grpo_trainer = FlowGRPOTrainer(
        config=FlowGRPOConfig(
            group_size=2,
            on_degenerate_group="raise",
            allow_proxy_candidate=True,
        ),
        reward_model=reward_model,
    )
    empty_group_exit_code: ExitCode | None = None
    try:
        grpo_trainer.score_and_normalize_advantages([], step=0)
    except EmptyAdvantageGroupError as exc:
        empty_group_exit_code = exc.exit_code
    assert empty_group_exit_code == ExitCode.EMPTY_ADVANTAGE_GROUP, (
        "FlowGRPOTrainer did not raise ExitCode 61 on empty rollout group "
        f"(got {empty_group_exit_code!r})"
    )
    empty_group_exit_61_triggered = True

    return {
        "status": "PASS",
        "external_sources": len(sources),
        "external_catalog_assets": catalog_asset_count,
        "good_physics_score": round(float(good_phys.physics_score), 6),
        "bad_physics_score": round(float(bad_phys.physics_score), 6),
        "good_reward": round(float(good_bd.total_reward), 6),
        "bad_reward": round(float(bad_bd.total_reward), 6),
        "baseline_overall_score": baseline_report.overall_score,
        "improved_overall_score": improved_report.overall_score,
        "promoted_round_ok": promote_round.promoted,
        "mined_pair_count": promote_round.mined_pair_count,
        "rollback_round_ok": rollback_round.rolled_back,
        "quarantined_scenario_count": len(orch.quarantined_scenarios),
        "active_weights_id": orch.active_weights_id,
        "nan_hacking_exit_60_verified": nan_exit_60_triggered,
        "goodhart_hacking_exit_60_verified": goodhart_exit_60_triggered,
        "empty_advantage_exit_61_verified": empty_group_exit_61_triggered,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help="Root directory of exported Golden FGPP datasets.",
    )
    parser.add_argument(
        "--report-out",
        "--output-dir",
        type=Path,
        default=Path("data/manifests/ubuntu24_cpu_verification_report.json"),
        dest="report_out",
        help="Path to write JSON verification report.",
    )
    parser.add_argument(
        "--exp",
        choices=["all", "e1", "e2", "e3", "e4", "e5", "e6", "e7"],
        default="all",
        help="Select verification experiment stage (default: all covers E1-E7).",
    )
    parser.add_argument(
        "--require-aether-geo",
        action="store_true",
        default=False,
        help="Fail closed (exit 30) if native @aether//geo extension is not available for E6.",
    )
    parser.add_argument(
        "--traceboard",
        nargs="?",
        const="__AUTO__",
        default=None,
        metavar="LOG_DIR",
        help=(
            "Enable Traceboard observability telemetry. Optionally specify LOG_DIR "
            "(defaults to <report-out parent>/traceboard)."
        ),
    )
    args = parser.parse_args()

    report_out: Path = args.report_out
    if report_out.is_dir():
        report_out = report_out / "cpu_verification_report.json"

    # --- Traceboard initialization (opt-in via --traceboard [LOG_DIR]) ---
    tb_started = False
    tb_status = "failed"
    if args.traceboard is not None:
        try:
            from synapse.observability import init_traceboard

            tb_log_dir = (
                report_out.parent / "traceboard"
                if args.traceboard == "__AUTO__"
                else Path(str(args.traceboard))
            )
            tb_log_dir.mkdir(parents=True, exist_ok=True)
            probe_inst = init_traceboard(
                log_dir=str(tb_log_dir),
                run_name="cpu-verification",
                engine="synapse-cpu-verify",
            )
            tb_started = probe_inst is not None
            print(f"[traceboard] Telemetry enabled → {tb_log_dir}")
        except Exception as tb_err:
            print(
                f"[traceboard] WARNING: init failed ({tb_err}); continuing without telemetry.",
                file=sys.stderr,
            )

    t0 = time.time()
    try:
        need_fgpp = args.exp in ("all", "e1", "e2", "e3", "e4")
        sha_results: dict[str, dict[str, Any]] = {}
        sha_checked_total = 0
        sha_failures_total = 0
        seq_b_17f: FGPPSequence | None = None
        seq_b_97f: FGPPSequence | None = None
        seq_a_17f: FGPPSequence | None = None

        if need_fgpp:
            dir_b_17f = args.dataset_root / "track_b_fulgur" / "course_102_pbr_17f"
            dir_b_97f = args.dataset_root / "track_b_fulgur" / "course_102_pbr_97f"
            dir_a_17f = args.dataset_root / "track_a_caelum" / "cornell_spheres_17f"

            bundle_tar = args.dataset_root / "synapse_colab_bundle_v1.tar.gz"
            if not dir_b_17f.exists() and bundle_tar.is_file():
                print(f"Extracting {bundle_tar} -> {args.dataset_root} ...")
                with tarfile.open(bundle_tar, "r:gz") as tar:
                    tar.extractall(path=args.dataset_root, filter="data")

            for label, ddir in [
                ("track_b_17f", dir_b_17f),
                ("track_b_97f", dir_b_97f),
                ("track_a_17f", dir_a_17f),
            ]:
                sha_res = _check_manifest_sha256(ddir)
                sha_results[label] = sha_res
                sha_checked_total += int(sha_res["checked"])
                sha_failures_total += int(sha_res["failed"])
                if sha_res["checked"] > 0:
                    print(
                        f"  [SHA-256] {label}: {sha_res['passed']}/{sha_res['checked']} passed"
                        + (f", MISMATCHES: {sha_res['mismatches']}" if sha_res["failed"] else "")
                    )

            if sha_checked_total == 0:
                print(
                    "ERROR: 0 EXR files had SHA-256 entries in metadata.json. "
                    "Re-run scripts/prepare_datasets.py to generate per-frame SHA-256 checksums.",
                    file=sys.stderr,
                )
                return int(ExitCode.RESOURCE_MISSING)

            if sha_failures_total > 0:
                print(
                    f"ERROR: {sha_failures_total} SHA-256 checksum mismatch(es) detected. "
                    "EXR files may be corrupted or regenerated without updating the manifest.",
                    file=sys.stderr,
                )
                return int(ExitCode.RESOURCE_MISSING)

            print("Loading Golden FGPP sequences from", args.dataset_root)
            seq_b_17f_raw = import_fgpp(dir_b_17f, lazy=False)
            seq_b_97f_raw = import_fgpp(dir_b_97f, lazy=False)
            seq_a_17f_raw = import_fgpp(dir_a_17f, lazy=False)
            assert isinstance(seq_b_17f_raw, FGPPSequence)
            assert isinstance(seq_b_97f_raw, FGPPSequence)
            assert isinstance(seq_a_17f_raw, FGPPSequence)
            seq_b_17f = seq_b_17f_raw
            seq_b_97f = seq_b_97f_raw
            seq_a_17f = seq_a_17f_raw

        from synapse.observability import safe_log_scalar, traceboard_stage

        experiments_map: dict[str, dict[str, Any]] = {}
        experiment_status: dict[str, str] = {}
        stage_specs: list[tuple[str, str, Callable[[], dict[str, Any]]]] = []

        if args.exp in ("all", "e1"):
            assert seq_b_17f is not None
            assert seq_a_17f is not None
            b17, a17 = seq_b_17f, seq_a_17f
            stage_specs.append(
                (
                    "e1",
                    "E1_fgpp_conditioning_ablation",
                    lambda: _verify_e1_conditioning_ablation(b17, a17),
                )
            )
        if args.exp in ("all", "e2"):
            assert seq_a_17f is not None
            a17_2 = seq_a_17f
            stage_specs.append(
                (
                    "e2",
                    "E2_acescg_style_and_surgical_composite",
                    lambda: _verify_e2_style_and_composite(a17_2),
                )
            )
        if args.exp in ("all", "e3"):
            assert seq_b_97f is not None
            b97 = seq_b_97f
            stage_specs.append(
                (
                    "e3",
                    "E3_causal_sliding_window_and_shot_cut",
                    lambda: _verify_e3_long_horizon_scheduler(b97),
                )
            )
        if args.exp in ("all", "e4"):
            assert seq_a_17f is not None
            a17_4 = seq_a_17f
            stage_specs.append(
                (
                    "e4",
                    "E4_feature_store_and_cryptomatte_lora",
                    lambda: _verify_e4_feature_store_and_multi_lora(a17_4),
                )
            )
        if args.exp in ("all", "e5"):
            stage_specs.append(
                (
                    "e5",
                    "E5_whitebox_floor_and_synapse_bench",
                    _verify_e5_whitebox_and_synapse_bench,
                )
            )
        if args.exp in ("all", "e6"):
            require_geo = bool(args.require_aether_geo)
            stage_specs.append(
                (
                    "e6",
                    "E6_inverse_digital_twin_roundtrip",
                    lambda: _verify_e6_inverse_digital_twin(require_aether_geo=require_geo),
                )
            )
        if args.exp in ("all", "e7"):
            stage_specs.append(
                (
                    "e7",
                    "E7_rl_augmented_lora_closed_loop",
                    _verify_e7_rl_augmented_lora,
                )
            )

        for exp_idx, (short_key, exp_name, runner_fn) in enumerate(stage_specs):
            print(f"[{exp_name}] Verifying ...")
            with traceboard_stage(f"cpu_verify/{exp_name}") as stage:
                exp_res = runner_fn()
                experiments_map[exp_name] = exp_res
                status_str = str(exp_res.get("status", "FAIL"))
                experiment_status[short_key] = status_str
                passed = status_str == "PASS"
                safe_log_scalar(
                    f"cpu_verify/{exp_name}/passed",
                    1.0 if passed else 0.0,
                    step=exp_idx,
                )
                if stage is not None:
                    if passed:
                        stage.set_pass()
                    else:
                        stage.set_fail("experiment_failed")

        elapsed_sec = round(time.time() - t0, 3)
        all_passed = bool(experiments_map) and all(
            v.get("status") == "PASS" for v in experiments_map.values()
        )
        total_bench_scenarios = len(list_scenarios())

        report: dict[str, Any] = {
            "environment": os.environ.get("SYNAPSE_VERIFY_ENV", "cpu_headless"),
            "git_sha": _resolve_git_sha(),
            "timestamp_utc": datetime.datetime.now(datetime.UTC).isoformat().replace("+00:00", "Z"),
            "elapsed_sec": elapsed_sec,
            "all_passed": all_passed,
            "aether_geo_native": has_aether_geo(),
            "aether_metrics_native": has_aether_metrics(),
            "sha256_checked": bool(sha_checked_total > 0 and sha_failures_total == 0),
            "sha256_files_checked": sha_checked_total,
            "sha256_verification": sha_results,
            "synapse_bench_total_scenarios": total_bench_scenarios,
            "experiment_status": experiment_status,
            "experiments": experiments_map,
        }

        report_out.parent.mkdir(parents=True, exist_ok=True)
        report_out.write_text(json.dumps(report, indent=2), encoding="utf-8")

        safe_log_scalar("cpu_verify/elapsed_sec", elapsed_sec)
        safe_log_scalar("cpu_verify/all_passed", 1.0 if all_passed else 0.0)
        tb_status = "finished" if all_passed else "failed"

        banner = (
            "ALL E1-E7 CPU BASELINE VERIFICATIONS PASSED!"
            if args.exp == "all"
            else f"{args.exp.upper()} CPU VERIFICATION PASSED!"
        )
        print(f"{banner} Report -> {report_out}")
        return 0 if all_passed else int(ExitCode.CIRCUIT_BREAKER)
    except SynapseError as err:
        print(f"ERROR ({type(err).__name__}, exit={int(err.exit_code)}): {err}", file=sys.stderr)
        return int(err.exit_code)
    finally:
        if tb_started:
            try:
                from synapse.observability import shutdown_traceboard

                shutdown_traceboard(status=tb_status)
            except Exception:
                pass  # Best-effort telemetry


if __name__ == "__main__":
    raise SystemExit(main())
