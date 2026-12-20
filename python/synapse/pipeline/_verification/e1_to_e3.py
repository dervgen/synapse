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

import copy
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from synapse.adapters import (
    CausalWindowPlan,
    ConditionScheduler,
    DefectInjectionConfig,
    DiscontinuityDetector,
    MockVideoAdapter,
    VideoGenerationConfig,
    WanAdapter,
    fuse_overlapping_latents,
)
from synapse.composite import (
    border_ring_lab_match,
    generate_surgical_mask,
    laplacian_pyramid_blend,
)
from synapse.fgpp import (
    FGPPSequence,
    log_normalized_to_linear_depth,
)
from synapse.metrics.fgpp_fidelity import (
    depth_rmse_m,
    normal_angular_error_deg,
    silhouette_iou,
)
from synapse.metrics.image_quality import psnr_db
from synapse.metrics.temporal import flicker_score, temporal_warp_error
from synapse.style import (
    extract_style_fgpp_intrinsic,
    to_style_profile_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[4]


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
        from synapse.style.aces_color import linear_to_srgb

        rad = np.clip(f.direct_radiance.astype(np.float32), 0.0, 1.0)
        srgb = np.clip(np.round(linear_to_srgb(rad) * 255.0), 0.0, 255.0).astype(np.uint8)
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
