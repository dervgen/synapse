# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""End-to-end InverseMuscleRecon-v1 pipeline (ingest -> fiber_fitter -> subdermal_baker -> verify -> export)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.io.png import write_png_stdlib
from synapse.recon.muscle_detail.contracts import (
    MAX_VEIN_HEIGHT_MM,
    MIN_TAUT_ROUGHNESS_DELTA,
    MuscleFiberSpec,
    MuscleSurfaceDetailSpec,
    MuscleTissueIRBundle,
    TissueZoneId,
)
from synapse.recon.muscle_detail.fiber_fitter import (
    FiberFitConfig,
    FiberFitResult,
    fit_dataset_muscle_and_tissue,
)
from synapse.recon.muscle_detail.muscle_ingest import (
    IngestedMuscleDataset,
    PoseMeshObservation,
    ingest_action_video_observations,
    ingest_dual_pose_observations,
)
from synapse.recon.muscle_detail.subdermal_baker import (
    SubdermalBakeConfig,
    SubdermalBakeOutput,
    bake_subdermal_muscle_detail,
)
from synapse.recon.muscle_detail.templates import (
    BodyProfile,
    build_uv_sulcus_band_mask,
    build_uv_vascular_band_mask,
)
from synapse.recon.muscle_detail.verifier import (
    MuscleReconVerificationReport,
    check_commercial_cleanroom_policy,
    verify_muscle_recon_outputs,
)


@dataclass(frozen=True)
class MuscleDetailReconConfig:
    """Configuration for ``run_muscle_detail_recon`` (SYN-RFC-0081)."""

    character_id: str = "character_01"
    body_profile: BodyProfile = "average"
    bmi: float | None = None
    commercial_only: bool = True
    source_model_id: str = "analytical_inverse_muscle_v1"
    license_spdx: str = "Apache-2.0"
    require_gpu_backend: bool = False
    gpu_backend_available: bool = False
    require_non_degenerate: bool = True
    strict_gate: bool = True
    uv_resolution: int = 128
    fit_config: FiberFitConfig = field(default_factory=FiberFitConfig)
    bake_config: SubdermalBakeConfig = field(default_factory=SubdermalBakeConfig)
    output_dir: Path | None = None


@dataclass(frozen=True)
class MuscleDetailReconResult:
    """Full structured output of ``run_muscle_detail_recon``."""

    bundle: MuscleTissueIRBundle
    surface_detail: MuscleSurfaceDetailSpec
    fit_result: FiberFitResult
    bake_output: SubdermalBakeOutput
    verification: MuscleReconVerificationReport
    exported_files: dict[str, str]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "character_id": self.bundle.character_id,
            "fiber_count": len(self.bundle.muscle_fibers),
            "tissue_zone_count": len(self.bundle.tissue_zones),
            "rbf_target_count": len(self.bundle.rbf_targets),
            "spring_bone_count": len(self.bundle.spring_bones),
            "mean_radial_error_mm": round(self.fit_result.mean_radial_error_mm, 4),
            "volume_drift_pct": round(self.fit_result.volume_drift_pct, 4),
            "contour_iou_gain": round(self.fit_result.contour_iou_gain, 5),
            "vein_max_height_mm": self.surface_detail.vein_max_height_mm,
            "sulcus_strength": self.surface_detail.sulcus_strength,
            "taut_roughness_delta": self.surface_detail.taut_roughness_delta,
            "sweat_coat_boost": self.surface_detail.sweat_coat_boost,
            "verification": self.verification.to_dict(),
            "exported_files": dict(self.exported_files),
        }


def _synthesize_mesh_only_uv_pair(
    resolution: int,
    max_tension: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic strain-driven delit UV pair when mesh-only observations lack UV plates."""
    res = max(32, int(resolution))
    vasc_mask = build_uv_vascular_band_mask(res, res)
    sulc_mask = build_uv_sulcus_band_mask(res, res)
    relaxed = np.full((res, res, 3), 0.55, dtype=np.float32)
    flexed = relaxed.copy()

    peak_t = float(np.max(max_tension)) if max_tension.size > 0 else 0.0
    if peak_t <= 1e-4:
        return relaxed, flexed, vasc_mask, sulc_mask

    # Inject mild deterministic groove darkening strictly proportional to fitted tension
    _yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        indexing="ij",
    )
    groove = np.exp(-(((xx - 0.18) / 0.025) ** 2)) * sulc_mask * min(peak_t, 1.0)
    flexed = np.clip(flexed - 0.14 * groove[..., None], 0.0, 1.0).astype(np.float32)
    return relaxed, flexed, vasc_mask, sulc_mask


def _export_muscle_recon_artifacts(
    output_dir: Path,
    bundle: MuscleTissueIRBundle,
    surface_detail: MuscleSurfaceDetailSpec,
    bake_output: SubdermalBakeOutput,
) -> dict[str, str]:
    """Write ``muscle_tissue_ir.json``, ``muscle_surface_detail.json``, and PNG/NPY texture maps."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    exported: dict[str, str] = {}

    ir_path = out / "muscle_tissue_ir.json"
    ir_path.write_text(
        json.dumps(bundle.to_aether_wire_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    exported["muscle_tissue_ir"] = str(ir_path)

    sd_path = out / "muscle_surface_detail.json"
    sd_path.write_text(
        json.dumps(surface_detail.to_aether_wire_dict(), indent=2) + "\n",
        encoding="utf-8",
    )
    exported["muscle_surface_detail"] = str(sd_path)

    # Encode linear maps to uint8 PNGs (via stdlib PNG writer) + float32 NPY for exact precision
    vein_u8 = np.clip(
        np.round((bake_output.vein_displacement_mm / max(MAX_VEIN_HEIGHT_MM, 1e-6)) * 255.0),
        0.0,
        255.0,
    ).astype(np.uint8)
    vein_png = write_png_stdlib(out / "vein_displacement.png", vein_u8)
    exported["vein_displacement_png"] = str(vein_png)

    vein_npy = out / "vein_displacement_mm.npy"
    np.save(vein_npy, bake_output.vein_displacement_mm.astype(np.float32))
    exported["vein_displacement_npy"] = str(vein_npy)

    sulcus_u8 = np.clip(np.round(bake_output.sulcus_ao_map * 255.0), 0.0, 255.0).astype(np.uint8)
    sulcus_png = write_png_stdlib(out / "sulcus_ao.png", sulcus_u8)
    exported["sulcus_ao_png"] = str(sulcus_png)

    taut_norm = np.clip(
        bake_output.taut_roughness_delta_map / MIN_TAUT_ROUGHNESS_DELTA,
        0.0,
        1.0,
    )
    taut_u8 = np.clip(np.round(taut_norm * 255.0), 0.0, 255.0).astype(np.uint8)
    taut_png = write_png_stdlib(out / "taut_roughness_delta.png", taut_u8)
    exported["taut_roughness_delta_png"] = str(taut_png)

    vasc_u8 = np.clip(np.round(bake_output.vascular_band_mask * 255.0), 0.0, 255.0).astype(np.uint8)
    vasc_png = write_png_stdlib(out / "vascular_band_mask.png", vasc_u8)
    exported["vascular_band_mask_png"] = str(vasc_png)

    return exported


def run_muscle_detail_recon(
    *,
    dataset: IngestedMuscleDataset | None = None,
    relaxed_obs: PoseMeshObservation | None = None,
    flexed_obs: PoseMeshObservation | None = None,
    video_frames: Sequence[PoseMeshObservation] | None = None,
    driver_joint_indices: Sequence[int] | None = None,
    soft_tissue_trajectories: dict[TissueZoneId, np.ndarray] | None = None,
    fps: float = 30.0,
    initial_fibers: Sequence[MuscleFiberSpec] | None = None,
    vascular_band_mask: np.ndarray | None = None,
    sulcus_band_mask: np.ndarray | None = None,
    flexed_curvature_map: np.ndarray | None = None,
    surface_strain_map: np.ndarray | None = None,
    fitzpatrick_f1_scores: Sequence[float] | None = None,
    dark_skin_control_sulcus_ao: np.ndarray | None = None,
    config: MuscleDetailReconConfig | None = None,
) -> MuscleDetailReconResult:
    """Execute full ``SYN-RFC-0081`` pipeline: ingest -> fit -> subdermal bake -> verify -> export."""
    cfg = config or MuscleDetailReconConfig()

    # Fail-closed NEG-MR07 upfront before heavy computation
    comm_errors = check_commercial_cleanroom_policy(
        source_model_id=cfg.source_model_id,
        license_spdx=cfg.license_spdx,
        commercial_only=cfg.commercial_only,
    )
    if comm_errors and cfg.strict_gate:
        raise ContractValidationError(
            "; ".join(comm_errors),
            agent_fix_hint="Use commercial-clean SPDX license and weights or pass commercial_only=False.",
        )
    if cfg.require_gpu_backend and not cfg.gpu_backend_available and cfg.strict_gate:
        raise BackendUnavailableError(
            "NEG-MR07: external GPU backend required (require_gpu_backend=True) but unavailable.",
            agent_fix_hint="Connect GPU backend or run analytical CPU path (require_gpu_backend=False).",
        )

    # Stage 1: Ingest
    if dataset is not None:
        ingested = dataset
    elif relaxed_obs is not None and flexed_obs is not None:
        ingested = ingest_dual_pose_observations(
            relaxed_obs,
            flexed_obs,
            soft_tissue_trajectories=soft_tissue_trajectories,
            fps=fps,
        )
    elif video_frames is not None:
        joints_for_bin = (
            list(driver_joint_indices)
            if driver_joint_indices is not None
            else (
                [f.driver_joint_index for f in initial_fibers] if initial_fibers else [10, 11, 50]
            )
        )
        ingested = ingest_action_video_observations(
            video_frames,
            joints_for_bin,
            soft_tissue_trajectories=soft_tissue_trajectories,
            fps=fps,
        )
    else:
        raise ContractValidationError(
            "run_muscle_detail_recon requires dataset, (relaxed_obs & flexed_obs), or video_frames.",
            agent_fix_hint="Supply ingested dataset, dual-pose observations, or action-video frames.",
        )

    # Stage 2: Multi-fiber LM fit + RBF PSD + Soft-tissue compliance + 60-step stability
    effective_fit_cfg = FiberFitConfig(
        max_iterations=cfg.fit_config.max_iterations,
        damping_lambda=cfg.fit_config.damping_lambda,
        volume_penalty_weight=cfg.fit_config.volume_penalty_weight,
        fit_endpoint_offsets=cfg.fit_config.fit_endpoint_offsets,
        max_endpoint_shift_m=cfg.fit_config.max_endpoint_shift_m,
        isovolumetric_compensation=cfg.fit_config.isovolumetric_compensation,
        rbf_min_residual_mm=cfg.fit_config.rbf_min_residual_mm,
        rbf_gaussian_radius_rad=cfg.fit_config.rbf_gaussian_radius_rad,
        use_torch_refine=cfg.fit_config.use_torch_refine,
        body_profile=cfg.body_profile,
        bmi=cfg.bmi,
        stability_steps=cfg.fit_config.stability_steps,
        stability_hz=cfg.fit_config.stability_hz,
    )
    fit_res = fit_dataset_muscle_and_tissue(
        ingested,
        initial_fibers=initial_fibers,
        config=effective_fit_cfg,
    )

    # Stage 3: Subdermal vein/sulcus/taut roughness bake
    if (
        ingested.relaxed_obs.delit_uv_rgb is not None
        and ingested.flexed_obs.delit_uv_rgb is not None
    ):
        rel_uv = ingested.relaxed_obs.delit_uv_rgb
        flex_uv = ingested.flexed_obs.delit_uv_rgb
        vasc_m = vascular_band_mask
        sulc_m = sulcus_band_mask
    else:
        rel_uv, flex_uv, auto_vasc, auto_sulc = _synthesize_mesh_only_uv_pair(
            cfg.uv_resolution,
            fit_res.max_tension,
        )
        vasc_m = vascular_band_mask if vascular_band_mask is not None else auto_vasc
        sulc_m = sulcus_band_mask if sulcus_band_mask is not None else auto_sulc

    bake_out = bake_subdermal_muscle_detail(
        rel_uv,
        flex_uv,
        vascular_band_mask=vasc_m,
        sulcus_band_mask=sulc_m,
        flexed_curvature_map=flexed_curvature_map,
        surface_strain_map=surface_strain_map,
        config=cfg.bake_config,
    )

    bundle = MuscleTissueIRBundle(
        character_id=cfg.character_id,
        tissue_zones=list(fit_res.tissue_zones),
        muscle_fibers=list(fit_res.fitted_fibers),
        rbf_targets=list(fit_res.rbf_targets),
        spring_bones=list(fit_res.spring_bones),
        surface_detail=bake_out.spec,
        source_model_id=cfg.source_model_id,
        license_spdx=cfg.license_spdx,
    )

    # Stage 4: Export (if requested) & unified NEG-MR01..07 verification
    exported: dict[str, str] = {}
    if cfg.output_dir is not None:
        exported = _export_muscle_recon_artifacts(
            cfg.output_dir,
            bundle,
            bake_out.spec,
            bake_out,
        )

    report = verify_muscle_recon_outputs(
        bundle,
        surface_detail=bake_out.spec,
        volume_drift_pct=fit_res.volume_drift_pct,
        contour_iou_gain=fit_res.contour_iou_gain,
        vein_displacement_mm=bake_out.vein_displacement_mm,
        vascular_band_mask=bake_out.vascular_band_mask,
        sulcus_ao_map=bake_out.sulcus_ao_map,
        fitzpatrick_f1_scores=fitzpatrick_f1_scores,
        dark_skin_control_sulcus_ao=dark_skin_control_sulcus_ao,
        require_non_degenerate=cfg.require_non_degenerate,
        commercial_only=cfg.commercial_only,
        require_gpu_backend=cfg.require_gpu_backend,
        gpu_backend_available=cfg.gpu_backend_available,
        stability_steps=cfg.fit_config.stability_steps,
        stability_hz=cfg.fit_config.stability_hz,
        raise_on_failure=cfg.strict_gate,
    )

    return MuscleDetailReconResult(
        bundle=bundle,
        surface_detail=bake_out.spec,
        fit_result=fit_res,
        bake_output=bake_out,
        verification=report,
        exported_files=exported,
    )


__all__ = [
    "MuscleDetailReconConfig",
    "MuscleDetailReconResult",
    "run_muscle_detail_recon",
]
