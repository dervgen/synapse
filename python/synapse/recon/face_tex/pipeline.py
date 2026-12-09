# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""End-to-end FaceTexturePipeline orchestrator (SYN-RFC-0072, PR-FT10)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from synapse.metrics.face_texture import compute_light_flip_invariance
from synapse.recon.face_tex.delight_pbr import run_delight_and_pbr_stage
from synapse.recon.face_tex.fitting import (
    FaceFittingBackend,
    select_fitting_backend_for_config,
)
from synapse.recon.face_tex.ingest import (
    FaceDetectorParser,
    FrameHint,
    ingest_facial_inputs,
)
from synapse.recon.face_tex.packager import (
    attach_facial_pbr_to_human_glb,
    dilate_uv_gutter,
    export_facial_pbr_pack,
    transfer_facial_pbr_pack,
    validate_facial_pbr_pack,
)
from synapse.recon.face_tex.schemas import (
    FaceTexConfig,
    FaceTexResult,
)
from synapse.recon.face_tex.uv_bake import bake_multiview_facial_uv


class FaceTexturePipeline:
    """Stateless 5-stage facial PBR texture reconstruction pipeline (SYN-RFC-0072)."""

    def __init__(
        self,
        config: FaceTexConfig | None = None,
        *,
        parser: FaceDetectorParser | None = None,
        fitter: FaceFittingBackend | None = None,
        serving_client: Any = None,
    ) -> None:
        self.config = config if config is not None else FaceTexConfig()
        self._parser = parser
        self._fitter = fitter
        self._serving_client = serving_client

    def run(
        self,
        source: str | Path | np.ndarray | list[np.ndarray],
        *,
        output_dir: str | Path | None = None,
        attach_glb: str | Path | None = None,
        frame_hints: list[FrameHint] | None = None,
    ) -> FaceTexResult:
        """Execute Stage 1..5 reconstruction, optional cross-topology transfer, and export."""
        self.config.validate_commercial_policy()
        timings: dict[str, float] = {}
        t_all = time.monotonic()

        # Stage 1: Three-modality ingest, 19-class parsing, dual-bank keyframe selection
        t0 = time.monotonic()
        ingest = ingest_facial_inputs(
            source,
            self.config,
            frame_hints=frame_hints,
            parser=self._parser,
            serving_client=self._serving_client,
        )
        timings["stage1_ingest"] = round(time.monotonic() - t0, 4)

        # Stage 2: 3D parametric head fitting (shared identity across Neutral + Expression banks)
        t0 = time.monotonic()
        fitter = (
            self._fitter
            if self._fitter is not None
            else select_fitting_backend_for_config(self.config, serving_client=self._serving_client)
        )
        all_kfs = [*ingest.neutral_bank, *ingest.expression_bank]
        fit_state = fitter.fit(all_kfs, self.config)
        timings["stage2_fit"] = round(time.monotonic() - t0, 4)

        # Stage 3: Visibility-weighted multi-view / video photometric UV baking & fusion
        t0 = time.monotonic()
        bake = bake_multiview_facial_uv(
            ingest.neutral_bank,
            fit_state,
            resolution=self.config.resolution,
            grazing_exponent=self.config.grazing_exponent,
            enable_video_sr=(self.config.modality == "video"),
        )
        timings["stage3_uv_bake"] = round(time.monotonic() - t0, 4)

        # Stage 4: Delighting, masked UV completion, 10-map PBR, dynamic wrinkles & iris
        t0 = time.monotonic()
        pack = run_delight_and_pbr_stage(
            bake,
            self.config,
            uv_space=fit_state.internal_uv_space,
            neutral_keyframes=ingest.neutral_bank,
            expression_keyframes=ingest.expression_bank,
            fit_state=fit_state,
            serving_client=self._serving_client,
        )
        pack.normal_convention = self.config.normal_convention
        pack.gutter_px = self.config.gutter_px
        timings["stage4_delight_pbr"] = round(time.monotonic() - t0, 4)

        # Measure real visible-region protection drift (NEG-FT03: pre-completion vs completed, uncapped)
        high_vis = bake.visibility_mask >= self.config.visible_protect_threshold
        vis_drift_de = 0.0
        if np.any(high_vis):
            pre_comp = (
                pack.pre_completion_albedo
                if pack.pre_completion_albedo is not None
                else bake.raw_baked_uv
            )
            vis_drift_de = float(compute_light_flip_invariance(pre_comp, pack.albedo, high_vis))

        # Stage 5: Cross-topology UV transfer + 16px gutter dilation + physical validation + export
        t0 = time.monotonic()
        if fit_state.internal_uv_space != self.config.uv_space:
            pack = transfer_facial_pbr_pack(
                pack,
                self.config.uv_space,
                gnm_weights_path=self.config.gnm_weights_path,
            )
        elif self.config.gutter_px > 0 and np.any(~bake.uv_valid_mesh_mask):
            vm = bake.uv_valid_mesh_mask
            pack.albedo = dilate_uv_gutter(pack.albedo, vm, gutter_px=self.config.gutter_px)
            pack.normal = dilate_uv_gutter(pack.normal, vm, gutter_px=self.config.gutter_px)
            pack.micro_normal = dilate_uv_gutter(
                pack.micro_normal, vm, gutter_px=self.config.gutter_px
            )
            pack.roughness = dilate_uv_gutter(pack.roughness, vm, gutter_px=self.config.gutter_px)
            pack.specular = dilate_uv_gutter(pack.specular, vm, gutter_px=self.config.gutter_px)
            pack.ao_cavity = dilate_uv_gutter(pack.ao_cavity, vm, gutter_px=self.config.gutter_px)
            pack.displacement = dilate_uv_gutter(
                pack.displacement, vm, gutter_px=self.config.gutter_px
            )
            pack.thickness = dilate_uv_gutter(pack.thickness, vm, gutter_px=self.config.gutter_px)
            pack.fuzz_mask = dilate_uv_gutter(pack.fuzz_mask, vm, gutter_px=self.config.gutter_px)

        quality_report = validate_facial_pbr_pack(
            pack,
            raise_on_failure=True,
            visible_protect_delta_e00=vis_drift_de,
        )

        output_paths: dict[str, str] = {}
        if output_dir is not None:
            output_paths = export_facial_pbr_pack(
                pack,
                output_dir,
                export_exr=self.config.export_exr,
                normal_convention=self.config.normal_convention,
            )
            if attach_glb is not None:
                dst_glb = Path(output_dir) / f"{Path(attach_glb).stem}_face_textured.glb"
                rel_tex = {
                    k: f"textures/face_{k}.png"
                    for k in (
                        "albedo",
                        "normal",
                        "micro_normal",
                        "roughness",
                        "ao_cavity",
                        "displacement",
                        "thickness",
                        "fuzz_mask",
                        "wrinkle_map",
                    )
                }
                if pack.eye_subpack is not None:
                    rel_tex["iris_detail"] = "textures/face_iris_detail.png"
                attached = attach_facial_pbr_to_human_glb(
                    pack,
                    attach_glb,
                    dst_glb,
                    texture_rel_paths=rel_tex,
                )
                output_paths["attached_glb"] = str(attached)
        elif attach_glb is not None:
            dst_glb = Path(attach_glb).with_name(f"{Path(attach_glb).stem}_face_textured.glb")
            attached = attach_facial_pbr_to_human_glb(pack, attach_glb, dst_glb)
            output_paths["attached_glb"] = str(attached)

        timings["stage5_package"] = round(time.monotonic() - t0, 4)
        timings["total_sec"] = round(time.monotonic() - t_all, 4)

        return FaceTexResult(
            config=self.config,
            pbr_pack=pack,
            fit_state=fit_state,
            neutral_keyframe_count=len(ingest.neutral_bank),
            expr_keyframe_count=len(ingest.expression_bank),
            stage_timings_sec=timings,
            quality_report=quality_report,
            output_paths=output_paths,
            warnings=list(ingest.warnings),
        )
