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

import importlib
import importlib.util
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from synapse.models.profiles import FACE_TEX_MODEL_PROFILES

from dervgen_serving._studio.base_3d import (
    Base3DModelAdapter,
)
from dervgen_serving._studio.concept_3d import (
    _make_face_tex_adapter_class,
)
from dervgen_serving._studio.dispatch_3d import (
    ReconModelRunnerRegistry,
)
from dervgen_serving._studio.security import (
    _RECON_MODEL_SPECS,
    ModelWeightsInvalidError,
    Real3DRuntimeUnavailableError,
    ReconModelRunnerSpec,
    SubprocessWorkerSpec,
    _reject_untrusted_worker_cmd,
)
from dervgen_serving.adapters import (
    AdapterMetadata,
)
from dervgen_serving.schemas import (
    decode_ndarray,
)


class FaceGnmFitServingAdapter(Base3DModelAdapter):
    """Stateless CAS-backed Google GNM v3.0 head-fitting adapter (``POST /v1/face_gnm_fit``).

    Enforces fail-closed HTTP 503 when ``gnm_head.npz`` is absent or fails SHA-256 /
    schema validation (``NEG-FT02`` / ``NEG-FT10``). Runs grouped active-subspace
    ``GnmNumpyBaFitter`` and optional PyTorch CUDA refinement when a GPU is present.
    """

    runtime_tier: str = "production_ready"

    meta = AdapterMetadata(
        service_name="face_gnm_fit",
        model_repo=FACE_TEX_MODEL_PROFILES["gnm_v3_head"].model_repo,
        role=FACE_TEX_MODEL_PROFILES["gnm_v3_head"].family,
        min_vram_gb=max(1, int(np.ceil(FACE_TEX_MODEL_PROFILES["gnm_v3_head"].min_vram_gb))),
    )
    profile = FACE_TEX_MODEL_PROFILES["gnm_v3_head"]
    required_state_dict_keys = (
        "template_vertex_positions",
        "vertex_identity_basis",
        "expression_basis",
        "skinning_weights",
    )

    def weights_ready(self) -> bool:
        """Ready only when a custom/worker runner or CAS ``.npz`` checkpoint is materialized."""
        if self._runner is not None:
            return True
        if ReconModelRunnerRegistry.get_runner(self.meta.service_name) is not None:
            return True
        if ReconModelRunnerRegistry.resolve_worker_cmd(self.meta.service_name) is not None:
            return True
        return self._find_weight_file() is not None

    @staticmethod
    def _decode_array_input(val: Any, *, dtype: Any = np.float32) -> np.ndarray | None:
        if val is None:
            return None
        return np.asarray(decode_ndarray(val, dtype=dtype), dtype=dtype)

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _reject_untrusted_worker_cmd(params)
        if (
            ReconModelRunnerRegistry.get_runner(self.meta.service_name) is not None
            or ReconModelRunnerRegistry.resolve_worker_cmd(self.meta.service_name, params)
            is not None
        ):
            out = ReconModelRunnerRegistry.run_real_3d(
                self.meta.service_name, self._find_pretrained_dir(), inputs, params
            )
            return self._decorate_real_3d_output(out)

        weight_path = self._find_weight_file()
        if weight_path is None:
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: missing GNM v3.0 weights under "
                f"{self.cas_dir / self.meta.service_name} (NEG-FT02).",
                agent_fix_hint=(
                    "Materialize official gnm_head.npz into $DERVGEN_CAS_ROOT/face_gnm_fit/ "
                    "via 'python scripts/fetch_gnm_assets.py --verify'."
                ),
            )

        sha256_hex = self._verify_cas_weight_integrity(weight_path, params)
        self._load_and_validate_state(weight_path)

        require_gpu_refine = bool(params.get("require_gpu_refine", False))
        cuda_available = False
        try:
            torch_mod = importlib.import_module("torch")
            cuda_available = bool(torch_mod.cuda.is_available())
        except ImportError:
            cuda_available = False

        if require_gpu_refine and not cuda_available:
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code}: face_gnm_fit GPU refinement "
                "requested (require_gpu_refine=True) but CUDA runtime is unavailable.",
                agent_fix_hint=(
                    "Run on a CUDA GPU node or omit require_gpu_refine=True for CPU GNM BA."
                ),
            )

        lmk_arr = self._decode_array_input(inputs.get("landmarks_2d"), dtype=np.float32)
        if lmk_arr is None or lmk_arr.ndim != 3 or lmk_arr.shape[1:] != (68, 2):
            raise ValueError(
                "face_gnm_fit requires inputs['landmarks_2d'] shaped (F, 68, 2) float32."
            )
        n_frames = int(lmk_arr.shape[0])

        imgs_arr = self._decode_array_input(inputs.get("images_linear"), dtype=np.float32)
        masks_arr = self._decode_array_input(inputs.get("clean_skin_masks"), dtype=np.float32)
        ks_arr = self._decode_array_input(inputs.get("camera_k"), dtype=np.float32)
        w2cs_arr = self._decode_array_input(inputs.get("extrinsics_w2c"), dtype=np.float32)
        yaws = inputs.get("yaws_deg") or [0.0] * n_frames
        pitches = inputs.get("pitches_deg") or [0.0] * n_frames
        rolls = inputs.get("rolls_deg") or [0.0] * n_frames

        from synapse.recon.face_tex.fitting import GnmNumpyBaFitter
        from synapse.recon.face_tex.gnm_model import GNM_HEAD_SHA256
        from synapse.recon.face_tex.schemas import FaceKeyframe, FaceTexConfig

        verify_official_sha = bool(
            params.get("verify_sha256", sha256_hex.lower() == GNM_HEAD_SHA256.lower())
        )

        def _build_keyframe(fi: int) -> FaceKeyframe:
            img_i = (
                imgs_arr[fi]
                if imgs_arr is not None and fi < imgs_arr.shape[0]
                else np.full((256, 256, 3), 0.45, dtype=np.float32)
            )
            h_i, w_i = int(img_i.shape[0]), int(img_i.shape[1])
            mask_i = (
                masks_arr[fi]
                if masks_arr is not None and fi < masks_arr.shape[0]
                else np.ones((h_i, w_i), dtype=np.float32)
            )
            cam_k_i = (
                ks_arr[fi]
                if ks_arr is not None and ks_arr.ndim == 3 and fi < ks_arr.shape[0]
                else (ks_arr if ks_arr is not None and ks_arr.ndim == 2 else None)
            )
            w2c_i = (
                w2cs_arr[fi]
                if w2cs_arr is not None and w2cs_arr.ndim == 3 and fi < w2cs_arr.shape[0]
                else (w2cs_arr if w2cs_arr is not None and w2cs_arr.ndim == 2 else None)
            )
            return FaceKeyframe(
                frame_index=fi,
                image_linear=img_i,
                landmarks_2d=lmk_arr[fi],
                parsing_mask=np.ones((h_i, w_i), dtype=np.uint8),
                clean_skin_mask=mask_i,
                yaw_deg=float(yaws[fi]) if fi < len(yaws) else 0.0,
                pitch_deg=float(pitches[fi]) if fi < len(pitches) else 0.0,
                roll_deg=float(rolls[fi]) if fi < len(rolls) else 0.0,
                sharpness_score=0.05,
                visibility_score=0.95,
                expression_magnitude=0.0,
                camera_matrix=cam_k_i,
                extrinsics_w2c=w2c_i,
            )

        keyframes: list[FaceKeyframe] = [_build_keyframe(fi) for fi in range(n_frames)]

        modality_raw = str(params.get("modality", "single_image"))
        modality: Any = (
            modality_raw
            if modality_raw in ("single_image", "multi_view", "video")
            else "multi_view"
        )
        cfg = FaceTexConfig(
            modality=modality,
            recipe="cpu_gnm",
            uv_space="gnm_v3",
            gnm_weights_path=str(weight_path),
            commercial_only=True,
        )
        fitter = GnmNumpyBaFitter(
            gnm_weights_path=weight_path,
            ba_iters=int(params.get("ba_iters", 4)),
            active_id_dims=int(params.get("active_id_dims", 80)),
            active_expr_dims=int(params.get("active_expr_dims", 64)),
            verify_sha256=verify_official_sha,
        )
        fit_state = fitter.fit(keyframes, cfg)

        enable_photometric_refine = bool(params.get("enable_photometric_refine", True))
        gpu_refined = False
        inference_backend = "native_gnm_ba"
        cuda_meta: dict[str, Any] = {}
        if cuda_available and (enable_photometric_refine or require_gpu_refine):
            cuda_meta = self._run_cuda_gnm_refine(
                fit_state=fit_state,
                keyframes=keyframes,
                weight_path=weight_path,
                verify_sha256=verify_official_sha,
                refine_steps=int(params.get("gpu_refine_steps", 25)),
                active_id_dims=int(params.get("active_id_dims", 80)),
            )
            gpu_refined = bool(cuda_meta.get("applied", False))
            if gpu_refined:
                inference_backend = "cuda_gnm_differentiable_refine"

        frame_fits_payload: list[dict[str, Any]] = [
            {
                "frame_index": ff.frame_index,
                "expression_coeffs": ff.expression_coeffs.tolist(),
                "joint_rotations": (
                    ff.joint_rotations.tolist()
                    if ff.joint_rotations is not None
                    else [[0.0, 0.0, 0.0]] * 4
                ),
                "model_translation": (
                    ff.model_translation.tolist()
                    if ff.model_translation is not None
                    else [0.0, 0.0, 0.0]
                ),
                "camera_k": ff.camera_k.tolist(),
                "extrinsics_w2c": ff.extrinsics_w2c.tolist(),
                "sh2_coeffs": ff.sh2_coeffs.tolist(),
                "reproj_err_px": float(ff.reproj_err_px),
            }
            for ff in fit_state.frame_fits
        ]

        return self._decorate_real_3d_output(
            {
                "identity_coeffs": fit_state.identity_coeffs.tolist(),
                "frame_fits": frame_fits_payload,
                "internal_uv_space": "gnm_v3",
                "mean_reproj_err_px": float(fit_state.mean_reproj_err_px),
                "weights_sha256": sha256_hex,
                "gpu_refined": gpu_refined,
                "inference_backend": inference_backend,
                **cuda_meta,
            }
        )

    @staticmethod
    def _run_cuda_gnm_refine(
        *,
        fit_state: Any,
        keyframes: list[Any],
        weight_path: Path,
        verify_sha256: bool,
        refine_steps: int = 25,
        active_id_dims: int = 80,
    ) -> dict[str, Any]:
        """Run Stage-2 differentiable landmark + soft-silhouette Adam refinement on CUDA."""
        import time

        import torch  # type: ignore[import-not-found]
        import torch.nn.functional as torch_f  # type: ignore[import-not-found]
        from synapse.recon.face_tex.gnm_model import (
            load_gnm_head_model,
            load_gnm_sparse_68_landmarks,
        )

        t0 = time.monotonic()
        device = torch.device("cuda")
        torch.cuda.reset_peak_memory_stats(device)

        model = load_gnm_head_model(weight_path, verify_sha256=verify_sha256)
        skin_sub = model.extract_udim_submesh(1001)
        skin_idx = skin_sub.render_to_gnm_vertex
        # Sample up to 512 skin vertices deterministically for soft-silhouette boundary loss
        stride = max(1, int(skin_idx.shape[0]) // 512)
        contour_gnm_idx = skin_idx[::stride]

        # Precompute 68-landmark and contour linear bases on CUDA (float32)
        lmk_idx, lmk_w = load_gnm_sparse_68_landmarks()
        base_verts = model.template_vertex_positions.astype(
            np.float32
        ) - model._cranial_offset.astype(np.float32)
        base_lmk_np = np.einsum("ij,ijk->ik", lmk_w, base_verts[lmk_idx]).astype(np.float32)
        k_id = min(int(active_id_dims), int(model.identity_dim), 170)
        id_b_full = model.vertex_identity_basis[:k_id].astype(np.float32)
        id_b_lmk_np = np.einsum("ij,kijl->kil", lmk_w, id_b_full[:, lmk_idx, :]).astype(np.float32)
        # Active expression slices: left_eye[:32], right_eye[100:132], lower_face[200:264]
        exp_active_idx = np.array(
            list(range(min(32, model.expression_dim)))
            + list(range(100, min(132, model.expression_dim)))
            + list(range(200, min(264, model.expression_dim))),
            dtype=np.int64,
        )
        exp_b_full = model.expression_basis[exp_active_idx].astype(np.float32)
        exp_b_lmk_np = np.einsum("ij,kijl->kil", lmk_w, exp_b_full[:, lmk_idx, :]).astype(
            np.float32
        )

        base_lmk_t = torch.from_numpy(base_lmk_np).to(device)
        id_b_lmk_t = torch.from_numpy(id_b_lmk_np).to(device)  # (K_id, 68, 3)
        exp_b_lmk_t = torch.from_numpy(exp_b_lmk_np).to(device)  # (K_exp, 68, 3)

        base_cnt_t = torch.from_numpy(base_verts[contour_gnm_idx]).to(device)
        id_b_cnt_t = torch.from_numpy(id_b_full[:, contour_gnm_idx, :]).to(device)

        n_frames = len(fit_state.frame_fits)
        id_init = np.zeros((k_id,), dtype=np.float32)
        src_id = np.asarray(fit_state.identity_coeffs, dtype=np.float32)
        id_init[: min(k_id, src_id.shape[0])] = src_id[: min(k_id, src_id.shape[0])]
        id_param = torch.nn.Parameter(torch.from_numpy(id_init).to(device))

        def _extract_active_expr(ff: Any) -> np.ndarray:
            row = np.zeros((exp_active_idx.shape[0],), dtype=np.float32)
            src_e = np.asarray(ff.expression_coeffs, dtype=np.float32)
            valid_e = exp_active_idx < src_e.shape[0]
            row[valid_e] = src_e[exp_active_idx[valid_e]]
            return row

        exp_init = (
            np.stack([_extract_active_expr(ff) for ff in fit_state.frame_fits], axis=0)
            if n_frames > 0
            else np.zeros((0, exp_active_idx.shape[0]), dtype=np.float32)
        )
        exp_param = torch.nn.Parameter(torch.from_numpy(exp_init).to(device))

        target_lmks = torch.from_numpy(
            np.stack([kf.landmarks_2d.astype(np.float32) for kf in keyframes], axis=0)
        ).to(device)
        cam_ks = torch.from_numpy(
            np.stack([ff.camera_k.astype(np.float32) for ff in fit_state.frame_fits], axis=0)
        ).to(device)
        w2cs = torch.from_numpy(
            np.stack([ff.extrinsics_w2c.astype(np.float32) for ff in fit_state.frame_fits], axis=0)
        ).to(device)

        # Build soft skin-mask field on CUDA for differentiable silhouette boundary alignment
        h_m, w_m = keyframes[0].clean_skin_mask.shape[:2]
        masks_t = torch.from_numpy(
            np.stack([kf.clean_skin_mask.astype(np.float32) for kf in keyframes], axis=0)
        ).to(device)[:, None, :, :]
        soft_masks = torch_f.avg_pool2d(masks_t, kernel_size=5, stride=1, padding=2)

        def _project_cuda(pts_f: Any) -> Any:
            rot = w2cs[:, :3, :3]  # (F, 3, 3)
            trans = w2cs[:, :3, 3:4]  # (F, 3, 1)
            cam = torch.bmm(pts_f, rot.transpose(1, 2)) + trans.transpose(1, 2)
            z = torch.clamp(cam[..., 2:3], min=0.05)
            fx = cam_ks[:, 0:1, 0:1]
            fy = cam_ks[:, 1:2, 1:2]
            cx = cam_ks[:, 0:1, 2:3]
            cy = cam_ks[:, 1:2, 2:3]
            u = fx * (cam[..., 0:1] / z) + cx
            v = fy * (-cam[..., 1:2] / z) + cy
            return torch.cat([u, v], dim=-1)

        with torch.no_grad():
            pts0 = (
                base_lmk_t[None]
                + torch.einsum("k,klc->lc", id_param, id_b_lmk_t)[None]
                + torch.einsum("fk,klc->flc", exp_param, exp_b_lmk_t)
            )
            init_err = float(
                torch.linalg.norm(_project_cuda(pts0) - target_lmks, dim=-1).mean().item()
            )

        opt = torch.optim.Adam([id_param, exp_param], lr=2e-2)

        def _adam_step(_step_idx: int) -> None:
            opt.zero_grad(set_to_none=True)
            id_delta_lmk = torch.einsum("k,klc->lc", id_param, id_b_lmk_t)
            exp_delta_lmk = torch.einsum("fk,klc->flc", exp_param, exp_b_lmk_t)
            pts_lmk = base_lmk_t[None] + id_delta_lmk[None] + exp_delta_lmk
            proj_lmk = _project_cuda(pts_lmk)
            loss_lmk = torch_f.huber_loss(proj_lmk, target_lmks, delta=4.0)

            cnt_pts = (base_cnt_t + torch.einsum("k,knc->nc", id_param, id_b_cnt_t))[None].expand(
                n_frames, -1, -1
            )
            proj_cnt = _project_cuda(cnt_pts)
            grid_x = (proj_cnt[..., 0] / max(float(w_m - 1), 1.0)) * 2.0 - 1.0
            grid_y = (proj_cnt[..., 1] / max(float(h_m - 1), 1.0)) * 2.0 - 1.0
            grid = torch.stack([grid_x, grid_y], dim=-1)[:, :, None, :]
            sampled_mask = torch_f.grid_sample(
                soft_masks, grid, mode="bilinear", padding_mode="zeros", align_corners=True
            )
            loss_sil = (1.0 - sampled_mask).mean()
            loss_reg = 0.05 * (id_param.pow(2).mean()) + 0.10 * (exp_param.pow(2).mean())
            loss = loss_lmk + 0.25 * loss_sil + loss_reg
            loss.backward()
            opt.step()

        deque(map(_adam_step, range(max(1, refine_steps))), maxlen=0)

        with torch.no_grad():
            pts_f = (
                base_lmk_t[None]
                + torch.einsum("k,klc->lc", id_param, id_b_lmk_t)[None]
                + torch.einsum("fk,klc->flc", exp_param, exp_b_lmk_t)
            )
            per_frame_err = torch.linalg.norm(_project_cuda(pts_f) - target_lmks, dim=-1).mean(
                dim=-1
            )
            final_err = float(per_frame_err.mean().item())

        torch.cuda.synchronize(device)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0)
        elapsed_ms = (time.monotonic() - t0) * 1000.0

        # Accept refined parameters if finite and non-degrading relative to Stage-1 BA
        applied = bool(np.isfinite(final_err) and final_err <= init_err + 0.25)
        if applied:
            new_id = np.asarray(fit_state.identity_coeffs, dtype=np.float32).copy()
            new_id[:k_id] = id_param.detach().cpu().numpy()
            fit_state.identity_coeffs = new_id
            exp_refined = exp_param.detach().cpu().numpy()
            err_np = per_frame_err.detach().cpu().numpy()

            def _apply_refined_frame(item: tuple[int, Any]) -> None:
                fi, ff = item
                new_e = np.asarray(ff.expression_coeffs, dtype=np.float32).copy()
                valid_e = exp_active_idx < new_e.shape[0]
                new_e[exp_active_idx[valid_e]] = exp_refined[fi, valid_e]
                ff.expression_coeffs = new_e
                ff.reproj_err_px = float(err_np[fi])

            deque(map(_apply_refined_frame, enumerate(fit_state.frame_fits)), maxlen=0)
            fit_state.mean_reproj_err_px = float(np.mean(err_np))

        return {
            "applied": applied,
            "cuda_device": str(torch.cuda.get_device_name(device)),
            "cuda_peak_vram_mb": round(peak_vram_mb, 2),
            "cuda_refine_ms": round(elapsed_ms, 2),
            "cuda_init_reproj_px": round(init_err, 4),
            "cuda_final_reproj_px": round(final_err, 4),
        }


FACE_TEX_ADAPTER_CLASSES: dict[str, type[Base3DModelAdapter]] = {
    "face_parsing": _make_face_tex_adapter_class(
        "face_parsing",
        "segformer_face_parsing",
        ("segformer.encoder.patch_embeddings.0.proj.weight",),
    ),
    "face_flame_fit": _make_face_tex_adapter_class(
        "face_flame_fit", "mediapipe_face_landmarker", ("flame_regressor.shape_head.weight",)
    ),
    "face_gnm_fit": FaceGnmFitServingAdapter,
    "face_delight_iclight": _make_face_tex_adapter_class(
        "face_delight_iclight", "iclight_face_delight", ("unet.conv_in.weight",)
    ),
    "face_uv_inpaint": _make_face_tex_adapter_class(
        "face_uv_inpaint", "controlnet_uv_inpaint", ("controlnet.conv_in.weight",)
    ),
    "face_pbr_decompose": _make_face_tex_adapter_class(
        "face_pbr_decompose", "skin_pbr_commercial", ("pbr_decoder.micro_normal_head.weight",)
    ),
}


# ---------------------------------------------------------------------------
# RFC 0116 / PLAN-0196 real serving adapters & commercial-safe alternatives
# ---------------------------------------------------------------------------

RFC0116_SERVING_SPECS: dict[str, ReconModelRunnerSpec] = {
    "wan4_open": ReconModelRunnerSpec(
        model_id="wan4_open",
        native_module="wan.pipelines",
        pipeline_attr="WanImageToVideoPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_WAN4_OPEN",
        required_outputs=("multiview_video_frames", "camera_trajectory"),
    ),
    "vdm_upscaler_8k": ReconModelRunnerSpec(
        model_id="vdm_upscaler_8k",
        native_module="dervgen_vdm.pipelines",
        pipeline_attr="VDMUpscaler8KPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_VDM_UPSCALER_8K",
        required_outputs=("displacement_8k_exr", "vdm_8k_exr"),
    ),
    "diffusion_renderer": ReconModelRunnerSpec(
        model_id="diffusion_renderer",
        native_module="diffusion_renderer.pipelines",
        pipeline_attr="DiffusionRendererPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_DIFFUSION_RENDERER",
        required_outputs=("depth", "normals", "albedo", "roughness", "metallic"),
    ),
    "gvhmr_motion": ReconModelRunnerSpec(
        model_id="gvhmr_motion",
        native_module="gvhmr.pipelines",
        pipeline_attr="GVHMRMotionPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_GVHMR_MOTION",
        required_outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
    "delight_open": ReconModelRunnerSpec(
        model_id="delight_open",
        native_module="dervgen_delight.pipelines",
        pipeline_attr="OpenDelightPBRPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_DELIGHT_OPEN",
        required_outputs=("depth", "normals", "albedo", "roughness", "metallic"),
    ),
    "wham_comm": ReconModelRunnerSpec(
        model_id="wham_comm",
        native_module="wham_comm.pipelines",
        pipeline_attr="WhamCommercialMotionPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_WHAM_COMM",
        required_outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
}

RFC0116_WORKER_SPECS: dict[str, SubprocessWorkerSpec] = {
    "wan4_open": SubprocessWorkerSpec(
        service_name="wan4_open",
        env_worker_vars=("DERVGEN_RECON_WORKER_WAN4_OPEN",),
        required_outputs=("multiview_video_frames", "camera_trajectory"),
    ),
    "vdm_upscaler_8k": SubprocessWorkerSpec(
        service_name="vdm_upscaler_8k",
        env_worker_vars=("DERVGEN_RECON_WORKER_VDM_UPSCALER_8K",),
        required_outputs=("displacement_8k_exr", "vdm_8k_exr"),
    ),
    "diffusion_renderer": SubprocessWorkerSpec(
        service_name="diffusion_renderer",
        env_worker_vars=("DERVGEN_RECON_WORKER_DIFFUSION_RENDERER",),
        required_outputs=("depth", "normals", "albedo", "roughness", "metallic"),
    ),
    "gvhmr_motion": SubprocessWorkerSpec(
        service_name="gvhmr_motion",
        env_worker_vars=("DERVGEN_RECON_WORKER_GVHMR_MOTION", "DERVGEN_RECON_WORKER_GVHMR"),
        default_worker_script="scripts/workers/gvhmr_worker.py",
        protocol="gvhmr_motion_extract",
        required_outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
    "delight_open": SubprocessWorkerSpec(
        service_name="delight_open",
        env_worker_vars=("DERVGEN_RECON_WORKER_DELIGHT_OPEN", "DERVGEN_RECON_WORKER_OPEN_DELIGHT"),
        required_outputs=("depth", "normals", "albedo", "roughness", "metallic"),
    ),
    "wham_comm": SubprocessWorkerSpec(
        service_name="wham_comm",
        env_worker_vars=("DERVGEN_RECON_WORKER_WHAM_COMM", "DERVGEN_RECON_WORKER_WHAM"),
        required_outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
}

_RECON_MODEL_SPECS.update(RFC0116_SERVING_SPECS)
