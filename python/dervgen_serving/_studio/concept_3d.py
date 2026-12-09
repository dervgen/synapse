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

import gc
import hashlib
import importlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from synapse.models.profiles import FACE_TEX_MODEL_PROFILES

from dervgen_serving._studio.base_3d import (
    STUDIO_RUNTIME_TIERS,
    Base3DModelAdapter,
    _make_studio_adapter_class,
)
from dervgen_serving._studio.dispatch_3d import (
    ReconModelRunnerRegistry,
)
from dervgen_serving._studio.security import (
    _RECON_MODEL_SPECS,
    Real3DRuntimeUnavailableError,
    ReconModelRunnerSpec,
    _reject_untrusted_worker_cmd,
    _select_cuda_device_and_dtype,
)
from dervgen_serving.adapters import (
    AdapterMetadata,
)
from dervgen_serving.schemas import (
    STUDIO_MODEL_PROFILES,
    encode_ndarray,
)


class FluxConceptAdapter(Base3DModelAdapter):
    """2D Text-to-Image Flux Diffusers adapter (NEVER falls through to 3D cylinder mesh fallback)."""

    runtime_tier: str = "production_ready"

    profile = STUDIO_MODEL_PROFILES["flux"]
    meta = AdapterMetadata(
        service_name="flux",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("double_blocks.0.img_attn.qkv.weight", "final_layer.linear.weight")

    def _is_mock_allowed(self, params: dict[str, Any]) -> bool:
        """Server-authoritative mock policy: request params cannot elevate allow_mock=False."""
        if params.get("strict_real_3d") is True or params.get("allow_mock") is False:
            return False
        return (not self._is_strict_real_3d(params)) or self.allow_mock

    def _render_mock_2d_concept(
        self, inputs: dict[str, Any], params: dict[str, Any]
    ) -> dict[str, Any]:
        prompt = str(inputs.get("prompt", params.get("prompt", ""))).strip()
        if not prompt:
            raise ValueError("ERR_INVALID_INPUT: flux adapter requires a non-empty 'prompt' string")
        width = max(16, min(1024, int(params.get("width", 64))))
        height = max(16, min(1024, int(params.get("height", 64))))
        seed = int(params.get("seed", 42))
        digest = hashlib.sha256(f"flux:{seed}:{prompt}".encode()).digest()
        base_rgb = np.frombuffer(digest[:3], dtype=np.uint8).astype(np.float32)
        yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
        xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :, None]
        grad = np.concatenate(
            [xx * np.ones_like(yy), yy * np.ones_like(xx), 0.5 * (xx + yy)],
            axis=-1,
        )
        rgb = np.clip(0.55 * base_rgb.reshape(1, 1, 3) + 0.45 * (grad * 255.0), 0.0, 255.0).astype(
            np.uint8
        )
        return {
            "model_id": self.meta.service_name,
            "license_id": self.profile.license_id,
            "commercial_allowed": self.profile.commercial_allowed,
            "inference_backend": "mock_flux_2d",
            "is_mock": True,
            "real_3d_model": False,
            "image_shape": list(rgb.shape),
            "concept_image": encode_ndarray(rgb),
            "t4_fp32_safe": True,
        }

    def _run_diffusers_flux_pretrained(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        model_dir: Path,
    ) -> dict[str, Any]:
        """Run real 2D Diffusers FluxPipeline (or AutoPipelineForText2Image) from local CAS dir."""
        try:
            torch = importlib.import_module("torch")
            diffusers = importlib.import_module("diffusers")
        except ImportError as exc:
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code}: Diffusers/PyTorch unavailable for "
                f"2D FluxPipeline '{self.meta.service_name}'",
                agent_fix_hint=(
                    "Install torch + diffusers and materialize a FluxPipeline model_index.json "
                    "directory under CAS, or set DERVGEN_RECON_WORKER_FLUX."
                ),
            ) from exc

        prompt = str(inputs.get("prompt", params.get("prompt", ""))).strip()
        if not prompt:
            raise ValueError("ERR_INVALID_INPUT: flux adapter requires a non-empty 'prompt' string")
        device, dtype = _select_cuda_device_and_dtype(torch)
        pipe_cls = getattr(diffusers, "FluxPipeline", None) or getattr(
            diffusers, "AutoPipelineForText2Image", None
        )
        if pipe_cls is None:
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code}: diffusers.FluxPipeline unavailable"
            )
        pipe = pipe_cls.from_pretrained(
            str(model_dir),
            torch_dtype=dtype,
            local_files_only=True,
        )
        if hasattr(pipe, "to"):
            pipe = pipe.to(device)
        try:
            steps = int(params.get("num_inference_steps", 4))
            guidance = float(params.get("guidance_scale", 0.0))
            width = int(params.get("width", 512))
            height = int(params.get("height", 512))
            seed = int(params.get("seed", 42))
            call_kwargs: dict[str, Any] = {
                "prompt": prompt,
                "num_inference_steps": steps,
                "guidance_scale": guidance,
                "width": width,
                "height": height,
            }
            if hasattr(torch, "Generator"):
                call_kwargs["generator"] = torch.Generator(device=device).manual_seed(seed)
            with torch.inference_mode():
                out = pipe(**call_kwargs)
            first_img = out.images[0]
            rgb = np.asarray(
                first_img.convert("RGB") if hasattr(first_img, "convert") else first_img,
                dtype=np.uint8,
            )
            return {
                "model_id": self.meta.service_name,
                "license_id": self.profile.license_id,
                "commercial_allowed": self.profile.commercial_allowed,
                "inference_backend": "diffusers_flux_pretrained",
                "is_mock": False,
                "model_dir": str(model_dir),
                "device": str(device),
                "dtype": str(dtype),
                "image_shape": list(rgb.shape),
                "concept_image": encode_ndarray(rgb),
                "t4_fp32_safe": True,
            }
        finally:
            del pipe
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Dispatch 2D Flux strictly to custom runner, isolated worker, or Diffusers FluxPipeline."""
        _reject_untrusted_worker_cmd(params)
        pretrained_dir = self._find_pretrained_dir()
        if (
            ReconModelRunnerRegistry.get_runner("flux") is not None
            or ReconModelRunnerRegistry.resolve_worker_cmd("flux", params) is not None
        ):
            out = ReconModelRunnerRegistry.run_real_3d("flux", pretrained_dir, inputs, params)
            decorated = self._decorate_real_3d_output(out)
            decorated["is_mock"] = False
            return decorated

        if pretrained_dir is not None and (pretrained_dir / "model_index.json").is_file():
            try:
                return self._run_diffusers_flux_pretrained(inputs, params, pretrained_dir)
            except Real3DRuntimeUnavailableError:
                if self._is_mock_allowed(params):
                    return self._render_mock_2d_concept(inputs, params)
                raise

        if self._is_mock_allowed(params):
            weight_path = self._find_weight_file()
            if weight_path is not None:
                self._load_and_validate_state(weight_path)
            return self._render_mock_2d_concept(inputs, params)

        raise Real3DRuntimeUnavailableError(
            f"{Real3DRuntimeUnavailableError.error_code}: real 2D Diffusers FluxPipeline "
            f"weights/runtime unavailable for '{self.meta.service_name}' (3D mesh fallback is forbidden)",
            agent_fix_hint=(
                "Materialize a Diffusers FluxPipeline directory with model_index.json and weight blobs, "
                "set DERVGEN_RECON_WORKER_FLUX, or pass allow_mock=True in isolated tests."
            ),
        )

    def _infer_torch(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        weight_path: Path | None = None,
    ) -> dict[str, Any]:
        """Never fall through to 3D cylinder projection for 2D Flux concept generation."""
        _reject_untrusted_worker_cmd(params)
        if (
            ReconModelRunnerRegistry.get_runner("flux") is not None
            or ReconModelRunnerRegistry.resolve_worker_cmd("flux", params) is not None
        ):
            out = ReconModelRunnerRegistry.run_real_3d(
                "flux", weight_path.parent if weight_path else None, inputs, params
            )
            decorated = self._decorate_real_3d_output(out)
            decorated["is_mock"] = False
            return decorated
        pretrained_dir = self._find_pretrained_dir()
        if pretrained_dir is not None and (pretrained_dir / "model_index.json").is_file():
            return self._run_diffusers_flux_pretrained(inputs, params, pretrained_dir)
        if self._is_mock_allowed(params):
            resolved = weight_path or self._find_weight_file()
            if resolved is not None:
                self._load_and_validate_state(resolved)
            return self._render_mock_2d_concept(inputs, params)
        raise Real3DRuntimeUnavailableError(
            f"{Real3DRuntimeUnavailableError.error_code}: standalone 3D checkpoint projection is "
            "forbidden for 2D T2I model 'flux'; materialize Diffusers FluxPipeline weights or set "
            "DERVGEN_RECON_WORKER_FLUX."
        )

    def _run_validated_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """Guardrail: never emit a 60-vertex cylinder mesh for 2D Flux."""
        if self._is_mock_allowed(params):
            return self._render_mock_2d_concept(inputs, params)
        raise Real3DRuntimeUnavailableError(
            f"{Real3DRuntimeUnavailableError.error_code}: 3D mesh projection forbidden for 2D model 'flux'"
        )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Return 2D mock concept image only when allow_mock=True; never emit 3D cylinder mesh."""
        if self._is_mock_allowed(params):
            return self._render_mock_2d_concept(inputs, params)
        raise Real3DRuntimeUnavailableError(
            f"{Real3DRuntimeUnavailableError.error_code}: real 2D Diffusers FluxPipeline "
            "weights/runtime unavailable for 'flux' (pass allow_mock=True for isolated 2D mock tests)"
        )


InstantMeshAdapter = _make_studio_adapter_class(
    "instantmesh", ("lrm_generator.transformer.layers.0.attn.weight", "triplane_decoder.weight")
)
TripoSGAdapter = _make_studio_adapter_class(
    "triposg", ("dit.blocks.0.attn.to_q.weight", "vae.decoder.proj_out.weight")
)
Trellis2Adapter = _make_studio_adapter_class(
    "trellis2", ("slat_flow.blocks.0.attn.qkv.weight", "pbr_decoder.head.weight")
)
Hunyuan3DAdapter = _make_studio_adapter_class(
    "hunyuan3d", ("shape_dit.blocks.0.attn.qkv.weight", "paint_unet.conv_out.weight")
)
Dust3rSam2Adapter = _make_studio_adapter_class(
    "dust3r_sam2", ("enc_blocks.0.attn.qkv.weight", "dec_blocks.0.cross_attn.proj.weight")
)
ComposableHumanAdapter = _make_studio_adapter_class(
    "composable_human", ("part_encoder.blocks.0.attn.weight", "garment_head.proj.weight")
)
MvAdapterICLightAdapter = _make_studio_adapter_class(
    "mv_adapter_iclight", ("mv_unet.mid_block.attentions.0.to_q.weight", "iclight.relight.weight")
)

STUDIO_ADAPTER_CLASSES: dict[str, type[Base3DModelAdapter]] = {
    "flux": FluxConceptAdapter,
    "instantmesh": InstantMeshAdapter,
    "triposg": TripoSGAdapter,
    "trellis2": Trellis2Adapter,
    "hunyuan3d": Hunyuan3DAdapter,
    "dust3r_sam2": Dust3rSam2Adapter,
    "composable_human": ComposableHumanAdapter,
    "mv_adapter_iclight": MvAdapterICLightAdapter,
}

# FaceTexRecon-v1 stateless GPU serving routes (SYN-RFC-0072 §6.1 / PR-FT11)
FACE_TEX_SERVING_SPECS: dict[str, ReconModelRunnerSpec] = {
    "face_parsing": ReconModelRunnerSpec(
        model_id="segformer_face_parsing",
        native_module="transformers",
        pipeline_attr="SegformerForSemanticSegmentation",
        env_worker_var="DERVGEN_FACE_WORKER_PARSING",
        required_outputs=("landmarks_2d", "parsing_mask"),
    ),
    "face_flame_fit": ReconModelRunnerSpec(
        model_id="mediapipe_face_landmarker",
        native_module="mediapipe.tasks.python.vision",
        pipeline_attr="FaceLandmarker",
        env_worker_var="DERVGEN_FACE_WORKER_FLAME_FIT",
        required_outputs=("identity_coeffs", "frame_fits"),
    ),
    "face_gnm_fit": ReconModelRunnerSpec(
        model_id="gnm_v3_head",
        native_module="synapse.recon.face_tex.gnm_model",
        pipeline_attr="GnmHeadModel",
        env_worker_var="DERVGEN_FACE_WORKER_GNM_FIT",
        required_outputs=("identity_coeffs", "frame_fits"),
    ),
    "face_delight_iclight": ReconModelRunnerSpec(
        model_id="iclight_face_delight",
        native_module="diffusers",
        pipeline_attr="StableDiffusionPipeline",
        env_worker_var="DERVGEN_FACE_WORKER_DELIGHT",
        required_outputs=("delit_albedo",),
    ),
    "face_uv_inpaint": ReconModelRunnerSpec(
        model_id="controlnet_uv_inpaint",
        native_module="diffusers",
        pipeline_attr="StableDiffusionControlNetInpaintPipeline",
        env_worker_var="DERVGEN_FACE_WORKER_UV_INPAINT",
        required_outputs=("completed_uv_albedo",),
    ),
    "face_pbr_decompose": ReconModelRunnerSpec(
        model_id="skin_pbr_commercial",
        native_module="openskin.pipelines",
        pipeline_attr="SkinPBRDecomposePipeline",
        env_worker_var="DERVGEN_FACE_WORKER_PBR_DECOMPOSE",
        required_outputs=("normal", "micro_normal", "roughness", "specular"),
    ),
}

_RECON_MODEL_SPECS.update(FACE_TEX_SERVING_SPECS)


def _make_face_tex_adapter_class(
    service_name: str,
    profile_id: str,
    required_keys: tuple[str, ...],
) -> type[Base3DModelAdapter]:
    profile = FACE_TEX_MODEL_PROFILES[profile_id]
    meta = AdapterMetadata(
        service_name=service_name,
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=max(1, int(np.ceil(profile.min_vram_gb))),
    )
    return type(
        f"{service_name.title().replace('_', '')}ServingAdapter",
        (Base3DModelAdapter,),
        {
            "meta": meta,
            "profile": profile,
            "commercial_allowed": bool(profile.commercial_allowed),
            "license_id": str(profile.license_id),
            "required_state_dict_keys": required_keys,
            "runtime_tier": STUDIO_RUNTIME_TIERS.get(service_name, "experimental_worker_only"),
        },
    )
