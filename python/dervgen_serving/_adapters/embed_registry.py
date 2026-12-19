"""Service adapters for RFC 0060 / RFC 0093 / RFC 0094 model inference services."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving._adapters.base import (
    _ARCFACE_WEIGHT_EXTENSIONS,
    _WEIGHT_EXTENSIONS,
    AdapterMetadata,
    BaseServingAdapter,
    RunnerCallable,
    ServiceWeightsUnavailableError,
)
from dervgen_serving._adapters.couture import (
    BuddiAdapter,
    CoutureSynthAdapter,
    DeclothAdapter,
    MotionExtractAdapter,
    MultiHmrAdapter,
    MvAdapterTextureAdapter,
)
from dervgen_serving._adapters.rig_motion import (
    GvhmrAdapter,
    HamerAdapter,
    SmirkAdapter,
    UnirigAdapter,
)
from dervgen_serving._adapters.vision import (
    HumanParsingAdapter,
    SAM2Adapter,
    TrellisAdapter,
    WhamAdapter,
)
from dervgen_serving.schemas import (
    decode_ndarray,
    encode_ndarray,
)


class FaceLandmarkBaAdapter(BaseServingAdapter):
    """Commercial-safe MediaPipe 478-landmark + ARKit52 + visibility-weighted BA adapter (RFC 0124)."""

    meta = AdapterMetadata(
        service_name="face_landmark_ba",
        model_repo="google/mediapipe-face-landmarker",
        role="face_landmark",
        min_vram_gb=2,
    )
    license_id = "Apache-2.0"
    requires_torch = False

    @staticmethod
    def _has_mediapipe_face_landmarker() -> bool:
        from dervgen_serving._face_morph_helpers import has_mediapipe_tasks_face_landmarker

        return has_mediapipe_tasks_face_landmarker()

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so MediaPipe Tasks / worker readiness is uniform."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when MediaPipe Tasks FaceLandmarker + .task, worker, runner, or CAS weights exist."""
        from dervgen_serving._face_morph_helpers import find_face_landmarker_task

        if (
            self._has_mediapipe_face_landmarker()
            and find_face_landmarker_task(self.cas_dir) is not None
        ):
            return True
        if os.environ.get("DERVGEN_RECON_WORKER_FACE_LANDMARK_BA", "").strip():
            return True
        return self._base_runtime_ready()

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Enforce sandbox path validation before dispatching to runtime or mock."""
        self.assert_commercial_policy(params)
        self._reject_path_traversal_early(inputs)
        if self._runner is not None:
            return self._runner(inputs, params)
        if self.allow_mock or bool(params.get("allow_mock", False)):
            raw_uri = str(inputs.get("image_uri") or inputs.get("image_path") or "").strip()
            if not self.runtime_ready():
                return self._mark_mock_output(self._infer_synthetic(inputs, params))
            if raw_uri:
                try:
                    self._resolve_safe_image(raw_uri)
                except ValueError:
                    return self._mark_mock_output(self._infer_synthetic(inputs, params))
        return super().infer(inputs, params)

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = params
        from dervgen_serving._adapter_helpers import run_face_landmark_ba_live

        return run_face_landmark_ba_live(self, inputs)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        from dervgen_serving._face_morph_helpers import normalize_arkit52_blendshapes

        return {
            "landmarks_478": [[0.5, 0.5, 0.0]] * 68,
            "landmarks_68": [[0.5, 0.5]] * 68,
            "arkit52_blendshapes": normalize_arkit52_blendshapes({}),
            "license_id": "Apache-2.0",
            "commercial_allowed": True,
            "weights_loaded": False,
            "is_mock": True,
        }


class Dinov2EmbedAdapter(BaseServingAdapter):
    """Commercial-safe DINOv2-B/14 global + spatial patch token embedder (Apache-2.0, RFC 0124)."""

    meta = AdapterMetadata(
        service_name="dinov2_embed",
        model_repo="facebook/dinov2-base",
        role="identity_embed",
        min_vram_gb=3,
    )
    license_id = "Apache-2.0"
    requires_torch = False

    def set_embedding_service(self, svc: Any) -> None:
        """Bind the server's shared ``CatalogEmbeddingService`` to prevent duplicate VRAM residency."""
        self._dinov2_svc = svc

    def _embedding_service(self) -> Any:
        from dervgen_serving.clip_embedding import CatalogEmbeddingService

        svc = getattr(self, "_dinov2_svc", None)
        if svc is None:
            svc = CatalogEmbeddingService(cas_dir=self.cas_dir)
            self._dinov2_svc = svc
        return svc

    def _find_dinov2_weights_source(self) -> Path | None:
        """Locate materialized local DINOv2 ViT-B/14 checkpoint file or HF directory."""
        for env_key in (
            "DERVGEN_DINOV2_WEIGHTS_DIR",
            "SYNAPSE_DINOV2_WEIGHTS_DIR",
            "DERVGEN_DINOV2_WEIGHTS_PATH",
            "DINOV2_VITB14_WEIGHTS_PATH",
        ):
            raw = os.environ.get(env_key, "").strip()
            if not raw:
                continue
            cand = Path(raw).expanduser()
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
            if cand.is_dir():
                if (cand / "config.json").is_file():
                    has_blob = any(
                        p.is_file() and p.stat().st_size > 0
                        for ext in _WEIGHT_EXTENSIONS
                        for p in cand.rglob(f"*{ext}")
                    )
                    if has_blob:
                        return cand
                for ext in _WEIGHT_EXTENSIONS:
                    for wfile in sorted(cand.glob(f"*{ext}")):
                        if wfile.is_file() and wfile.stat().st_size > 0:
                            return wfile

        for subdir_name in ("dinov2_embed", "dinov2_vitb14", "dinov2-base", "dinov2"):
            svc_dir = self.cas_dir / subdir_name
            if not svc_dir.is_dir():
                continue
            if (svc_dir / "config.json").is_file():
                has_blob = any(
                    p.is_file() and p.stat().st_size > 0
                    for ext in _WEIGHT_EXTENSIONS
                    for p in svc_dir.rglob(f"*{ext}")
                )
                if has_blob:
                    return svc_dir
            for ext in _WEIGHT_EXTENSIONS:
                for wfile in sorted(svc_dir.glob(f"*{ext}")):
                    if wfile.is_file() and wfile.stat().st_size > 0:
                        return wfile
        return self._find_weight_file()

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so DINOv2 HF-dir/env weights report ready consistently."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when custom runner or materialized local DINOv2 weights exist."""
        if self._runner is not None:
            return True
        return self._find_dinov2_weights_source() is not None

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Enforce sandbox path validation before dispatching."""
        self.assert_commercial_policy(params)
        self._reject_path_traversal_early(inputs)
        return super().infer(inputs, params)

    def _decode_rgb_image(self, inputs: dict[str, Any]) -> np.ndarray:
        raw_img = inputs.get("image")
        if raw_img is None:
            raw_img = inputs.get("frames")
        if raw_img is not None:
            arr = decode_ndarray(raw_img)
            if arr.ndim == 4:
                arr = arr[0]
            arr_f = np.asarray(arr, dtype=np.float32)
            if float(np.max(arr_f, initial=0.0)) > 1.5:
                arr_f = arr_f / 255.0
            return np.clip(arr_f, 0.0, 1.0)
        image_uri = str(inputs.get("image_uri") or inputs.get("image_path") or "").strip()
        if not image_uri:
            raise ValueError(
                "ERR_UNSAFE_IMAGE_PATH: dinov2_embed requires image_uri/image_path or image."
            )
        safe_path = self._resolve_safe_image(image_uri)
        from PIL import Image

        return np.asarray(Image.open(safe_path).convert("RGB"), dtype=np.float32) / 255.0

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        img_arr = self._decode_rgb_image(inputs)
        source = self._find_dinov2_weights_source()
        if source is None:
            raise ServiceWeightsUnavailableError(
                f"DINOv2 weights for {self.meta.model_repo} not mounted in "
                f"cas_dir='{self.cas_dir}' or SYNAPSE_DINOV2_WEIGHTS_DIR."
            )
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise ServiceWeightsUnavailableError(
                "PyTorch runtime unavailable for dinov2_embed live serving."
            ) from exc

        from synapse.recon.donor_probe_router import (
            MissingWeightsError,
            _extract_cls_features_from_output,
            _load_dinov2_vitb14_model,
            _prepare_dinov2_batch,
        )

        mtime_ns = source.stat().st_mtime_ns
        if (
            isinstance(self._model_handle, tuple)
            and len(self._model_handle) == 4
            and self._model_handle[0] == source
            and self._model_handle[1] == mtime_ns
        ):
            device, vit = self._model_handle[2], self._model_handle[3]
        else:
            try:
                device, vit = _load_dinov2_vitb14_model(torch, source)
            except MissingWeightsError as exc:
                raise ServiceWeightsUnavailableError(
                    str(exc),
                    agent_fix_hint=getattr(exc, "agent_fix_hint", ""),
                ) from exc
            self._model_handle = (source, mtime_ns, device, vit)

        batch = _prepare_dinov2_batch(torch, [img_arr])
        try:
            with torch.no_grad():
                raw_out = vit(batch.to(device))
                feats = _extract_cls_features_from_output(torch, raw_out)
                vec = feats[0].detach().float().cpu().numpy().astype(np.float32)
        except MissingWeightsError as exc:
            raise ServiceWeightsUnavailableError(str(exc)) from exc

        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ServiceWeightsUnavailableError(
                "DINOv2 forward pass emitted degenerate zero/non-finite embedding."
            )
        vec = vec / norm
        out: dict[str, Any] = {
            "embedding_768": vec.tolist(),
            "license_id": "Apache-2.0",
            "commercial_allowed": True,
            "weights_loaded": True,
            "is_mock": False,
            "device": str(device),
            "inference_backend": "dinov2_vitb14_local",
        }
        if bool(params.get("return_patch_tokens", False)) and hasattr(raw_out, "last_hidden_state"):
            patch_tokens = (
                raw_out.last_hidden_state[0, 1:, :]
                .detach()
                .float()
                .cpu()
                .numpy()
                .astype(np.float32)
            )
            out["patch_tokens"] = encode_ndarray(patch_tokens)
        return out

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        vec = np.zeros(768, dtype=np.float32)
        vec[0] = 1.0
        return {
            "embedding_768": vec.tolist(),
            "license_id": "Apache-2.0",
            "commercial_allowed": True,
            "weights_loaded": False,
            "is_mock": True,
        }


class ArcfaceR100Adapter(BaseServingAdapter):
    """Research-Eval ONLY ArcFace-R100 identity embedder (InsightFace-NonCommercial, RFC 0124)."""

    meta = AdapterMetadata(
        service_name="arcface_r100",
        model_repo="insightface/buffalo_l",
        role="identity_embed",
        min_vram_gb=2,
    )
    commercial_allowed = False
    license_id = "InsightFace-NonCommercial"
    commercial_safe_alternative = "dinov2_embed"
    enforce_commercial_firewall = True
    requires_torch = False

    def _find_arcface_weights(self) -> Path | None:
        """Locate materialized local ArcFace-R100 checkpoint (.onnx/.pt/.pth/.safetensors)."""
        for env_key in ("SYNAPSE_ARCFACE_WEIGHTS_PATH", "SYNAPSE_ARCFACE_WEIGHTS_DIR"):
            raw = os.environ.get(env_key, "").strip()
            if not raw:
                continue
            cand = Path(raw).expanduser()
            if cand.is_file() and cand.stat().st_size > 0:
                return cand
            if cand.is_dir():
                for ext in _ARCFACE_WEIGHT_EXTENSIONS:
                    for wfile in sorted(cand.rglob(f"*{ext}")):
                        if wfile.is_file() and wfile.stat().st_size > 0:
                            return wfile

        for subdir_name in ("arcface_r100", "buffalo_l"):
            svc_dir = self.cas_dir / subdir_name
            if not svc_dir.is_dir():
                continue
            for ext in _ARCFACE_WEIGHT_EXTENSIONS:
                for wfile in sorted(svc_dir.rglob(f"*{ext}")):
                    if (
                        wfile.is_file()
                        and not wfile.name.startswith(".")
                        and wfile.stat().st_size > 0
                    ):
                        return wfile
        return self._find_weight_file()

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so ArcFace ONNX/env weights report ready consistently."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when custom runner or materialized local ArcFace weights exist."""
        if self._runner is not None:
            return True
        return self._find_arcface_weights() is not None

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Enforce commercial policy FIRST, then path sandbox, then runtime/mock dispatch."""
        self.assert_commercial_policy(params)
        self._reject_path_traversal_early(inputs)
        return super().infer(inputs, params)

    def _decode_arcface_input_nchw(self, inputs: dict[str, Any]) -> np.ndarray:
        raw_img = inputs.get("image")
        if raw_img is None:
            raw_img = inputs.get("frames")
        if raw_img is not None:
            arr = decode_ndarray(raw_img)
            if arr.ndim == 4:
                arr = arr[0]
            img_u8 = (
                np.clip(arr * 255.0, 0, 255).astype(np.uint8)
                if np.issubdtype(arr.dtype, np.floating) and float(np.max(arr, initial=0.0)) <= 1.5
                else np.clip(arr, 0, 255).astype(np.uint8)
            )
            from PIL import Image

            pil_img = Image.fromarray(img_u8).convert("RGB").resize((112, 112))
        else:
            image_uri = str(inputs.get("image_uri") or inputs.get("image_path") or "").strip()
            if not image_uri:
                raise ValueError(
                    "ERR_UNSAFE_IMAGE_PATH: arcface_r100 requires image_uri/image_path or image."
                )
            safe_path = self._resolve_safe_image(image_uri)
            from PIL import Image

            pil_img = Image.open(safe_path).convert("RGB").resize((112, 112))
        rgb = np.asarray(pil_img, dtype=np.float32)
        norm = (rgb - 127.5) / 127.5
        nchw = np.transpose(norm, (2, 0, 1))[None, ...]
        return np.ascontiguousarray(nchw, dtype=np.float32)

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        self.assert_commercial_policy(params)
        nchw = self._decode_arcface_input_nchw(inputs)
        weight_path = self._find_arcface_weights()
        if weight_path is None:
            raise ServiceWeightsUnavailableError(
                "arcface_r100 weights not mounted in research-only CAS / SYNAPSE_ARCFACE_WEIGHTS_PATH."
            )

        vec: np.ndarray | None = None
        backend_name = ""
        if weight_path.suffix.lower() == ".onnx":
            try:
                ort = importlib.import_module("onnxruntime")
            except ImportError as exc:
                raise ServiceWeightsUnavailableError(
                    "onnxruntime package not installed for arcface_r100 ONNX inference."
                ) from exc
            avail = list(ort.get_available_providers())
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if "CUDAExecutionProvider" in avail
                else ["CPUExecutionProvider"]
            )
            mtime_ns = weight_path.stat().st_mtime_ns
            if (
                isinstance(self._model_handle, tuple)
                and len(self._model_handle) == 4
                and self._model_handle[0] == "arcface_onnx"
                and self._model_handle[1] == weight_path
                and self._model_handle[2] == mtime_ns
            ):
                session = self._model_handle[3]
            else:
                session = ort.InferenceSession(str(weight_path), providers=providers)
                self._model_handle = ("arcface_onnx", weight_path, mtime_ns, session)
            inp_name = session.get_inputs()[0].name
            outputs = session.run(None, {inp_name: nchw})
            vec = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
            backend_name = "arcface_r100_onnx"
        else:
            try:
                torch = importlib.import_module("torch")
            except ImportError as exc:
                raise ServiceWeightsUnavailableError(
                    "PyTorch runtime unavailable for arcface_r100 checkpoint inference."
                ) from exc
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            mtime_ns = weight_path.stat().st_mtime_ns
            if (
                isinstance(self._model_handle, tuple)
                and len(self._model_handle) == 5
                and self._model_handle[0] == "arcface_torch"
                and self._model_handle[1] == weight_path
                and self._model_handle[2] == mtime_ns
            ):
                device, model = self._model_handle[3], self._model_handle[4]
            else:
                try:
                    model = torch.jit.load(str(weight_path), map_location=device)
                    model.eval()
                except Exception as exc:
                    raise ServiceWeightsUnavailableError(
                        f"Failed to load ArcFace-R100 TorchScript model '{weight_path}': {exc}",
                        agent_fix_hint="Provide a valid InsightFace ONNX (.onnx) or TorchScript (.pt) ArcFace-R100 model.",
                    ) from exc
                self._model_handle = ("arcface_torch", weight_path, mtime_ns, device, model)
            with torch.no_grad():
                t_in = torch.from_numpy(nchw).to(device=device, dtype=torch.float32)
                raw_emb = model(t_in)
                vec = raw_emb.detach().float().cpu().numpy().reshape(-1).astype(np.float32)
            backend_name = "arcface_r100_torchscript"

        if vec is None or vec.shape[0] != 512:
            raise ServiceWeightsUnavailableError(
                f"ArcFace-R100 returned invalid embedding shape {None if vec is None else vec.shape}; expected (512,)."
            )
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm <= 1e-12:
            raise ServiceWeightsUnavailableError(
                "ArcFace-R100 forward pass emitted degenerate zero/non-finite embedding."
            )
        vec = vec / norm
        return {
            "embedding_512": vec.tolist(),
            "license_id": "InsightFace-NonCommercial",
            "commercial_allowed": False,
            "weights_loaded": True,
            "is_mock": False,
            "inference_backend": backend_name,
        }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = inputs
        self.assert_commercial_policy(params)
        vec = np.zeros(512, dtype=np.float32)
        vec[0] = 1.0
        return {
            "embedding_512": vec.tolist(),
            "license_id": "InsightFace-NonCommercial",
            "commercial_allowed": False,
            "weights_loaded": False,
            "is_mock": True,
        }


class ClipEmbedAdapter(BaseServingAdapter):
    """Commercial-safe OpenAI CLIP ViT-B/32 512-D text/image embedding adapter (RFC 0128)."""

    meta = AdapterMetadata(
        service_name="clip_embed",
        model_repo="openai/clip-vit-base-patch32",
        role="embedding",
        min_vram_gb=2,
    )
    license_id = "MIT"
    commercial_allowed = True
    requires_torch = False

    def set_embedding_service(self, svc: Any) -> None:
        """Bind the server's shared ``CatalogEmbeddingService`` to prevent duplicate VRAM residency."""
        self._clip_svc = svc

    def _service(self) -> Any:
        from dervgen_serving.clip_embedding import CatalogEmbeddingService

        svc = getattr(self, "_clip_svc", None)
        if svc is None:
            svc = CatalogEmbeddingService(cas_dir=self.cas_dir)
            self._clip_svc = svc
        return svc

    def weights_ready(self) -> bool:
        """Delegate to CatalogEmbeddingService CLIP weight inspection."""
        if self._runner is not None:
            return True
        from dervgen_serving.clip_embedding import (
            EmbeddingWeightsUnavailableError,
            _resolve_model_dir_and_manifest,
        )

        try:
            _resolve_model_dir_and_manifest(
                self.cas_dir,
                env_keys=("DERVGEN_CLIP_WEIGHTS_DIR", "SYNAPSE_CLIP_WEIGHTS_DIR"),
                subdirs=("clip_vit_b32", "clip-vit-b-32", "clip-vit-base-patch32", "clip"),
                model_label="CLIP ViT-B/32",
            )
            return True
        except EmbeddingWeightsUnavailableError:
            return False

    def runtime_ready(self) -> bool:
        """Ready when custom runner or verified CLIP weights + runtime are available."""
        if self._runner is not None:
            return True
        return self.weights_ready()

    def release_model_handle(self) -> None:
        svc = getattr(self, "_clip_svc", None)
        if svc is not None:
            svc.evict_runtime("clip_embed")
        self._model_handle = None

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = params
        from dervgen_serving.clip_embedding import (
            EmbeddingWeightsUnavailableError,
            collect_image_payloads,
        )

        svc = self._service()
        try:
            if "text" in inputs and inputs["text"] is not None:
                res = svc.encode_text(str(inputs["text"]))
            else:
                raw_imgs = collect_image_payloads(inputs)
                res = svc.encode_images_clip(raw_imgs)
        except EmbeddingWeightsUnavailableError as exc:
            raise ServiceWeightsUnavailableError(
                str(exc), agent_fix_hint=exc.agent_fix_hint
            ) from exc
        return {
            **res,
            "license_id": self.license_id,
            "commercial_allowed": True,
            "weights_loaded": True,
            "is_mock": False,
        }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        vec = np.zeros(512, dtype=np.float32)
        vec[0] = 1.0
        return {
            "model": "clip-vit-base-patch32",
            "dim": 512,
            "embedding": vec.tolist(),
            "license_id": self.license_id,
            "commercial_allowed": True,
            "weights_loaded": False,
            "is_mock": True,
        }


_ADAPTER_CLASSES: dict[str, type[BaseServingAdapter]] = {
    "sam2": SAM2Adapter,
    "human_parsing": HumanParsingAdapter,
    "trellis": TrellisAdapter,
    "wham": WhamAdapter,
    "unirig": UnirigAdapter,
    "gvhmr": GvhmrAdapter,
    "hamer": HamerAdapter,
    "smirk": SmirkAdapter,
    "multi_hmr": MultiHmrAdapter,
    "buddi": BuddiAdapter,
    "mv_adapter": MvAdapterTextureAdapter,
    "decloth": DeclothAdapter,
    "couture_synth": CoutureSynthAdapter,
    "motion_extract": MotionExtractAdapter,
    "face_landmark_ba": FaceLandmarkBaAdapter,
    "clip_embed": ClipEmbedAdapter,
    "dinov2_embed": Dinov2EmbedAdapter,
    "arcface_r100": ArcfaceR100Adapter,
}


def _ensure_studio_adapters_registered() -> None:
    if (
        "trellis2" in _ADAPTER_CLASSES
        and "face_parsing" in _ADAPTER_CLASSES
        and "face_morph_edit" in _ADAPTER_CLASSES
        and "nonverbal_audio_synth" in _ADAPTER_CLASSES
        and "audio_to_viseme" in _ADAPTER_CLASSES
        and "fauna_pose_recon" in _ADAPTER_CLASSES
        and "compositional_scene_recon" in _ADAPTER_CLASSES
    ):
        return
    from dervgen_serving._adapters.audio_physio import NonverbalAudioSynthAdapter
    from dervgen_serving._adapters.rfc0145_realism import (
        AudioToVisemeAdapter,
        CompositionalSceneReconAdapter,
        FaunaPoseReconAdapter,
    )
    from dervgen_serving.face_morph_edit import FaceMorphEditAdapter
    from dervgen_serving.studio_adapters import (
        FACE_TEX_ADAPTER_CLASSES,
        STUDIO_ADAPTER_CLASSES,
    )

    _ADAPTER_CLASSES.update(STUDIO_ADAPTER_CLASSES)
    _ADAPTER_CLASSES.update(FACE_TEX_ADAPTER_CLASSES)
    _ADAPTER_CLASSES["face_morph_edit"] = FaceMorphEditAdapter
    _ADAPTER_CLASSES["nonverbal_audio_synth"] = NonverbalAudioSynthAdapter
    _ADAPTER_CLASSES["audio_to_viseme"] = AudioToVisemeAdapter
    _ADAPTER_CLASSES["fauna_pose_recon"] = FaunaPoseReconAdapter
    _ADAPTER_CLASSES["compositional_scene_recon"] = CompositionalSceneReconAdapter


def get_adapter(
    service: str,
    *,
    cas_dir: Path | None = None,
    cas_sha256: str = "",
    allow_mock: bool = False,
    allow_non_commercial: bool = False,
    allow_synthetic_reference: bool = False,
    strict_real_3d: bool | None = None,
    runner: RunnerCallable | None = None,
) -> BaseServingAdapter:
    """Instantiate a registered service adapter by normalized name."""
    _ensure_studio_adapters_registered()
    key = service.strip().lower()
    cls = _ADAPTER_CLASSES.get(key)
    if cls is None:
        supported = ", ".join(sorted(_ADAPTER_CLASSES))
        raise KeyError(f"Unknown serving service {service!r}; supported: {supported}")
    from dervgen_serving._studio.base_3d import Base3DModelAdapter

    if issubclass(cls, Base3DModelAdapter):
        return cls(
            cas_dir=cas_dir,
            cas_sha256=cas_sha256,
            allow_mock=allow_mock,
            allow_non_commercial=allow_non_commercial,
            strict_real_3d=strict_real_3d,
            runner=runner,
        )
    if issubclass(cls, TrellisAdapter):
        return cls(
            cas_dir=cas_dir,
            cas_sha256=cas_sha256,
            allow_mock=allow_mock,
            allow_non_commercial=allow_non_commercial,
            allow_synthetic_reference=allow_synthetic_reference,
            strict_real_3d=strict_real_3d,
            runner=runner,
        )
    return cls(
        cas_dir=cas_dir,
        cas_sha256=cas_sha256,
        allow_mock=allow_mock,
        allow_non_commercial=allow_non_commercial,
        allow_synthetic_reference=allow_synthetic_reference,
        runner=runner,
    )


def build_default_adapters(
    *,
    service: str = "",
    cas_dir: Path | None = None,
    allow_mock: bool = False,
    allow_non_commercial: bool = False,
    allow_synthetic_reference: bool = False,
    strict_real_3d: bool | None = None,
) -> dict[str, BaseServingAdapter]:
    """Instantiate either a single selected adapter or all registered adapters."""
    _ensure_studio_adapters_registered()
    if service.strip():
        key = service.strip().lower()
        return {
            key: get_adapter(
                key,
                cas_dir=cas_dir,
                allow_mock=allow_mock,
                allow_non_commercial=allow_non_commercial,
                allow_synthetic_reference=allow_synthetic_reference,
                strict_real_3d=strict_real_3d,
            )
        }
    return {
        name: get_adapter(
            name,
            cas_dir=cas_dir,
            allow_mock=allow_mock,
            allow_non_commercial=allow_non_commercial,
            allow_synthetic_reference=allow_synthetic_reference,
            strict_real_3d=strict_real_3d,
        )
        for name in _ADAPTER_CLASSES
    }
