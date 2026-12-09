"""Service adapters for RFC 0060 / RFC 0093 / RFC 0094 model inference services."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import shlex
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from synapse.recon.geometry.fauna_priors import (
    canonicalize_fauna_archetype,
    resolve_fauna_open_surface_policy,
    resolve_fauna_topology_guide,
)

from dervgen_serving.cas import resolve_cas_blob, resolve_cas_dir
from dervgen_serving.neural_models import (
    build_adapter_module,
    export_reference_checkpoint,
    validate_strict_state_dict,
)
from dervgen_serving.schemas import (
    ARKIT52_NAMES,
    WEARABLE_PART_LABELS,
    decode_ndarray,
    encode_ndarray,
)

_WEIGHT_EXTENSIONS: tuple[str, ...] = (".safetensors", ".pt", ".pth", ".bin")
_COUTURE_WEIGHT_EXTENSIONS: tuple[str, ...] = (".safetensors", ".pt", ".pth", ".onnx", ".bin")
_ARCFACE_WEIGHT_EXTENSIONS: tuple[str, ...] = (".onnx", ".pt", ".pth", ".safetensors", ".bin")


class ServiceWeightsUnavailableError(RuntimeError):
    """Raised when real model weights/CAS artifacts are unavailable and mock mode is off."""

    exit_code: int = 30
    error_code: str = "ERR_MODEL_WEIGHTS_INVALID"

    def __init__(self, message: str, *, agent_fix_hint: str = "") -> None:
        super().__init__(message)
        self.agent_fix_hint = agent_fix_hint


RunnerCallable = Callable[[dict[str, Any], dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class AdapterMetadata:
    """Descriptor metadata aligned with Foundary serving recipes."""

    service_name: str
    model_repo: str
    role: str
    min_vram_gb: int


def _decode_frames_input(inputs: dict[str, Any]) -> np.ndarray:
    """Extract normalized ``(T, H, W, C)`` array from frame inputs."""
    raw = inputs.get("frames")
    if raw is None:
        raw = inputs.get("keyframes")
    if raw is None:
        raw = inputs.get("images")
    if raw is None and "frame_shape" in inputs:
        shape = tuple(int(d) for d in inputs["frame_shape"])
        return np.zeros(shape, dtype=np.uint8)
    if raw is None:
        return np.zeros((2, 64, 64, 3), dtype=np.uint8)
    arr = decode_ndarray(raw)
    if arr.ndim == 3:
        arr = arr[None, ...]
    return arr


def _frames_to_nchw_tensor(torch_mod: Any, frames: np.ndarray, device: Any) -> Any:
    """Convert ``(T, H, W, C)`` numpy frames to float32 ``(T, 3, H, W)`` in ``[0, 1]``."""
    arr = np.asarray(frames, dtype=np.float32)
    if arr.max(initial=0.0) > 1.5:
        arr = arr / 255.0
    if arr.ndim == 3:
        arr = arr[None, ...]
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    elif arr.shape[-1] > 3:
        arr = arr[..., :3]
    elif arr.shape[-1] == 2:
        arr = np.concatenate([arr, arr[..., :1]], axis=-1)
    nchw = np.ascontiguousarray(np.transpose(arr, (0, 3, 1, 2)))
    return torch_mod.from_numpy(nchw).to(device=device, dtype=torch_mod.float32)


def _build_body_parsing_grid(h: int, w: int) -> np.ndarray:
    """Build deterministic 15-class humanoid apparel layout priors (synthetic test mode only)."""
    y_rel = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_rel = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
    body_col = np.abs(x_rel) <= 0.35

    seg = np.zeros((h, w), dtype=np.uint8)
    seg[(y_rel < 0.12) & body_col] = 2  # hair_scalp
    seg[(y_rel >= 0.12) & (y_rel < 0.22) & body_col] = 1  # body_skin
    seg[(y_rel >= 0.22) & (y_rel < 0.55) & body_col] = 5  # apparel_mid
    seg[(y_rel >= 0.55) & (y_rel < 0.85) & body_col] = 7  # hosiery
    seg[(y_rel >= 0.85) & body_col] = 8  # footwear
    return seg


def _unit_sphere_template(
    n_lat: int = 12, n_lon: int = 16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate canonical closed humanoid proxy sphere vertices, UVs, and triangle faces."""
    theta = np.linspace(0.05, np.pi - 0.05, n_lat)
    phi = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    x = (0.35 * np.sin(tt) * np.cos(pp)).reshape(-1)
    y = (0.85 * np.cos(tt) + 0.9).reshape(-1)
    z = (0.35 * np.sin(tt) * np.sin(pp)).reshape(-1)
    vertices = np.stack([x, y, z], axis=1).astype(np.float32)
    uvs = np.stack([(pp / (2.0 * np.pi)).reshape(-1), (tt / np.pi).reshape(-1)], axis=1).astype(
        np.float32
    )
    idx_grid = np.arange(n_lat * n_lon, dtype=np.int32).reshape(n_lat, n_lon)
    r0 = idx_grid[:-1, :]
    r1 = idx_grid[1:, :]
    tri1 = np.stack([r0, r1, np.roll(r0, -1, axis=1)], axis=-1).reshape(-1, 3)
    tri2 = np.stack([np.roll(r0, -1, axis=1), r1, np.roll(r1, -1, axis=1)], axis=-1).reshape(-1, 3)
    faces = np.concatenate([tri1, tri2], axis=0).astype(np.int32)
    return vertices, faces, uvs


ADAPTER_RUNTIME_TIERS: dict[str, str] = {
    "sam2": "production_ready",
    "face_landmark_ba": "production_ready",
    "dinov2_embed": "production_ready",
    "arcface_r100": "production_ready",
    "trellis": "experimental_worker_only",
    "gvhmr": "experimental_worker_only",
    "couture_synth": "experimental_worker_only",
    "motion_extract": "experimental_worker_only",
    "human_parsing": "synthetic_harness",
    "wham": "synthetic_harness",
    "unirig": "synthetic_harness",
    "hamer": "synthetic_harness",
    "smirk": "synthetic_harness",
    "multi_hmr": "synthetic_harness",
    "buddi": "synthetic_harness",
    "mv_adapter": "synthetic_harness",
    "decloth": "synthetic_harness",
}


class BaseServingAdapter(ABC):
    """Base adapter managing CAS resolution, commercial policy, and fail-closed runtime guards."""

    meta: AdapterMetadata
    commercial_allowed: bool = True
    license_id: str = "Apache-2.0"
    enforce_commercial_firewall: bool = False
    commercial_safe_alternative: str = ""
    requires_torch: bool = True
    runtime_tier: str = "production_ready"

    def release_model_handle(self) -> None:
        """Release resident GPU/CPU weight handle when evicted from VRAMBudgetManager."""
        self._model_handle = None

    def __init__(
        self,
        *,
        cas_dir: Path | None = None,
        cas_sha256: str = "",
        allow_mock: bool = False,
        allow_non_commercial: bool = False,
        allow_synthetic_reference: bool = False,
        runner: RunnerCallable | None = None,
    ) -> None:
        self.cas_dir = resolve_cas_dir(cas_dir)
        self.cas_sha256 = cas_sha256.strip()
        self.allow_mock = allow_mock or os.environ.get("DERVGEN_SERVING_ALLOW_MOCK", "") == "1"
        self.allow_non_commercial = bool(allow_non_commercial)
        self.allow_synthetic_reference = (
            allow_synthetic_reference
            or os.environ.get("DERVGEN_SERVING_ALLOW_SYNTHETIC_REFERENCE", "") == "1"
        )
        self._runner = runner
        self._model_handle: Any = None
        if (
            self.meta.service_name in ADAPTER_RUNTIME_TIERS
            and type(self).runtime_tier == "production_ready"
        ):
            self.runtime_tier = ADAPTER_RUNTIME_TIERS[self.meta.service_name]
        if not self.commercial_allowed:
            self.enforce_commercial_firewall = True

    def assert_commercial_policy(self, params: dict[str, Any] | None = None) -> None:
        """Enforce commercial licensing firewall for adapters marked ``commercial_allowed=False``."""
        if self.commercial_allowed:
            return
        req_params = params or {}
        if (
            bool(req_params.get("allow_non_commercial", False))
            or req_params.get("commercial_only") is False
            or self.allow_non_commercial
        ):
            return
        if req_params.get("commercial_only") is True or self.enforce_commercial_firewall:
            from dervgen_serving.studio_adapters import CommercialLicenseViolationError

            alt = self.commercial_safe_alternative or "trellis2"
            prefix = "NEG-FT01: " if self.meta.service_name == "arcface_r100" else ""
            raise CommercialLicenseViolationError(
                f"{prefix}{CommercialLicenseViolationError.error_code}: non-commercial model "
                f"'{self.meta.service_name}' (license={self.license_id}, "
                "commercial_allowed=False) is blocked by commercial licensing firewall.",
                agent_fix_hint=(
                    f"Use commercial-safe alternative '{alt}', or explicitly pass "
                    "allow_non_commercial=True / --no-commercial-only for internal research runs."
                ),
                details={
                    "model_id": self.meta.service_name,
                    "license_id": self.license_id,
                    "commercial_allowed": False,
                    "commercial_alternative": alt,
                },
            )

    def _synthetic_reference_allowed(self, params: dict[str, Any] | None = None) -> bool:
        """Return True iff server-authoritative mock or synthetic-reference execution is permitted.

        Per-request ``params`` may tighten (e.g. ``allow_mock=False``) but can NEVER elevate
        a server-side ``allow_mock=False`` / ``allow_synthetic_reference=False`` adapter.
        """
        req_params = params or {}
        if req_params.get("allow_synthetic_reference") is False:
            return False
        if req_params.get("allow_mock") is False and not self.allow_synthetic_reference:
            return False
        return bool(self.allow_mock or self.allow_synthetic_reference)

    def _mark_mock_output(
        self,
        payload: dict[str, Any],
        *,
        synthetic_reference: bool = False,
    ) -> dict[str, Any]:
        """Tag mock or synthetic-reference payloads so they can never impersonate real inference."""
        tagged = dict(payload)
        tagged["is_mock"] = True
        if synthetic_reference:
            tagged["synthetic_reference"] = True
            tagged.setdefault("inference_backend", "synthetic_reference_net")
        return tagged

    def _allowed_image_roots(self) -> tuple[Path, ...]:
        """Return authorized sandbox root directories for local image_uri/image_path reads."""
        roots: list[Path] = [self.cas_dir]
        extra_root_raw = os.environ.get("DERVGEN_SERVING_INPUT_ROOT", "").strip()
        if extra_root_raw:
            roots.append(Path(extra_root_raw))
        extra_multi = os.environ.get("DERVGEN_SERVING_ALLOWED_IMAGE_ROOTS", "").strip()
        if extra_multi:
            for item in extra_multi.split(os.pathsep):
                cleaned = item.strip()
                if cleaned:
                    roots.append(Path(cleaned))
        return tuple(roots)

    @staticmethod
    def _strip_file_uri(raw_uri: str) -> str:
        raw = str(raw_uri).strip()
        if raw.lower().startswith("file://"):
            return raw[7:]
        return raw

    def _resolve_safe_image(self, raw_uri: str) -> Path:
        """Validate ``raw_uri`` against serving sandbox roots via ``_resolve_safe_image_path``."""
        from dervgen_serving.studio_adapters import _resolve_safe_image_path

        cleaned = self._strip_file_uri(raw_uri)
        return _resolve_safe_image_path(cleaned, self._allowed_image_roots())

    def _reject_path_traversal_early(self, inputs: dict[str, Any]) -> None:
        """Reject obvious path traversal / out-of-root absolute image paths with HTTP 400."""
        raw_uri = str(inputs.get("image_uri") or inputs.get("image_path") or "").strip()
        if not raw_uri:
            return
        cleaned = self._strip_file_uri(raw_uri)
        if "\x00" in cleaned or ".." in Path(cleaned).parts:
            self._resolve_safe_image(raw_uri)
            return
        p = Path(cleaned)
        if p.is_absolute():
            resolved = p.expanduser().resolve()
            allowed = tuple(r.expanduser().resolve() for r in self._allowed_image_roots())
            if not any(resolved.is_relative_to(root) for root in allowed):
                self._resolve_safe_image(raw_uri)

    def _find_weight_file(self) -> Path | None:
        """Locate materialized CAS blob or service weight checkpoint file."""
        if self.cas_sha256:
            return resolve_cas_blob(self.cas_dir, self.cas_sha256, verify_digest=True)
        svc_dir = self.cas_dir / self.meta.service_name
        if not svc_dir.is_dir():
            return None
        files = sorted(p for p in svc_dir.iterdir() if p.is_file() and not p.name.startswith("."))
        for ext in _WEIGHT_EXTENSIONS:
            for cand in files:
                if cand.suffix.lower() == ext:
                    return cand
        return None

    def _base_runtime_ready(self) -> bool:
        """Base runtime check (custom runner, native registry runner, or materialized CAS file)."""
        if self._runner is not None:
            return True
        from dervgen_serving.studio_adapters import ReconModelRunnerRegistry

        svc_dir = self.cas_dir / self.meta.service_name
        model_dir = svc_dir if svc_dir.is_dir() else None
        if ReconModelRunnerRegistry.is_native_runtime_available(
            self.meta.service_name,
            model_dir=model_dir,
        ):
            return True
        return self._find_weight_file() is not None

    def weights_ready(self) -> bool:
        """Check whether CAS blob or local HF weight cache is materialized."""
        if self._runner is not None:
            return True
        return self._find_weight_file() is not None

    def runtime_ready(self) -> bool:
        """Check whether an executable runtime (runner, native worker, or weights) is ready."""
        if self._base_runtime_ready():
            return True
        return self.weights_ready()

    def _load_torch_weights(self, torch_mod: Any) -> tuple[Any, dict[str, Any]]:
        """Load materialized PyTorch/Safetensors weights onto active CUDA/CPU device."""
        weight_path = self._find_weight_file()
        if weight_path is None:
            raise ServiceWeightsUnavailableError(
                f"Weights unavailable for serving service '{self.meta.service_name}' "
                f"(model_repo={self.meta.model_repo}, cas_dir={self.cas_dir}).",
                agent_fix_hint=(
                    "Materialize .pt/.safetensors weights under /var/lib/foundry/cas/"
                    f"{self.meta.service_name} or pass --allow-mock in isolated test harnesses."
                ),
            )
        device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")
        try:
            if weight_path.suffix.lower() == ".safetensors":
                st_torch = importlib.import_module("safetensors.torch")
                raw_state = st_torch.load_file(str(weight_path), device=str(device))
            else:
                raw_state = torch_mod.load(str(weight_path), map_location=device, weights_only=True)
        except Exception as exc:
            raise ServiceWeightsUnavailableError(
                f"Failed to deserialize CAS weights '{weight_path}' for "
                f"'{self.meta.service_name}': {exc}",
                agent_fix_hint="Verify checkpoint integrity (SHA-256) and PyTorch compatibility.",
            ) from exc

        if isinstance(raw_state, dict):
            if "state_dict" in raw_state and isinstance(raw_state["state_dict"], dict):
                state = dict(raw_state["state_dict"])
            else:
                state = dict(raw_state)
        elif hasattr(raw_state, "state_dict"):
            state = dict(raw_state.state_dict())
        else:
            raise ServiceWeightsUnavailableError(
                f"Unsupported checkpoint payload type {type(raw_state).__name__} in '{weight_path}'.",
                agent_fix_hint="Export state dict mapping tensor names to torch.Tensor values.",
            )
        if not state:
            raise ServiceWeightsUnavailableError(
                f"Empty weight state dict in '{weight_path}' for '{self.meta.service_name}'.",
                agent_fix_hint="Provide non-empty model state dictionary in CAS weights.",
            )
        moved: dict[str, Any] = {}
        for k, v in state.items():
            if hasattr(v, "to"):
                moved[str(k)] = v.to(device=device)
            else:
                moved[str(k)] = v
        return device, moved

    def _load_strict_model(
        self,
        torch_mod: Any,
        *,
        params: dict[str, Any] | None = None,
    ) -> tuple[Any, Any]:
        """Load synthetic test-harness ``torch.nn.Module`` checkpoint ONLY when explicitly opted in.

        In production default mode (``allow_mock=False``, ``allow_synthetic_reference=False``),
        strictly fails closed with :class:`ServiceWeightsUnavailableError` (HTTP 503) and NEVER
        instantiates ``dervgen_serving.neural_models.build_adapter_module()`` (NEG-M88-03).
        """
        if not self._synthetic_reference_allowed(params):
            raise ServiceWeightsUnavailableError(
                f"{ServiceWeightsUnavailableError.error_code}: real upstream runtime unavailable "
                f"for '{self.meta.service_name}' (model_repo={self.meta.model_repo}); "
                "synthetic reference network (dervgen_serving.neural_models) is forbidden when "
                "allow_mock=False (NEG-M88-03).",
                agent_fix_hint=(
                    f"Install the real upstream runtime for '{self.meta.service_name}', configure "
                    "an isolated worker / ReconModelRunnerRegistry runner, or explicitly pass "
                    "allow_mock=True / allow_synthetic_reference=True in isolated test harnesses."
                ),
            )
        weight_path = self._find_weight_file()
        if weight_path is None:
            raise ServiceWeightsUnavailableError(
                f"Weights unavailable for serving service '{self.meta.service_name}' "
                f"(model_repo={self.meta.model_repo}, cas_dir={self.cas_dir}).",
                agent_fix_hint=(
                    "Materialize real PyTorch nn.Module state_dict under "
                    f"{self.cas_dir / self.meta.service_name}/model.pt."
                ),
            )
        mtime_ns = weight_path.stat().st_mtime_ns
        if (
            isinstance(self._model_handle, tuple)
            and len(self._model_handle) == 4
            and self._model_handle[0] == weight_path
            and self._model_handle[1] == mtime_ns
        ):
            return self._model_handle[2], self._model_handle[3]

        device, state = self._load_torch_weights(torch_mod)
        val_errors = validate_strict_state_dict(state, self.meta.service_name)
        if val_errors:
            raise ServiceWeightsUnavailableError(
                f"ERR_MODEL_WEIGHTS_INVALID: checkpoint '{weight_path}' rejected for "
                f"'{self.meta.service_name}': {'; '.join(val_errors)}",
                agent_fix_hint=(
                    "Scalar-stub, NaN/Inf, and all-zero checkpoints are forbidden (NEG-136-01). "
                    "Provide a full architecture state_dict matching build_adapter_module()."
                ),
            )
        model = build_adapter_module(self.meta.service_name, torch_mod=torch_mod).to(device)
        try:
            model.load_state_dict(state, strict=True)
        except Exception as exc:
            raise ServiceWeightsUnavailableError(
                f"ERR_MODEL_WEIGHTS_INVALID: strict=True state_dict validation failed for "
                f"'{self.meta.service_name}' from '{weight_path}': {exc}",
                agent_fix_hint=(
                    "Checkpoint keys and tensor shapes must strictly match "
                    f"build_adapter_module('{self.meta.service_name}')."
                ),
            ) from exc
        model.eval()
        self._model_handle = (weight_path, mtime_ns, device, model)
        return device, model

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Run custom runner, ready runtime/weights, or fail closed unless mock mode is enabled."""
        self.assert_commercial_policy(params)
        if self._runner is not None:
            return self._runner(inputs, params)
        if self.runtime_ready():
            return self._infer_with_weights(inputs, params)
        if self.allow_mock and params.get("allow_mock") is not False:
            return self._mark_mock_output(self._infer_synthetic(inputs, params))
        raise ServiceWeightsUnavailableError(
            f"Weights unavailable for serving service '{self.meta.service_name}' "
            f"(model_repo={self.meta.model_repo}, cas_dir={self.cas_dir}).",
            agent_fix_hint=(
                "Mount /var/lib/foundry/cas with model weights or pass --allow-mock "
                "in isolated test harnesses."
            ),
        )

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Execute inference via registered native runner first, then materialized CAS/PyTorch weights."""
        from dervgen_serving.studio_adapters import ReconModelRunnerRegistry

        svc_dir = self.cas_dir / self.meta.service_name
        model_dir = svc_dir if svc_dir.is_dir() else None
        if ReconModelRunnerRegistry.is_native_runtime_available(
            self.meta.service_name,
            params=params,
            model_dir=model_dir,
        ):
            return ReconModelRunnerRegistry.run_real_3d(
                self.meta.service_name,
                model_dir,
                inputs,
                params,
            )
        if self.requires_torch:
            try:
                importlib.import_module("torch")
            except ImportError as exc:
                raise ServiceWeightsUnavailableError(
                    f"PyTorch runtime unavailable for service '{self.meta.service_name}'.",
                    agent_fix_hint="Run inside official pytorch/pytorch CUDA base image with GPU.",
                ) from exc
        return self._infer_torch(inputs, params)

    @abstractmethod
    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Run concrete PyTorch inference with materialized weights."""

    @abstractmethod
    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Deterministic schema-valid mock execution when explicitly permitted."""


class SAM2Adapter(BaseServingAdapter):
    """SAM 2.1 spatiotemporal segmentation adapter."""

    meta = AdapterMetadata(
        service_name="sam2",
        model_repo="facebook/sam2.1-hiera-large",
        role="segmentation",
        min_vram_gb=24,
    )

    def _find_sam2_checkpoint(self) -> Path | None:
        env_ckpt = os.environ.get("SYNAPSE_SAM2_CHECKPOINT", "").strip()
        if env_ckpt:
            cand = Path(env_ckpt).expanduser()
            if cand.is_file():
                return cand
        return self._find_weight_file()

    def _has_upstream_sam2_runtime(self) -> bool:
        try:
            has_pkg = importlib.util.find_spec("sam2") is not None
        except (ModuleNotFoundError, ValueError):
            has_pkg = False
        return has_pkg and self._find_sam2_checkpoint() is not None

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so health/readiness probes agree on SAM2 readiness."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when real Meta sam2 + checkpoint, custom runner, or CAS weights exist."""
        if self._has_upstream_sam2_runtime():
            return True
        return self._base_runtime_ready()

    @staticmethod
    def _infer_sam2_cfg_name(weight_path: Path, params: dict[str, Any]) -> str:
        explicit = str(
            params.get("model_cfg") or os.environ.get("SYNAPSE_SAM2_MODEL_CFG", "")
        ).strip()
        if explicit:
            return explicit
        name = weight_path.name.lower()
        if "tiny" in name:
            return "configs/sam2.1/sam2.1_hiera_t.yaml"
        if "small" in name:
            return "configs/sam2.1/sam2.1_hiera_s.yaml"
        if "base" in name:
            return "configs/sam2.1/sam2.1_hiera_b+.yaml"
        return "configs/sam2.1/sam2.1_hiera_l.yaml"

    def _infer_upstream_sam2(
        self,
        torch_mod: Any,
        inputs: dict[str, Any],
        params: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Attempt real Meta ``sam2`` inference via ``build_sam2`` + ``SAM2ImagePredictor``."""
        try:
            build_mod = importlib.import_module("sam2.build_sam")
            img_pred_mod = importlib.import_module("sam2.sam2_image_predictor")
        except ImportError:
            return None

        ckpt_path = self._find_sam2_checkpoint()
        if ckpt_path is None:
            return None

        build_sam2 = getattr(build_mod, "build_sam2", None)
        build_sam2_video_predictor = getattr(build_mod, "build_sam2_video_predictor", None)
        predictor_cls = getattr(img_pred_mod, "SAM2ImagePredictor", None)
        if build_sam2 is None or predictor_cls is None:
            return None

        device_str = "cuda" if torch_mod.cuda.is_available() else "cpu"
        model_cfg = self._infer_sam2_cfg_name(ckpt_path, params)

        raw_video = str(inputs.get("video_dir") or inputs.get("video_path") or "").strip()
        if raw_video and build_sam2_video_predictor is not None:
            cleaned_video = self._strip_file_uri(raw_video)
            resolved_video = Path(cleaned_video).expanduser().resolve()
            allowed = tuple(r.expanduser().resolve() for r in self._allowed_image_roots())
            if not any(resolved_video.is_relative_to(root) for root in allowed):
                from dervgen_serving.studio_adapters import UnsafeImagePathError

                raise UnsafeImagePathError(
                    f"{UnsafeImagePathError.error_code}: video_path '{raw_video}' escapes allowed serving roots"
                )
            video_predictor = build_sam2_video_predictor(
                model_cfg, str(ckpt_path), device=device_str
            )
            with torch_mod.inference_mode():
                inference_state = video_predictor.init_state(video_path=str(resolved_video))
                prompts = inputs.get("prompts") or params.get("prompts") or []
                pts_v: list[list[float]] = []
                lbls_v: list[int] = []
                for item in prompts:
                    if isinstance(item, dict) and isinstance(item.get("point"), (list, tuple)):
                        pt = item["point"]
                        if len(pt) >= 2:
                            pts_v.append([float(pt[0]), float(pt[1])])
                            lbls_v.append(int(item.get("label", 1)))
                if pts_v:
                    video_predictor.add_new_points_or_box(
                        inference_state=inference_state,
                        frame_idx=0,
                        obj_id=1,
                        points=np.asarray(pts_v, dtype=np.float32),
                        labels=np.asarray(lbls_v, dtype=np.int32),
                    )
                vid_masks: list[np.ndarray] = []
                vid_boxes: list[list[int]] = []
                for _fidx, _obj_ids, mask_logits in video_predictor.propagate_in_video(
                    inference_state
                ):
                    m_np = (
                        mask_logits[0].detach().cpu().numpy()
                        if hasattr(mask_logits[0], "detach")
                        else np.asarray(mask_logits[0])
                    )
                    m_bool = np.asarray(m_np.squeeze() > 0.0, dtype=np.bool_)
                    vid_masks.append(m_bool)
                    ys, xs = np.nonzero(m_bool)
                    if len(xs) > 0 and len(ys) > 0:
                        vid_boxes.append(
                            [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                        )
                    else:
                        vh, vw = int(m_bool.shape[0]), int(m_bool.shape[1])
                        vid_boxes.append([0, 0, vw, vh])
            if vid_masks:
                stacked = np.stack(vid_masks, axis=0).astype(np.bool_)
                return {
                    "masks": encode_ndarray(stacked),
                    "scores": [1.0 for _ in range(stacked.shape[0])],
                    "boxes": vid_boxes,
                    "frame_count": int(stacked.shape[0]),
                    "height": int(stacked.shape[1]),
                    "width": int(stacked.shape[2]),
                    "weights_loaded": True,
                    "is_mock": False,
                    "inference_backend": "meta_sam2_video_native",
                    "device": device_str,
                }

        mtime_ns = ckpt_path.stat().st_mtime_ns
        if (
            isinstance(self._model_handle, tuple)
            and len(self._model_handle) == 5
            and self._model_handle[0] == "meta_sam2"
            and self._model_handle[1] == ckpt_path
            and self._model_handle[2] == mtime_ns
            and self._model_handle[3] == model_cfg
        ):
            predictor = self._model_handle[4]
        else:
            sam2_model = build_sam2(model_cfg, str(ckpt_path), device=device_str)
            predictor = predictor_cls(sam2_model)
            self._model_handle = ("meta_sam2", ckpt_path, mtime_ns, model_cfg, predictor)

        frames = _decode_frames_input(inputs)
        if frames.dtype != np.uint8:
            scale = 255.0 if float(np.max(frames, initial=0.0)) <= 1.5 else 1.0
            frames_u8 = np.clip(frames * scale, 0, 255).astype(np.uint8)
        else:
            frames_u8 = frames
        t, h, w = int(frames_u8.shape[0]), int(frames_u8.shape[1]), int(frames_u8.shape[2])

        prompts = inputs.get("prompts") or params.get("prompts") or []
        point_coords: np.ndarray | None = None
        point_labels: np.ndarray | None = None
        box_arr: np.ndarray | None = None
        pts: list[list[float]] = []
        lbls: list[int] = []
        for item in prompts:
            if not isinstance(item, dict):
                continue
            pt = item.get("point")
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                pts.append([float(pt[0]), float(pt[1])])
                lbls.append(int(item.get("label", 1)))
            bx = item.get("box")
            if isinstance(bx, (list, tuple)) and len(bx) == 4 and box_arr is None:
                box_arr = np.asarray(bx, dtype=np.float32)
        if pts:
            point_coords = np.asarray(pts, dtype=np.float32)
            point_labels = np.asarray(lbls, dtype=np.int32)
        elif box_arr is None:
            point_coords = np.asarray([[float(w // 2), float(h // 2)]], dtype=np.float32)
            point_labels = np.asarray([1], dtype=np.int32)

        out_masks: list[np.ndarray] = []
        scores: list[float] = []
        boxes: list[list[int]] = []
        multimask = bool(params.get("multimask_output", False))
        with torch_mod.inference_mode():
            for i in range(t):
                predictor.set_image(frames_u8[i])
                pred_masks, pred_scores, _logits = predictor.predict(
                    point_coords=point_coords,
                    point_labels=point_labels,
                    box=box_arr,
                    multimask_output=multimask,
                )
                pm_np = np.asarray(pred_masks)
                ps_np = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
                best_idx = int(np.argmax(ps_np)) if ps_np.size > 0 else 0
                best_mask = np.asarray(pm_np[best_idx] > 0.5, dtype=np.bool_)
                out_masks.append(best_mask)
                scores.append(round(float(ps_np[best_idx]) if ps_np.size > 0 else 1.0, 4))
                ys, xs = np.nonzero(best_mask)
                if len(xs) > 0 and len(ys) > 0:
                    boxes.append(
                        [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
                    )
                else:
                    boxes.append([0, 0, w, h])

        masks_arr = np.stack(out_masks, axis=0).astype(np.bool_)
        return {
            "masks": encode_ndarray(masks_arr),
            "scores": scores,
            "boxes": boxes,
            "frame_count": t,
            "height": h,
            "width": w,
            "weights_loaded": True,
            "is_mock": False,
            "inference_backend": "meta_sam2_native",
            "device": device_str,
        }

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        native_out = self._infer_upstream_sam2(torch, inputs, params)
        if native_out is not None:
            return native_out

        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        prompts = inputs.get("prompts") or params.get("prompts") or []
        cx = float(w // 2)
        cy = float(h // 2)
        if prompts and isinstance(prompts[0], dict):
            pt = prompts[0].get("point")
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                cx = float(max(0, min(w - 1, int(pt[0]))))
                cy = float(max(0, min(h - 1, int(pt[1]))))

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            yy = torch.linspace(0.0, float(h - 1), h, device=device, dtype=torch.float32).view(
                1, 1, h, 1
            )
            xx = torch.linspace(0.0, float(w - 1), w, device=device, dtype=torch.float32).view(
                1, 1, 1, w
            )
            dx = ((xx - cx) / max(1.0, float(w))).expand(t, 1, h, w)
            dy = ((yy - cy) / max(1.0, float(h))).expand(t, 1, h, w)
            net_in = torch.cat([rgb, dx, dy], dim=1)
            logits = model(net_in)[:, 0]  # (T, H, W)
            score_map = torch.sigmoid(logits)
            masks_t = score_map >= 0.5
            masks = masks_t.detach().cpu().numpy().astype(np.bool_)
            scores = [round(float(score_map[i].mean().item()), 4) for i in range(t)]

        boxes: list[list[int]] = []
        for i in range(t):
            ys, xs = np.nonzero(masks[i])
            if len(xs) > 0 and len(ys) > 0:
                boxes.append([int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1])
            else:
                boxes.append([0, 0, w, h])
        return self._mark_mock_output(
            {
                "masks": encode_ndarray(masks),
                "scores": scores,
                "boxes": boxes,
                "frame_count": t,
                "height": h,
                "width": w,
                "weights_loaded": True,
                "device": str(device),
            },
            synthetic_reference=True,
        )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        prompts = inputs.get("prompts") or params.get("prompts") or []
        cx = int(w // 2)
        cy = int(h // 2)
        if prompts and isinstance(prompts[0], dict):
            pt = prompts[0].get("point")
            if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                cx = max(0, min(w - 1, int(pt[0])))
                cy = max(0, min(h - 1, int(pt[1])))
        yy, xx = np.mgrid[:h, :w]
        rx = max(1, w // 4)
        ry = max(1, h // 3)
        base_mask = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 <= 1.0
        masks = np.repeat(base_mask[None, ...], t, axis=0)
        ys, xs = np.nonzero(base_mask)
        if len(xs) > 0 and len(ys) > 0:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        else:
            bbox = [0, 0, w, h]
        return {
            "masks": encode_ndarray(masks),
            "scores": [0.95 for _ in range(t)],
            "boxes": [bbox for _ in range(t)],
            "frame_count": t,
            "height": h,
            "width": w,
            "is_mock": True,
        }


class HumanParsingAdapter(BaseServingAdapter):
    """15-class WearablePartLabel + RoI + DWPose adapter (RFC 0093 DESIGN-0093-01)."""

    meta = AdapterMetadata(
        service_name="human_parsing",
        model_repo="dervgen/human-apparel-parsing-v1",
        role="human_parsing",
        min_vram_gb=12,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            yy = (
                torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
                .view(1, 1, h, 1)
                .expand(t, 1, h, w)
            )
            xx = (
                torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
                .view(1, 1, 1, w)
                .expand(t, 1, h, w)
            )
            logits, rois_t, kpts_t = model(torch.cat([rgb, xx, yy], dim=1))
            probs_t = torch.softmax(logits, dim=1)
            label_maps = torch.argmax(probs_t, dim=1).to(torch.uint8).detach().cpu().numpy()
            probs_np = probs_t.detach().cpu().numpy().astype(np.float32)
            rois_np = rois_t.detach().cpu().numpy().astype(np.float32)
            kpts_np = kpts_t.detach().cpu().numpy().astype(np.float32).reshape(6, 3)

        def _box_from_vec(vec: np.ndarray) -> tuple[list[float], float, float]:
            cx = float(vec[0]) * float(w)
            cy = float(vec[1]) * float(h)
            bw = max(2.0, float(vec[2]) * float(w) * 0.25)
            bh = max(2.0, float(vec[3]) * float(h) * 0.25)
            x0 = max(0.0, cx - 0.5 * bw)
            y0 = max(0.0, cy - 0.5 * bh)
            x1 = min(float(w), x0 + bw)
            y1 = min(float(h), y0 + bh)
            return [x0, y0, x1, y1], float(vec[4]), float(min(x1 - x0, y1 - y0))

        b_box, b_score, b_short = _box_from_vec(rois_np[0:5])
        g_box, g_score, g_short = _box_from_vec(rois_np[5:10])
        roi_boxes = [
            {
                "label": "brooch",
                "label_id": 12,
                "bbox": b_box,
                "score": round(b_score, 4),
                "short_side_px": b_short,
            },
            {
                "label": "gloves",
                "label_id": 14,
                "bbox": g_box,
                "score": round(g_score, 4),
                "short_side_px": g_short,
            },
        ]
        kpt_names = ("wrist_l", "wrist_r", "ankle_l", "ankle_r", "ear_l", "ear_r")
        dwpose_keypoints = {
            name: [
                float(kpts_np[i, 0] * w),
                float(kpts_np[i, 1] * h),
                round(float(kpts_np[i, 2]), 4),
            ]
            for i, name in enumerate(kpt_names)
        }
        out: dict[str, Any] = {
            "taxonomy": list(WEARABLE_PART_LABELS),
            "label_maps": encode_ndarray(label_maps),
            "roi_boxes": roi_boxes,
            "dwpose_keypoints": dwpose_keypoints,
            "frame_count": t,
            "height": h,
            "width": w,
            "weights_loaded": True,
            "device": str(device),
        }
        if bool(params.get("return_probs", False)):
            out["class_probabilities"] = encode_ndarray(probs_np)
        return self._mark_mock_output(out, synthetic_reference=True)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        seg = _build_body_parsing_grid(h, w)
        label_maps = np.repeat(seg[None, ...], t, axis=0)
        roi_boxes = [
            {
                "label": "brooch",
                "label_id": 12,
                "bbox": [float(w * 0.46), float(h * 0.28), float(w * 0.52), float(h * 0.34)],
                "score": 0.91,
                "short_side_px": float(min(w * 0.06, h * 0.06)),
            },
            {
                "label": "gloves",
                "label_id": 14,
                "bbox": [float(w * 0.14), float(h * 0.45), float(w * 0.24), float(h * 0.55)],
                "score": 0.88,
                "short_side_px": float(min(w * 0.10, h * 0.10)),
            },
        ]
        dwpose_keypoints = {
            "wrist_l": [float(w * 0.78), float(h * 0.48), 0.94],
            "wrist_r": [float(w * 0.22), float(h * 0.48), 0.93],
            "ankle_l": [float(w * 0.58), float(h * 0.88), 0.92],
            "ankle_r": [float(w * 0.42), float(h * 0.88), 0.92],
            "ear_l": [float(w * 0.58), float(h * 0.14), 0.90],
            "ear_r": [float(w * 0.42), float(h * 0.14), 0.90],
        }
        out: dict[str, Any] = {
            "taxonomy": list(WEARABLE_PART_LABELS),
            "label_maps": encode_ndarray(label_maps),
            "roi_boxes": roi_boxes,
            "dwpose_keypoints": dwpose_keypoints,
            "frame_count": t,
            "height": h,
            "width": w,
            "is_mock": True,
        }
        if bool(params.get("return_probs", False)):
            num_cls = len(WEARABLE_PART_LABELS)
            cls_idx = label_maps[:, None, :, :]
            grid_c = np.arange(num_cls, dtype=np.int64)[None, :, None, None]
            probs = np.where(cls_idx == grid_c, 0.95, 0.05 / float(max(1, num_cls - 1))).astype(
                np.float32
            )
            out["class_probabilities"] = encode_ndarray(probs)
        return out


class TrellisAdapter(BaseServingAdapter):
    """TRELLIS.2 3D canonical geometry & PBR synthesis adapter."""

    meta = AdapterMetadata(
        service_name="trellis",
        model_repo="microsoft/TRELLIS-image-large",
        role="gen3d",
        min_vram_gb=24,
    )
    license_id = "MIT"

    def __init__(
        self,
        *,
        cas_dir: Path | None = None,
        cas_sha256: str = "",
        allow_mock: bool = False,
        allow_non_commercial: bool = False,
        allow_synthetic_reference: bool = False,
        strict_real_3d: bool | None = None,
        runner: RunnerCallable | None = None,
    ) -> None:
        super().__init__(
            cas_dir=cas_dir,
            cas_sha256=cas_sha256,
            allow_mock=allow_mock,
            allow_non_commercial=allow_non_commercial,
            allow_synthetic_reference=allow_synthetic_reference,
            runner=runner,
        )
        if strict_real_3d is None:
            self._strict_real_3d = os.environ.get("DERVGEN_STRICT_REAL_3D", "1") == "1"
        else:
            self._strict_real_3d = bool(strict_real_3d)

    def _is_strict_real_3d(self, params: dict[str, Any]) -> bool:
        if params.get("strict_real_3d") is True:
            return True
        if self._strict_real_3d and not self.allow_mock:
            return True
        return bool(params.get("strict_real_3d", self._strict_real_3d))

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        from dervgen_serving.studio_adapters import Real3DRuntimeUnavailableError

        explicit_strict = params.get("strict_real_3d")
        if explicit_strict is True or (
            self._is_strict_real_3d(params) and not self._synthetic_reference_allowed(params)
        ):
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code} "
                f"({ServiceWeightsUnavailableError.error_code}): real TRELLIS 3D runtime "
                "unavailable for 'trellis' — synthetic reference network fallback is forbidden "
                "in strict_real_3d mode (NEG-M88-03).",
                agent_fix_hint=(
                    "Install native trellis.pipelines, register a runner in "
                    "ReconModelRunnerRegistry, or configure DERVGEN_RECON_WORKER_TRELLIS."
                ),
            )

        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        base_v, faces, uvs = _unit_sphere_template()
        if any(k in inputs for k in ("frames", "keyframes", "images", "frame_shape")):
            frames = _decode_frames_input(inputs)
        else:
            prompt = str(inputs.get("prompt", params.get("prompt", "trellis_default")))
            digest = hashlib.sha256(prompt.encode("utf-8")).digest()
            arr = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
            tile = np.resize(arr, (1, 16, 16, 3))
            frames = tile.astype(np.uint8)

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            verts_t = torch.from_numpy(base_v).to(device=device, dtype=torch.float32)
            deformed_t, pbr_t = model(rgb, verts_t)
            center = torch.tensor([[0.0, 0.9, 0.0]], device=device, dtype=torch.float32)
            norms_t = torch.nn.functional.normalize(deformed_t - center, dim=-1, eps=1e-6)
            vertices = deformed_t.detach().cpu().numpy().astype(np.float32)
            normals = norms_t.detach().cpu().numpy().astype(np.float32)
            pbr_np = pbr_t.detach().cpu().numpy().astype(np.float32)

        topology_hint = str(params.get("topology_hint", "strict"))
        return self._mark_mock_output(
            {
                "vertices": encode_ndarray(vertices),
                "faces": encode_ndarray(faces),
                "normals": encode_ndarray(normals),
                "uvs": encode_ndarray(uvs),
                "topology_policy": topology_hint,
                "open_surface": topology_hint == "open_surface_allowed",
                "confidence": 0.95,
                "pbr_maps": {
                    "albedo": encode_ndarray(pbr_np[..., :3]),
                    "roughness": encode_ndarray(pbr_np[..., 3:4]),
                    "metallic": encode_ndarray(pbr_np[..., 4:5]),
                },
                "weights_loaded": True,
                "device": str(device),
            },
            synthetic_reference=True,
        )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        vertices, faces, uvs = _unit_sphere_template()
        norms = vertices - np.array([[0.0, 0.9, 0.0]], dtype=np.float32)
        norms /= np.maximum(np.linalg.norm(norms, axis=1, keepdims=True), 1e-6)
        topology_hint = str(params.get("topology_hint", "strict"))
        return {
            "vertices": encode_ndarray(vertices),
            "faces": encode_ndarray(faces),
            "normals": encode_ndarray(norms),
            "uvs": encode_ndarray(uvs),
            "topology_policy": topology_hint,
            "open_surface": topology_hint == "open_surface_allowed",
            "confidence": 0.94,
            "pbr_maps": {
                "albedo": encode_ndarray(np.full((8, 8, 3), 0.72, dtype=np.float32)),
                "roughness": encode_ndarray(np.full((8, 8, 1), 0.55, dtype=np.float32)),
                "metallic": encode_ndarray(np.zeros((8, 8, 1), dtype=np.float32)),
            },
            "is_mock": True,
        }


class WhamAdapter(BaseServingAdapter):
    """WHAM world-grounded humanoid kinematics adapter."""

    meta = AdapterMetadata(
        service_name="wham",
        model_repo="yohanshin/WHAM",
        role="mocap",
        min_vram_gb=16,
    )
    license_id = "MIT"

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)
        fps = float(params.get("fps", 30.0))
        num_joints = int(params.get("num_joints", 17))

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            jp_t, rot_t, betas_t, foot_t = model(rgb)
            jp_t = jp_t.clone()
            jp_t[:, 0, 1] = jp_t[:, 0, 1] + 0.9
            if num_joints != 17:
                t = jp_t.shape[0]
                jp_out = torch.zeros((t, num_joints, 3), device=device, dtype=torch.float32)
                rot_out = torch.zeros((t, num_joints, 4), device=device, dtype=torch.float32)
                rot_out[:, :, 3] = 1.0
                k = min(num_joints, 17)
                jp_out[:, :k] = jp_t[:, :k]
                rot_out[:, :k] = rot_t[:, :k]
                jp_t, rot_t = jp_out, rot_out
            jp = jp_t.detach().cpu().numpy().astype(np.float32)
            rot = rot_t.detach().cpu().numpy().astype(np.float32)
            betas = [round(float(v), 5) for v in betas_t.detach().cpu().tolist()]
            foot_contact = foot_t.detach().cpu().numpy().astype(np.float32)

        return self._mark_mock_output(
            {
                "joint_positions": encode_ndarray(jp),
                "joint_rotations": encode_ndarray(rot),
                "betas": betas,
                "foot_contact": encode_ndarray(foot_contact),
                "fps": fps,
                "weights_loaded": True,
                "device": str(device),
            },
            synthetic_reference=True,
        )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        fps = float(params.get("fps", 30.0))
        num_joints = int(params.get("num_joints", 17))
        jp = np.zeros((t, num_joints, 3), dtype=np.float32)
        times = np.linspace(0.0, 2.0 * np.pi, t, dtype=np.float32)
        jp[:, 0, 1] = 0.9 + 0.02 * np.sin(times)
        jp[:, 0, 2] = np.linspace(0.0, 0.4, t, dtype=np.float32)
        rot = np.zeros((t, num_joints, 4), dtype=np.float32)
        rot[:, :, 3] = 1.0
        foot_contact = np.ones((t, 2), dtype=np.float32)
        return {
            "joint_positions": encode_ndarray(jp),
            "joint_rotations": encode_ndarray(rot),
            "betas": [0.0] * 10,
            "foot_contact": encode_ndarray(foot_contact),
            "fps": fps,
            "is_mock": True,
        }


_HUMANOID_17_SPEC: tuple[tuple[str, int, tuple[float, float, float]], ...] = (
    ("Hips", -1, (0.0, 0.52, 0.0)),
    ("Spine", 0, (0.0, 0.62, 0.0)),
    ("Chest", 1, (0.0, 0.72, 0.0)),
    ("Neck", 2, (0.0, 0.82, 0.0)),
    ("Head", 3, (0.0, 0.91, 0.0)),
    ("LeftUpperArm", 2, (-0.18, 0.77, 0.0)),
    ("LeftLowerArm", 5, (-0.34, 0.77, 0.0)),
    ("LeftHand", 6, (-0.48, 0.77, 0.0)),
    ("RightUpperArm", 2, (0.18, 0.77, 0.0)),
    ("RightLowerArm", 8, (0.34, 0.77, 0.0)),
    ("RightHand", 9, (0.48, 0.77, 0.0)),
    ("LeftUpperLeg", 0, (-0.11, 0.49, 0.0)),
    ("LeftLowerLeg", 11, (-0.11, 0.27, 0.0)),
    ("LeftFoot", 12, (-0.11, 0.05, 0.04)),
    ("RightUpperLeg", 0, (0.11, 0.49, 0.0)),
    ("RightLowerLeg", 14, (0.11, 0.27, 0.0)),
    ("RightFoot", 15, (0.11, 0.05, 0.04)),
)


def validate_skeleton_tree(bone_parents: list[int] | np.ndarray) -> None:
    """Enforce single-root acyclic skeleton tree topology (NEG-141-02)."""
    parents = [int(p) for p in bone_parents]
    n = len(parents)
    if n == 0:
        raise ValueError("ERR_INVALID_SKELETON_TREE: skeleton has zero bones")
    roots = [i for i, p in enumerate(parents) if p == -1]
    if len(roots) != 1:
        raise ValueError(
            f"ERR_INVALID_SKELETON_TREE: expected exactly 1 root bone (parent=-1), found {len(roots)}"
        )
    children: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if p == -1:
            continue
        if p < 0 or p >= n or p == i:
            raise ValueError(
                f"ERR_INVALID_SKELETON_TREE: bone {i} has invalid/self parent_index={p}"
            )
        children[p].append(i)
    visited = [False] * n
    stack = [roots[0]]
    while stack:
        cur = stack.pop()
        if visited[cur]:
            raise ValueError(f"ERR_INVALID_SKELETON_TREE: cycle detected at bone {cur}")
        visited[cur] = True
        stack.extend(children[cur])
    if not all(visited):
        unreachable = [i for i, v in enumerate(visited) if not v]
        raise ValueError(
            f"ERR_INVALID_SKELETON_TREE: disconnected/cyclic bones not reachable from root: {unreachable[:5]}"
        )


def build_canonical_skeleton_layout(
    num_joints: int,
    skeleton_kind: str,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    joint_offsets: np.ndarray | None = None,
) -> tuple[list[str], list[int], np.ndarray, np.ndarray]:
    """Build single-root acyclic skeleton names, parents, world positions, and column-major IBMs."""
    j_count = max(4, min(65, int(num_joints)))
    bmin = np.asarray(bbox_min, dtype=np.float32)
    bmax = np.asarray(bbox_max, dtype=np.float32)
    span = np.maximum(bmax - bmin, np.array([0.2, 0.2, 0.2], dtype=np.float32))
    center = 0.5 * (bmin + bmax)

    names: list[str] = []
    parents: list[int] = []
    positions = np.zeros((j_count, 3), dtype=np.float32)

    if skeleton_kind == "general":
        names.append("Root")
        parents.append(-1)
        positions[0] = np.array([center[0], bmin[1] + 0.5 * span[1], center[2]], dtype=np.float32)
        for i in range(1, j_count):
            branch = (i - 1) % 3
            depth = (i - 1) // 3
            parent_idx = 0 if depth == 0 else i - 3
            names.append(f"Articulated_B{branch}_L{depth + 1}")
            parents.append(parent_idx)
            frac = float(depth + 1) / float(max(1, (j_count + 2) // 3))
            x_off = (branch - 1) * 0.25 * span[0] * frac
            y_off = (0.35 - 0.15 * branch) * span[1] * frac
            z_off = 0.10 * span[2] * (frac if branch != 1 else -frac)
            positions[i] = positions[0] + np.array([x_off, y_off, z_off], dtype=np.float32)
    else:
        base_n = min(j_count, len(_HUMANOID_17_SPEC))
        for i in range(base_n):
            bname, bparent, rel = _HUMANOID_17_SPEC[i]
            names.append(bname)
            parents.append(bparent if bparent < base_n else 0)
            positions[i] = np.array(
                [
                    center[0] + rel[0] * span[0],
                    bmin[1] + rel[1] * span[1],
                    center[2] + rel[2] * span[2],
                ],
                dtype=np.float32,
            )
        aux_parents = (7, 10, 4, 2)  # LeftHand, RightHand, Head, Chest
        for i in range(base_n, j_count):
            p_idx = aux_parents[(i - base_n) % len(aux_parents)]
            p_idx = p_idx if p_idx < base_n else 0
            names.append(f"AuxJoint_{i:02d}")
            parents.append(p_idx)
            step = ((i - base_n) // len(aux_parents) + 1) * 0.02
            sign = -1.0 if (i % 2 == 0) else 1.0
            positions[i] = positions[p_idx] + np.array(
                [sign * step * span[0], 0.01 * step * span[1], 0.0], dtype=np.float32
            )

    if joint_offsets is not None:
        offs = np.asarray(joint_offsets, dtype=np.float32)[:j_count]
        positions = positions + offs * span[None, :]

    validate_skeleton_tree(parents)

    # Column-major 4x4 inverse bind matrices (translation = -world_position).
    ibms = np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (j_count, 1))
    ibms[:, 12] = -positions[:, 0]
    ibms[:, 13] = -positions[:, 1]
    ibms[:, 14] = -positions[:, 2]
    return names, parents, positions.astype(np.float32), ibms.astype(np.float32)


def export_rigged_glb(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    rig_output: dict[str, Any],
    *,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
) -> str:
    """Export skinned GLB via compiled C++20 aether_geo.export_mesh_glb(require_skinning=True)."""
    aether_geo = importlib.import_module("aether_geo")
    joint_names = list(rig_output["joint_names"])
    bone_parents = [int(p) for p in rig_output["bone_parents"]]
    validate_skeleton_tree(bone_parents)
    joint_positions = decode_ndarray(rig_output["joint_positions"], dtype=np.float32)
    ibms = decode_ndarray(rig_output["inverse_bind_matrices"], dtype=np.float32)
    bone_indices = decode_ndarray(rig_output["bone_indices"], dtype=np.int32)
    bone_weights = decode_ndarray(rig_output["bone_weights"], dtype=np.float32)

    joints_payload = []
    for i, name in enumerate(joint_names):
        p_idx = bone_parents[i]
        local_pos = (
            joint_positions[i] - joint_positions[p_idx] if p_idx >= 0 else joint_positions[i]
        )
        joints_payload.append(
            {
                "name": name,
                "parent_index": p_idx,
                "translation": [float(local_pos[0]), float(local_pos[1]), float(local_pos[2])],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "scale": [1.0, 1.0, 1.0],
                "inverse_bind_matrix": [float(x) for x in ibms[i].reshape(16)],
            }
        )

    out_path = str(Path(path).resolve())
    aether_geo.export_mesh_glb(
        out_path,
        np.asarray(vertices, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        normals=np.asarray(normals, dtype=np.float32) if normals is not None else None,
        uvs=np.asarray(uvs, dtype=np.float32) if uvs is not None else None,
        joints=joints_payload,
        bone_indices=bone_indices,
        bone_weights=bone_weights,
        require_skinning=True,
    )
    return out_path


def _resolve_unirig_fauna_context(
    inputs: dict[str, Any],
    params: dict[str, Any],
) -> tuple[str, str, str | None, dict[str, Any] | None]:
    """Resolve skeleton_kind, rig_mode, and optional weak fauna anatomical prior for UniRig.

    Backward compatible: when ``fauna_archetype`` is omitted or ``None``, preserves
    exact PLAN-0141 humanoid/general behavior. When set, canonicalizes the fauna clade
    and selects ``rig_mode="general_articulated"`` (aligned with ``kGeneralArticulated``).
    """
    raw_fauna = params.get("fauna_archetype")
    if raw_fauna is None:
        raw_fauna = inputs.get("fauna_archetype")

    if raw_fauna is None or (isinstance(raw_fauna, str) and not raw_fauna.strip()):
        skeleton_kind = str(params.get("skeleton_kind", "humanoid"))
        if skeleton_kind not in ("humanoid", "general"):
            raise ValueError(f"Unsupported skeleton_kind: {skeleton_kind!r}")
        rig_mode = "humanoid_4pose" if skeleton_kind == "humanoid" else "general_articulated"
        return skeleton_kind, rig_mode, None, None

    canonical_fauna = canonicalize_fauna_archetype(str(raw_fauna))
    policy = resolve_fauna_open_surface_policy(canonical_fauna)
    guide = resolve_fauna_topology_guide(canonical_fauna)
    skeleton_kind = str(params.get("skeleton_kind", "general"))
    if skeleton_kind not in ("humanoid", "general"):
        raise ValueError(f"Unsupported skeleton_kind: {skeleton_kind!r}")
    rig_mode = "general_articulated"
    fauna_prior: dict[str, Any] = {
        "archetype": canonical_fauna,
        "requested_archetype": str(raw_fauna),
        "rig_mode": rig_mode,
        "requires_open_surface": bool(policy["requires_open_surface"]),
        "topology_policy": str(policy["topology_policy"]),
        "joint_ring_labels": list(guide["joint_ring_labels"]),
    }
    return skeleton_kind, rig_mode, canonical_fauna, fauna_prior


class UnirigAdapter(BaseServingAdapter):
    """UniRig automated humanoid & articulated skeleton + skinning adapter (PLAN-0141 / PLAN-0142)."""

    meta = AdapterMetadata(
        service_name="unirig",
        model_repo="VAST-AI/UniRig",
        role="autorig",
        min_vram_gb=10,
    )
    license_id = "MIT"

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        verts_raw = inputs.get("vertices")
        verts = (
            decode_ndarray(verts_raw, dtype=np.float32)
            if verts_raw is not None
            else np.linspace(-0.5, 0.5, 16 * 3, dtype=np.float32).reshape(16, 3)
        )
        nv = int(verts.shape[0])
        skeleton_kind, rig_mode, canonical_fauna, fauna_prior = _resolve_unirig_fauna_context(
            inputs, params
        )
        num_joints = max(4, min(65, int(params.get("num_joints", 65))))

        with torch.no_grad():
            v_t = torch.from_numpy(verts).to(device=device, dtype=torch.float32)
            v_min = v_t.min(dim=0, keepdim=True).values
            v_span = (v_t.max(dim=0, keepdim=True).values - v_min).clamp(min=1e-6)
            v_rel = (v_t - v_min) / v_span
            feats = torch.cat([v_t, v_rel], dim=-1)
            raw_out = model(feats)
            if isinstance(raw_out, tuple):
                logits_all, joint_offsets_t = raw_out
                joint_offsets = joint_offsets_t.detach().cpu().numpy().astype(np.float32)
            else:
                logits_all = raw_out
                joint_offsets = None
            logits = logits_all[:, :num_joints]
            top_vals, top_idx = torch.topk(logits, k=4, dim=-1)
            probs = torch.softmax(top_vals, dim=-1)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            bone_indices = top_idx.to(torch.uint16).detach().cpu().numpy()
            bone_weights = probs.detach().cpu().numpy().astype(np.float32)

        assert bone_indices.shape == (nv, 4)
        joint_names, bone_parents, joint_positions, ibms = build_canonical_skeleton_layout(
            num_joints=num_joints,
            skeleton_kind=skeleton_kind,
            bbox_min=verts.min(axis=0),
            bbox_max=verts.max(axis=0),
            joint_offsets=joint_offsets,
        )
        out: dict[str, Any] = {
            "schema_version": "rig_output_v1",
            "skeleton_kind": skeleton_kind,
            "num_joints": num_joints,
            "joint_names": joint_names,
            "bone_parents": bone_parents,
            "joint_positions": encode_ndarray(joint_positions),
            "inverse_bind_matrices": encode_ndarray(ibms),
            "bone_indices": encode_ndarray(bone_indices),
            "bone_weights": encode_ndarray(bone_weights),
            "weights_loaded": True,
            "device": str(device),
            "exported_glb_path": None,
            "fauna_archetype": canonical_fauna,
            "archetype_hint": canonical_fauna,
            "rig_mode": rig_mode,
            "fauna_prior": fauna_prior,
        }
        export_path = params.get("export_glb_path")
        if export_path and inputs.get("faces") is not None:
            from dervgen_serving.studio_adapters import (
                _allowed_input_roots_for_adapter,
                _resolve_safe_output_path,
            )

            safe_export = _resolve_safe_output_path(
                str(export_path),
                _allowed_input_roots_for_adapter(self.cas_dir),
                allow_temp_root=self.allow_mock,
            )
            faces = decode_ndarray(inputs["faces"], dtype=np.int32)
            normals = (
                decode_ndarray(inputs["normals"], dtype=np.float32)
                if inputs.get("normals") is not None
                else None
            )
            uvs = (
                decode_ndarray(inputs["uvs"], dtype=np.float32)
                if inputs.get("uvs") is not None
                else None
            )
            out["exported_glb_path"] = export_rigged_glb(
                str(safe_export), verts, faces, out, normals=normals, uvs=uvs
            )
        return self._mark_mock_output(out, synthetic_reference=True)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if not (self.allow_mock and params.get("allow_mock") is not False):
            raise ServiceWeightsUnavailableError(
                f"{ServiceWeightsUnavailableError.error_code}: UniRig real weights missing and "
                "allow_mock=False (fail-closed)",
                agent_fix_hint="Stage real UniRig weights into CAS or start serving with --allow-mock in tests.",
            )
        verts_raw = inputs.get("vertices")
        if verts_raw is not None:
            verts = decode_ndarray(verts_raw, dtype=np.float32)
            nv = int(verts.shape[0])
        else:
            nv = 16
            verts = np.linspace(-0.5, 0.5, nv * 3, dtype=np.float32).reshape(nv, 3)
        skeleton_kind, rig_mode, canonical_fauna, fauna_prior = _resolve_unirig_fauna_context(
            inputs, params
        )
        num_joints = max(4, min(65, int(params.get("num_joints", 17))))
        y = verts[:, 1]
        y_span = float(np.max(y) - np.min(y)) if nv > 0 else 1.0
        t = (y - float(np.min(y))) / y_span if y_span > 1e-6 else np.full(nv, 0.5, dtype=np.float32)
        low_j = min(11, num_joints - 1)
        mid_j = min(1, num_joints - 1)
        hi_j = min(2, num_joints - 1)
        j0 = np.where(t < 0.35, low_j, np.where(t < 0.70, mid_j, hi_j)).astype(np.uint16)
        j1 = np.zeros(nv, dtype=np.uint16)
        bone_indices = np.stack([j0, j1, j1, j1], axis=1)
        bone_weights = np.tile(np.array([[0.75, 0.25, 0.0, 0.0]], dtype=np.float32), (nv, 1))
        joint_names, bone_parents, joint_positions, ibms = build_canonical_skeleton_layout(
            num_joints=num_joints,
            skeleton_kind=skeleton_kind,
            bbox_min=verts.min(axis=0),
            bbox_max=verts.max(axis=0),
        )
        out: dict[str, Any] = {
            "schema_version": "rig_output_v1",
            "skeleton_kind": skeleton_kind,
            "num_joints": num_joints,
            "joint_names": joint_names,
            "bone_parents": bone_parents,
            "joint_positions": encode_ndarray(joint_positions),
            "inverse_bind_matrices": encode_ndarray(ibms),
            "bone_indices": encode_ndarray(bone_indices),
            "bone_weights": encode_ndarray(bone_weights),
            "exported_glb_path": None,
            "fauna_archetype": canonical_fauna,
            "archetype_hint": canonical_fauna,
            "rig_mode": rig_mode,
            "fauna_prior": fauna_prior,
            "is_mock": True,
        }
        export_path = params.get("export_glb_path")
        if export_path and inputs.get("faces") is not None:
            from dervgen_serving.studio_adapters import (
                _allowed_input_roots_for_adapter,
                _resolve_safe_output_path,
            )

            safe_export = _resolve_safe_output_path(
                str(export_path),
                _allowed_input_roots_for_adapter(self.cas_dir),
                allow_temp_root=self.allow_mock,
            )
            faces = decode_ndarray(inputs["faces"], dtype=np.int32)
            out["exported_glb_path"] = export_rigged_glb(str(safe_export), verts, faces, out)
        return out


class GvhmrAdapter(BaseServingAdapter):
    """GVHMR gravity-grounded full-body + camera trajectory adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="gvhmr",
        model_repo="zju3dv/GVHMR",
        role="world_mocap",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "NonCommercial-Research"
    commercial_safe_alternative = "wham_comm"
    enforce_commercial_firewall = True
    requires_torch = False

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so worker-backed GVHMR reports ready consistently."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when DERVGEN_RECON_WORKER_GVHMR is configured or weights/runner exist."""
        if os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip():
            return True
        return self._base_runtime_ready()

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        # Real upstream GVHMR isolated worker path when DERVGEN_RECON_WORKER_GVHMR & video_path are provided
        has_worker = bool(os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip())
        if has_worker and inputs.get("video_path"):
            from synapse.recon.motion_extract import MotionExtractionConfig, extract_video_motion

            from dervgen_serving.studio_adapters import (
                _allowed_input_roots_for_adapter,
                _resolve_safe_image_path,
            )

            safe_vpath = _resolve_safe_image_path(
                str(inputs["video_path"]),
                _allowed_input_roots_for_adapter(self.cas_dir),
            )
            res = extract_video_motion(
                str(safe_vpath),
                config=MotionExtractionConfig(
                    backend="gvhmr",
                    camera_mode=str(params.get("camera_mode", "auto")),  # type: ignore[arg-type]
                    fps_override=float(params["fps"]) if params.get("fps") else None,
                    apply_zero_slip_ik=bool(params.get("apply_zero_slip_ik", True)),
                    allow_mock=False,
                ),
            )
            cam_mats = (
                np.stack(
                    [ext.transform for ext in res.camera_trajectory.extrinsics], axis=0
                ).astype(np.float32)
                if res.camera_trajectory.extrinsics
                else np.repeat(
                    np.eye(4, dtype=np.float32)[None, :, :], res.kinematics.frame_count, axis=0
                )
            )
            rots = (
                np.asarray(res.kinematics.joint_rotations_xyzw, dtype=np.float32)
                if res.kinematics.joint_rotations_xyzw is not None
                else np.zeros((res.kinematics.frame_count, 22, 4), dtype=np.float32)
            )
            return {
                "joint_positions": encode_ndarray(
                    np.asarray(res.kinematics.joint_positions, dtype=np.float32)
                ),
                "joint_rotations": encode_ndarray(rots),
                "camera_trajectory": encode_ndarray(cam_mats),
                "foot_contact": encode_ndarray(
                    np.asarray(res.kinematics.foot_contacts, dtype=np.float32)
                ),
                "fps": float(res.kinematics.fps),
                "joint_names": list(res.kinematics.joint_names),
                "parent_indices": list(res.kinematics.parent_indices),
                "skeleton_convention": res.kinematics.skeleton_convention,
                "weights_loaded": True,
                "is_mock": False,
                "inference_backend": "isolated_worker_gvhmr",
            }
        if has_worker and not self._synthetic_reference_allowed(params):
            raise ValueError(
                "gvhmr isolated worker is configured via DERVGEN_RECON_WORKER_GVHMR "
                "and requires a valid inputs['video_path']."
            )

        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise ServiceWeightsUnavailableError(
                f"PyTorch runtime unavailable for service '{self.meta.service_name}'.",
                agent_fix_hint="Configure DERVGEN_RECON_WORKER_GVHMR or run in CUDA image.",
            ) from exc
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)
        t = int(frames.shape[0])
        fps = float(params.get("fps", 30.0))

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            jp_t, rot_t, cam_xyz, foot_t = model(rgb)
            jp_t = jp_t.clone()
            jp_t[:, 0, 1] = jp_t[:, 0, 1] + 0.92
            cam_t = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(t, 1, 1)
            cam_t[:, :3, 3] = cam_xyz
            cam_t[:, 2, 3] = cam_t[:, 2, 3] + 2.5
            return self._mark_mock_output(
                {
                    "joint_positions": encode_ndarray(
                        jp_t.detach().cpu().numpy().astype(np.float32)
                    ),
                    "joint_rotations": encode_ndarray(
                        rot_t.detach().cpu().numpy().astype(np.float32)
                    ),
                    "camera_trajectory": encode_ndarray(
                        cam_t.detach().cpu().numpy().astype(np.float32)
                    ),
                    "foot_contact": encode_ndarray(
                        foot_t.detach().cpu().numpy().astype(np.float32)
                    ),
                    "fps": fps,
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        fps = float(params.get("fps", 30.0))
        jp = np.zeros((t, 65, 3), dtype=np.float32)
        jp[:, 0, 1] = 0.92
        rot = np.zeros((t, 65, 4), dtype=np.float32)
        rot[:, :, 3] = 1.0
        cam = np.repeat(np.eye(4, dtype=np.float32)[None, ...], t, axis=0)
        cam[:, 2, 3] = 2.5
        return {
            "joint_positions": encode_ndarray(jp),
            "joint_rotations": encode_ndarray(rot),
            "camera_trajectory": encode_ndarray(cam),
            "foot_contact": encode_ndarray(np.ones((t, 2), dtype=np.float32)),
            "fps": fps,
            "is_mock": True,
        }


class HamerAdapter(BaseServingAdapter):
    """HaMeR dexterous 15-bone per hand reconstruction adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="hamer",
        model_repo="geopavlakos/hamer",
        role="hand_recon",
        min_vram_gb=12,
    )
    commercial_allowed = False
    license_id = "MANO-NonCommercial"
    commercial_safe_alternative = "wham_comm"
    enforce_commercial_firewall = True

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            lh, rh, conf = model(rgb)
            return self._mark_mock_output(
                {
                    "left_hand_joints": encode_ndarray(
                        lh.detach().cpu().numpy().astype(np.float32)
                    ),
                    "right_hand_joints": encode_ndarray(
                        rh.detach().cpu().numpy().astype(np.float32)
                    ),
                    "hand_confidence": encode_ndarray(
                        conf.detach().cpu().numpy().astype(np.float32)
                    ),
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        lh = np.zeros((t, 15, 3), dtype=np.float32)
        lh[:, :, 0] = 0.18
        lh[:, :, 1] = 0.95
        rh = lh.copy()
        rh[:, :, 0] = -0.18
        return {
            "left_hand_joints": encode_ndarray(lh),
            "right_hand_joints": encode_ndarray(rh),
            "hand_confidence": encode_ndarray(np.full((t, 2), 0.93, dtype=np.float32)),
            "is_mock": True,
        }


class SmirkAdapter(BaseServingAdapter):
    """SMIRK facial ARKit52 & gaze reconstruction adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="smirk",
        model_repo="georgeretsi/smirk",
        role="face_expression",
        min_vram_gb=8,
    )
    commercial_allowed = False
    license_id = "FLAME-NonCommercial"
    commercial_safe_alternative = "face_landmark_ba"
    enforce_commercial_firewall = True

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            weights, jaw, gaze = model(rgb)
            return self._mark_mock_output(
                {
                    "arkit52_weights": encode_ndarray(
                        weights.detach().cpu().numpy().astype(np.float32)
                    ),
                    "jaw_pose": encode_ndarray(jaw.detach().cpu().numpy().astype(np.float32)),
                    "gaze_direction": encode_ndarray(
                        gaze.detach().cpu().numpy().astype(np.float32)
                    ),
                    "blendshape_names": list(ARKIT52_NAMES),
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        weights = np.full((t, 52), 0.15, dtype=np.float32)
        jaw = np.zeros((t, 3), dtype=np.float32)
        gaze = np.zeros((t, 2, 3), dtype=np.float32)
        gaze[:, :, 2] = 1.0
        return {
            "arkit52_weights": encode_ndarray(weights),
            "jaw_pose": encode_ndarray(jaw),
            "gaze_direction": encode_ndarray(gaze),
            "blendshape_names": list(ARKIT52_NAMES),
            "is_mock": True,
        }


class MultiHmrAdapter(BaseServingAdapter):
    """Multi-HMR multi-person coordinated 3D reconstruction adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="multi_hmr",
        model_repo="naver/multi-hmr",
        role="multi_human_recon",
        min_vram_gb=16,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)
        actor_count = max(1, int(params.get("actor_count", 2)))

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            actors: list[dict[str, Any]] = []
            for idx in range(actor_count):
                sign = -1.0 if idx % 2 == 0 else 1.0
                code = torch.tensor(
                    [sign, float(idx) / max(1.0, float(actor_count)), 1.0, float(idx % 3) * 0.5],
                    device=device,
                    dtype=torch.float32,
                )
                jp, root_delta = model(rgb, code)
                root_x = sign * 0.35 + float(root_delta[0].item()) * 0.15
                root_y = 0.90 + float(root_delta[1].item()) * 0.05
                root_z = float(root_delta[2].item()) * 0.15
                jp_shifted = jp.clone()
                jp_shifted[:, :, 0] += root_x
                actors.append(
                    {
                        "actor_id": f"actor_{idx}",
                        "root_translation": [root_x, root_y, root_z],
                        "joint_positions": encode_ndarray(
                            jp_shifted.detach().cpu().numpy().astype(np.float32)
                        ),
                    }
                )
        return self._mark_mock_output(
            {
                "actors": actors,
                "actor_count": actor_count,
                "weights_loaded": True,
                "device": str(device),
            },
            synthetic_reference=True,
        )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        actor_count = max(1, int(params.get("actor_count", 2)))
        actors = []
        for idx in range(actor_count):
            x_off = -0.3 if idx % 2 == 0 else 0.3
            jp = np.zeros((t, 65, 3), dtype=np.float32)
            jp[:, :, 0] = x_off
            jp[:, 0, 1] = 0.90
            actors.append(
                {
                    "actor_id": f"actor_{idx}",
                    "root_translation": [x_off, 0.90, 0.0],
                    "joint_positions": encode_ndarray(jp),
                }
            )
        return {"actors": actors, "actor_count": actor_count, "is_mock": True}


class BuddiAdapter(BaseServingAdapter):
    """BUDDI two-person close-interaction diffusion prior adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="buddi",
        model_repo="muelea/buddi",
        role="interaction_prior",
        min_vram_gb=16,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        raw_trans = inputs.get("translations")
        if raw_trans is not None:
            init_t = decode_ndarray(raw_trans, dtype=np.float32).reshape(2, 3)
        else:
            init_t = np.array([[-0.22, 0.0, 0.0], [0.22, 0.0, 0.0]], dtype=np.float32)
        rel = init_t[1] - init_t[0]
        actor_states = np.stack(
            [np.concatenate([init_t[0], rel]), np.concatenate([init_t[1], -rel])], axis=0
        ).astype(np.float32)

        with torch.no_grad():
            st_t = torch.from_numpy(actor_states).to(device=device, dtype=torch.float32)
            deltas = model(st_t)
            refined = torch.from_numpy(init_t).to(device=device, dtype=torch.float32) + deltas * 0.1
            diff = refined[1] - refined[0]
            dist = float(torch.linalg.norm(diff).item())
            if dist < 0.34:
                axis = diff / max(dist, 1e-6)
                pad = 0.5 * (0.34 - dist)
                refined[0] = refined[0] - axis * pad
                refined[1] = refined[1] + axis * pad
            final_dist = float(torch.linalg.norm(refined[1] - refined[0]).item())
            clearance = max(0.0, final_dist - 0.34)
            penetration = max(0.0, (0.34 - dist) / 0.34) * 0.05 if dist < 0.34 else 0.0
            return self._mark_mock_output(
                {
                    "contact_pairs": [
                        {
                            "actor_a_bone": "hand_l",
                            "actor_b_bone": "spine_02",
                            "distance_m": round(clearance, 6),
                        },
                        {
                            "actor_a_bone": "hand_r",
                            "actor_b_bone": "upper_arm_l",
                            "distance_m": round(clearance + 0.001, 6),
                        },
                    ],
                    "interpenetration_ratio": round(penetration, 6),
                    "refined_translations": encode_ndarray(
                        refined.detach().cpu().numpy().astype(np.float32)
                    ),
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        trans = np.array([[-0.22, 0.0, 0.0], [0.22, 0.0, 0.0]], dtype=np.float32)
        return {
            "contact_pairs": [
                {"actor_a_bone": "hand_l", "actor_b_bone": "spine_02", "distance_m": 0.002}
            ],
            "interpenetration_ratio": 0.002,
            "refined_translations": encode_ndarray(trans),
            "is_mock": True,
        }


class MvAdapterTextureAdapter(BaseServingAdapter):
    """MV-Adapter multi-view consistent PBR texture adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="mv_adapter",
        model_repo="huanngzh/mv-adapter",
        role="texture_synthesis",
        min_vram_gb=24,
    )

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        res = max(8, min(128, int(params.get("resolution", 16))))
        frames = _decode_frames_input(inputs)

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            raw_maps = model(rgb)  # (1, 8, H, W)
            per_frame_mse = (
                float(((rgb - rgb.mean(dim=0, keepdim=True)) ** 2).mean().item())
                if rgb.shape[0] > 1
                else 0.0
            )
            psnr_db = (
                40.0 if per_frame_mse <= 1e-8 else float(min(60.0, -10.0 * np.log10(per_frame_mse)))
            )
            resized = torch.nn.functional.interpolate(
                raw_maps, size=(res, res), mode="bilinear", align_corners=False
            )[0].permute(1, 2, 0)
            albedo = torch.sigmoid(resized[..., :3])
            normal = torch.nn.functional.normalize(resized[..., 3:6], dim=-1, eps=1e-6)
            roughness = torch.sigmoid(resized[..., 6:7])
            metallic = torch.sigmoid(resized[..., 7:8])
            return self._mark_mock_output(
                {
                    "pbr_maps": {
                        "albedo": encode_ndarray(albedo.detach().cpu().numpy().astype(np.float32)),
                        "normal": encode_ndarray(normal.detach().cpu().numpy().astype(np.float32)),
                        "roughness": encode_ndarray(
                            roughness.detach().cpu().numpy().astype(np.float32)
                        ),
                        "metallic": encode_ndarray(
                            metallic.detach().cpu().numpy().astype(np.float32)
                        ),
                    },
                    "view_consistency_psnr_db": round(psnr_db, 4),
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        res = max(8, min(128, int(params.get("resolution", 16))))
        normal = np.zeros((res, res, 3), dtype=np.float32)
        normal[..., 2] = 1.0
        return {
            "pbr_maps": {
                "albedo": encode_ndarray(np.full((res, res, 3), 0.72, dtype=np.float32)),
                "normal": encode_ndarray(normal),
                "roughness": encode_ndarray(np.full((res, res, 1), 0.52, dtype=np.float32)),
                "metallic": encode_ndarray(np.zeros((res, res, 1), dtype=np.float32)),
            },
            "view_consistency_psnr_db": 31.0,
            "is_mock": True,
        }


class DeclothAdapter(BaseServingAdapter):
    """DeCloth layered garment decomposition + modesty base-layer completion adapter."""

    meta = AdapterMetadata(
        service_name="decloth",
        model_repo="dervgen/decloth-v1",
        role="layered_apparel_decomp",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "NonCommercial-Research"
    commercial_safe_alternative = "human_parsing"
    enforce_commercial_firewall = True

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        t = int(frames.shape[0])

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            mask_logits, underlayer_t = model(rgb)
            garment_masks = (torch.sigmoid(mask_logits[:, 0]) >= 0.5).to(torch.uint8)
            underlayer = underlayer_t[0].permute(1, 2, 0)
            return self._mark_mock_output(
                {
                    "garment_masks": encode_ndarray(garment_masks.detach().cpu().numpy()),
                    "underlayer_albedo": encode_ndarray(
                        underlayer.detach().cpu().numpy().astype(np.float32)
                    ),
                    "modesty_base_layer_preserved": True,
                    "frame_count": t,
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t, h, w = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
        return {
            "garment_masks": encode_ndarray(np.ones((t, h, w), dtype=np.uint8)),
            "underlayer_albedo": encode_ndarray(np.full((h, w, 3), 0.78, dtype=np.float32)),
            "modesty_base_layer_preserved": True,
            "frame_count": t,
            "is_mock": True,
        }


class CoutureSynthAdapter(BaseServingAdapter):
    """RFC 0120 / SYN-RFC-0073 part-aware couture hero synthesis adapter (PLAN-0195 PR-195-06)."""

    meta = AdapterMetadata(
        service_name="couture_synth",
        model_repo="microsoft/TRELLIS.2-4B",
        role="couture_hero_synthesis",
        min_vram_gb=16,
    )
    license_id = "MIT"
    requires_torch = False

    def _find_couture_weight_files(self) -> list[Path]:
        """Locate real non-empty couture weight checkpoints under env dir or CAS dir."""
        found: list[Path] = []
        search_dirs: list[Path] = []
        weights_dir = os.environ.get("SYNAPSE_COUTURE_WEIGHTS_DIR", "").strip()
        if weights_dir:
            wpath = Path(weights_dir).expanduser()
            if wpath.is_file() and wpath.suffix.lower() in _COUTURE_WEIGHT_EXTENSIONS:
                if wpath.stat().st_size > 0:
                    return [wpath]
            elif wpath.is_dir():
                search_dirs.append(wpath)
        cas_svc_dir = self.cas_dir / self.meta.service_name
        if cas_svc_dir.is_dir():
            search_dirs.append(cas_svc_dir)
        for root in search_dirs:
            for ext in _COUTURE_WEIGHT_EXTENSIONS:
                for cand in sorted(root.rglob(f"*{ext}")):
                    if cand.is_file() and not cand.name.startswith(".") and cand.stat().st_size > 0:
                        found.append(cand)
        if not found:
            cas_blob = self._find_weight_file()
            if cas_blob is not None and cas_blob.stat().st_size > 0:
                found.append(cas_blob)
        return found

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so couture worker/weights probes agree."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when a couture worker, native runner, or real weight files exist."""
        if os.environ.get("DERVGEN_RECON_WORKER_COUTURE_SYNTH", "").strip():
            return True
        if self._find_couture_weight_files():
            return True
        return self._base_runtime_ready()

    def _invoke_couture_worker(
        self,
        worker_cmd: str,
        inputs: dict[str, Any],
        params: dict[str, Any],
        weight_files: list[Path],
    ) -> dict[str, Any]:
        argv = shlex.split(worker_cmd)
        if not argv:
            raise ServiceWeightsUnavailableError(
                "ERR_MODEL_WEIGHTS_INVALID: empty DERVGEN_RECON_WORKER_COUTURE_SYNTH command."
            )
        req_payload = {
            "service": self.meta.service_name,
            "weights_files": [str(p) for p in weight_files],
            "inputs": inputs,
            "params": {k: v for k, v in params.items() if k != "worker_cmd"},
        }
        proc = subprocess.run(  # noqa: S603
            argv,
            input=json.dumps(req_payload),
            capture_output=True,
            text=True,
            timeout=float(params.get("worker_timeout_sec", 300.0)),
            check=False,
        )
        if proc.returncode != 0:
            raise ServiceWeightsUnavailableError(
                f"couture_synth isolated worker failed (rc={proc.returncode}): "
                f"{proc.stderr.strip()[:400]}"
            )
        try:
            out = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            raise ServiceWeightsUnavailableError(
                f"couture_synth isolated worker emitted invalid JSON: {exc}"
            ) from exc
        if not isinstance(out, dict):
            raise ServiceWeightsUnavailableError(
                "couture_synth isolated worker must return a JSON object."
            )
        return out

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import tempfile

        from synapse.couture.synth import CoutureSynthConfig, run_couture_synth

        from dervgen_serving.studio_adapters import ReconModelRunnerRegistry

        worker_cmd = os.environ.get("DERVGEN_RECON_WORKER_COUTURE_SYNTH", "").strip()
        weight_files = self._find_couture_weight_files()
        trellis2_runner = ReconModelRunnerRegistry.get_runner("trellis2")

        if not worker_cmd and not weight_files:
            raise ServiceWeightsUnavailableError(
                "couture_synth weights unavailable: materialize real .safetensors/.pt/.pth/.onnx "
                "checkpoints under SYNAPSE_COUTURE_WEIGHTS_DIR or CAS, or configure "
                "DERVGEN_RECON_WORKER_COUTURE_SYNTH."
            )

        roughness_grid: list[list[float]] | None = None
        part_roughness_grids_in: dict[str, list[list[float]]] | None = None
        upstream_meshes: dict[str, Any] | None = None
        inference_backend = ""
        if worker_cmd:
            worker_out = self._invoke_couture_worker(worker_cmd, inputs, params, weight_files)
            raw_r = worker_out.get("roughness_grid")
            if raw_r is not None:
                arr_r = np.asarray(decode_ndarray(raw_r), dtype=np.float32)
                if arr_r.ndim == 3:
                    arr_r = arr_r[..., 0]
                roughness_grid = arr_r.tolist()
            raw_grids = worker_out.get("roughness_grids") or worker_out.get("part_roughness_grids")
            if isinstance(raw_grids, dict):
                part_roughness_grids_in = {}
                for pid_k, g_val in raw_grids.items():
                    arr_g = np.asarray(decode_ndarray(g_val), dtype=np.float32)
                    if arr_g.ndim == 3:
                        arr_g = arr_g[..., 0]
                    part_roughness_grids_in[str(pid_k)] = arr_g.tolist()
            if "vertices" in worker_out and "faces" in worker_out:
                upstream_meshes = {
                    "vertices": np.asarray(
                        decode_ndarray(worker_out["vertices"]), dtype=np.float32
                    ),
                    "faces": np.asarray(decode_ndarray(worker_out["faces"]), dtype=np.int32),
                }
            elif isinstance(worker_out.get("part_meshes"), dict):
                upstream_meshes = {
                    "part_meshes": {
                        str(k): {
                            "vertices": np.asarray(decode_ndarray(v["vertices"]), dtype=np.float32),
                            "faces": np.asarray(decode_ndarray(v["faces"]), dtype=np.int32),
                        }
                        for k, v in worker_out["part_meshes"].items()
                        if isinstance(v, dict) and "vertices" in v and "faces" in v
                    }
                }
            inference_backend = "isolated_worker_couture_synth"
        elif weight_files and trellis2_runner is not None:
            model_dir = weight_files[0].parent
            gen_out = dict(trellis2_runner(model_dir, inputs, params))
            pbr_maps = gen_out.get("pbr_maps")
            if isinstance(pbr_maps, dict) and "roughness" in pbr_maps:
                arr_r = np.asarray(decode_ndarray(pbr_maps["roughness"]), dtype=np.float32)
                if arr_r.ndim == 3:
                    arr_r = arr_r[..., 0]
                roughness_grid = arr_r.tolist()
            if "vertices" in gen_out and "faces" in gen_out:
                upstream_meshes = {
                    "vertices": np.asarray(decode_ndarray(gen_out["vertices"]), dtype=np.float32),
                    "faces": np.asarray(decode_ndarray(gen_out["faces"]), dtype=np.int32),
                }
            inference_backend = "native_couture_trellis2"
        else:
            if self.allow_mock and params.get("allow_mock") is not False:
                return self._mark_mock_output(self._infer_synthetic(inputs, params))
            raise ServiceWeightsUnavailableError(
                "couture_synth inference runtime unavailable: checkpoint files exist, but no real "
                "couture inference worker (DERVGEN_RECON_WORKER_COUTURE_SYNTH) or native TRELLIS.2 "
                "runner is configured; refusing to stamp weights_loaded=True without a real "
                "forward pass (NEG-M88-03).",
                agent_fix_hint=(
                    "Configure DERVGEN_RECON_WORKER_COUTURE_SYNTH or register a real TRELLIS.2 "
                    "runner in ReconModelRunnerRegistry, or start serving with --allow-mock in tests."
                ),
            )

        from dervgen_serving.studio_adapters import (
            _allowed_input_roots_for_adapter,
            _resolve_safe_image_path,
            _resolve_safe_output_path,
        )

        raw_out_dir = params.get("out_dir")
        if raw_out_dir:
            out_dir = _resolve_safe_output_path(
                str(raw_out_dir),
                _allowed_input_roots_for_adapter(self.cas_dir),
                allow_temp_root=self.allow_mock,
            )
        else:
            out_dir = Path(tempfile.mkdtemp(prefix="couture_synth_"))
        raw_ref = str(inputs.get("ref") or params.get("ref") or "").strip()
        safe_ref = ""
        if raw_ref:
            if raw_ref.startswith(("http://", "https://")):
                from synapse.bridge.http_security import validate_safe_url

                validate_safe_url(raw_ref, allow_loopback=False)
                safe_ref = raw_ref
            elif Path(raw_ref).is_absolute() or ".." in Path(raw_ref).parts or "/" in raw_ref:
                safe_ref = str(
                    _resolve_safe_image_path(
                        raw_ref, _allowed_input_roots_for_adapter(self.cas_dir)
                    )
                )
            else:
                safe_ref = raw_ref
        res = run_couture_synth(
            CoutureSynthConfig(
                category=str(inputs.get("category") or params.get("category") or "blouse"),
                ref=safe_ref,
                out_dir=out_dir,
                asset_id=str(params.get("asset_id", "")),
                generator_backend=str(params.get("generator_backend", "trellis2_4b")),
                delight_enabled=bool(params.get("delight_enabled", True)),
                shoe_last_clearance_mm=float(params.get("shoe_last_clearance_mm", 1.8)),
                seed=int(params.get("seed", 42)),
                dry_run_contract=False,
                roughness_grid=roughness_grid,
                part_roughness_grids=part_roughness_grids_in,
                part_meshes=upstream_meshes,
            )
        )
        mikk_verified = bool(res.microsurface_report.get("mikk_t_space_verified", True))
        enriched_parts: list[dict[str, Any]] = []
        for part in res.parts:
            part_copy = dict(part)
            pid = str(part_copy.get("part_id", ""))
            part_micro = (
                part_copy["microsurface"] if isinstance(part_copy.get("microsurface"), dict) else {}
            )
            if pid and pid in res.part_roughness_grids:
                part_copy["roughness_grid"] = res.part_roughness_grids[pid]
            elif roughness_grid is not None:
                part_copy["roughness_grid"] = roughness_grid
            part_copy["mikk_t_space_verified"] = bool(
                part_micro.get("mikk_t_space_verified", mikk_verified)
            )
            if "tangent_normal_hf_energy" in part_micro:
                part_copy["tangent_normal_hf_energy"] = float(
                    part_micro["tangent_normal_hf_energy"]
                )
            enriched_parts.append(part_copy)

        payload_out: dict[str, Any] = {
            "asset_id": res.asset_id,
            "category": res.category,
            "parts": enriched_parts,
            "roughness_grids": res.part_roughness_grids,
            "mikk_t_space_verified": mikk_verified,
            "bridge_manifest": res.bridge_manifest,
            "microsurface_report": res.microsurface_report,
            "glb_path": res.glb_path,
            "texture_paths": res.texture_paths,
            "provenance": res.provenance,
            "weights_loaded": True,
            "is_mock": False,
            "inference_backend": inference_backend,
        }
        if roughness_grid is not None:
            payload_out["roughness_grid"] = roughness_grid
        return payload_out

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        import tempfile

        from synapse.couture.synth import CoutureSynthConfig, run_couture_synth

        out_dir = Path(str(params.get("out_dir") or tempfile.mkdtemp(prefix="couture_synth_mock_")))
        res = run_couture_synth(
            CoutureSynthConfig(
                category=str(inputs.get("category") or params.get("category") or "blouse"),
                ref=str(inputs.get("ref") or params.get("ref") or "mock_ref"),
                out_dir=out_dir,
                delight_enabled=bool(params.get("delight_enabled", True)),
                shoe_last_clearance_mm=float(params.get("shoe_last_clearance_mm", 1.8)),
                seed=int(params.get("seed", 42)),
                dry_run_contract=True,
            )
        )
        return {
            "asset_id": res.asset_id,
            "category": res.category,
            "parts": res.parts,
            "bridge_manifest": res.bridge_manifest,
            "microsurface_report": res.microsurface_report,
            "glb_path": res.glb_path,
            "texture_paths": res.texture_paths,
            "provenance": res.provenance,
            "weights_loaded": False,
            "is_mock": True,
        }


class MotionExtractAdapter(BaseServingAdapter):
    """RFC 0120 video-to-motion & WGP 2.1 performance extraction adapter (PLAN-0195 PR-195-06)."""

    meta = AdapterMetadata(
        service_name="motion_extract",
        model_repo="zju3dv/GVHMR",
        role="video_motion_extract",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "NonCommercial-Research"
    commercial_safe_alternative = "wham_comm"
    enforce_commercial_firewall = True
    requires_torch = False

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so worker-backed motion_extract reports ready consistently."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when GVHMR/motion worker is configured or base runtime/weights exist."""
        if (
            os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip()
            or os.environ.get("DERVGEN_RECON_WORKER_MOTION_EXTRACT", "").strip()
        ):
            return True
        return self._base_runtime_ready()

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        video_path = str(inputs.get("video_path") or "").strip()
        if not video_path or not os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip():
            raise ServiceWeightsUnavailableError(
                "motion_extract requires video_path and configured DERVGEN_RECON_WORKER_GVHMR worker."
            )
        from synapse.recon.motion_extract import MotionExtractionConfig, extract_video_motion

        from dervgen_serving.studio_adapters import (
            _allowed_input_roots_for_adapter,
            _resolve_safe_image_path,
        )

        safe_vpath = _resolve_safe_image_path(
            video_path, _allowed_input_roots_for_adapter(self.cas_dir)
        )
        res = extract_video_motion(
            str(safe_vpath),
            config=MotionExtractionConfig(
                backend=str(params.get("backend", "gvhmr")),  # type: ignore[arg-type]
                camera_mode=str(params.get("camera_mode", "auto")),  # type: ignore[arg-type]
                fps_override=float(params["fps"]) if params.get("fps") else None,
                apply_zero_slip_ik=bool(params.get("apply_zero_slip_ik", True)),
                allow_mock=False,
            ),
        )
        return {
            "fps": float(res.kinematics.fps),
            "frame_count": int(res.kinematics.frame_count),
            "joint_names": list(res.kinematics.joint_names),
            "skeleton_convention": res.kinematics.skeleton_convention,
            "weights_loaded": True,
            "is_mock": False,
        }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        fps = float(params.get("fps", 60.0))
        frames = int(params.get("frame_count", 60))
        return {
            "fps": fps,
            "frame_count": frames,
            "joint_names": ["pelvis", "l_foot", "r_foot"],
            "skeleton_convention": "smplx_65",
            "weights_loaded": False,
            "is_mock": True,
        }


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
    def _has_mediapipe_face_mesh() -> bool:
        try:
            if importlib.util.find_spec("mediapipe") is None:
                return False
            mp = importlib.import_module("mediapipe")
            return hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh")
        except Exception:
            return False

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so MediaPipe/worker readiness is surfaced uniformly."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when native MediaPipe FaceMesh, worker, runner, or CAS weights exist."""
        if self._has_mediapipe_face_mesh():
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
        image_uri = str(inputs.get("image_uri") or inputs.get("image_path") or "").strip()
        if not image_uri:
            raise ValueError(
                "ERR_UNSAFE_IMAGE_PATH: face_landmark_ba requires image_uri/image_path."
            )
        safe_path = self._resolve_safe_image(image_uri)
        try:
            import mediapipe as mp  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ServiceWeightsUnavailableError(
                "mediapipe package not installed for face_landmark_ba live inference."
            ) from exc
        if not hasattr(mp, "solutions") or not hasattr(mp.solutions, "face_mesh"):
            raise ServiceWeightsUnavailableError("mediapipe face_mesh backend unavailable.")
        from PIL import Image

        img = np.asarray(Image.open(safe_path).convert("RGB"))
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True, max_num_faces=1, refine_landmarks=True
        ) as fm:
            res = fm.process(img)
        if not res.multi_face_landmarks:
            raise ServiceWeightsUnavailableError("No face detected in image for face_landmark_ba.")
        lms = [
            [float(lm.x), float(lm.y), float(lm.z)] for lm in res.multi_face_landmarks[0].landmark
        ]
        return {
            "landmarks_478": lms,
            "license_id": "Apache-2.0",
            "commercial_allowed": True,
            "weights_loaded": True,
            "is_mock": False,
            "inference_backend": "mediapipe_face_mesh",
        }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        return {
            "landmarks_478": [[0.5, 0.5, 0.0]] * 68,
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
    "dinov2_embed": Dinov2EmbedAdapter,
    "arcface_r100": ArcfaceR100Adapter,
}


def _ensure_studio_adapters_registered() -> None:
    if (
        "trellis2" in _ADAPTER_CLASSES
        and "face_parsing" in _ADAPTER_CLASSES
        and "wan4_open" in _ADAPTER_CLASSES
    ):
        return
    from dervgen_serving.studio_adapters import (
        FACE_TEX_ADAPTER_CLASSES,
        STUDIO_ADAPTER_CLASSES,
    )

    _ADAPTER_CLASSES.update(STUDIO_ADAPTER_CLASSES)
    _ADAPTER_CLASSES.update(FACE_TEX_ADAPTER_CLASSES)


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
    from dervgen_serving.studio_adapters import Base3DModelAdapter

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


__all__ = [
    "AdapterMetadata",
    "ArcfaceR100Adapter",
    "BaseServingAdapter",
    "BuddiAdapter",
    "CoutureSynthAdapter",
    "DeclothAdapter",
    "Dinov2EmbedAdapter",
    "FaceLandmarkBaAdapter",
    "GvhmrAdapter",
    "HamerAdapter",
    "HumanParsingAdapter",
    "MotionExtractAdapter",
    "MultiHmrAdapter",
    "MvAdapterTextureAdapter",
    "RunnerCallable",
    "SAM2Adapter",
    "ServiceWeightsUnavailableError",
    "SmirkAdapter",
    "TrellisAdapter",
    "UnirigAdapter",
    "WhamAdapter",
    "build_adapter_module",
    "build_default_adapters",
    "export_reference_checkpoint",
    "get_adapter",
    "validate_strict_state_dict",
]
