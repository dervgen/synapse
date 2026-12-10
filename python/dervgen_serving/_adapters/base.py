"""Service adapters for RFC 0060 / RFC 0093 / RFC 0094 model inference services."""

from __future__ import annotations

import importlib
import importlib.util
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from dervgen_serving.cas import resolve_cas_blob, resolve_cas_dir
from dervgen_serving.neural_models import (
    build_adapter_module,
    validate_strict_state_dict,
)
from dervgen_serving.schemas import (
    decode_ndarray,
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
    "face_morph_edit": "experimental_proxy",
    "clip_embed": "production_ready",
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
    _model_handle: Any = None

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
        self._model_handle = None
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
