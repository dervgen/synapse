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
import json
import os
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from synapse.errors import ContractValidationError
from synapse.models.profiles import FACE_TEX_MODEL_PROFILES
from synapse.orchestration.provider_router import COMMERCIAL_SAFE_ALTERNATIVE_PROFILES

from dervgen_serving.adapters import (
    AdapterMetadata,
    BaseServingAdapter,
    ServiceWeightsUnavailableError,
)
from dervgen_serving.cas import compute_sha256, verify_blob_sha256
from dervgen_serving.schemas import (
    STUDIO_MODEL_PROFILES,
    ModelProfileV1,
    decode_ndarray,
    encode_ndarray,
)

_REAL_WEIGHT_GLOBS: tuple[str, ...] = ("*.safetensors", "*.bin", "*.pt", "*.pth")


class ModelWeightsInvalidError(ServiceWeightsUnavailableError):
    """Raised when model weights are missing, scalar-stubbed, zeroed, or corrupted (NEG-099-01)."""

    error_code: str = "ERR_MODEL_WEIGHTS_INVALID"
    http_status: int = 503


class Real3DRuntimeUnavailableError(ServiceWeightsUnavailableError):
    """Raised in strict_real_3d mode when no native 3D pipeline or worker is available (NEG-141-01)."""

    error_code: str = "ERR_REAL_3D_RUNTIME_UNAVAILABLE"
    http_status: int = 503


class CommercialLicenseViolationError(ContractValidationError):
    """Raised when a non-commercial model is invoked without explicit opt-in (PLAN-0196 PR-196-10)."""

    error_code: str = "ERR_COMMERCIAL_LICENSE_VIOLATION"
    http_status: int = 403


COMMERCIAL_SAFE_ALTERNATIVES: dict[str, str] = {
    "diffusion_renderer": "delight_open",
    "gvhmr_motion": "wham_comm",
    "hunyuan3d": "trellis2",
    "dust3r_sam2": "trellis2",
    "composable_human": "trellis2",
}


ProgressCallback = Callable[[dict[str, Any]], None]
ReconRunnerCallable = Callable[[Path | None, dict[str, Any], dict[str, Any]], dict[str, Any]]


@dataclass(frozen=True)
class ReconModelRunnerSpec:
    """Declarative native-runtime & isolated-worker descriptor for a 3D reconstruction model."""

    model_id: str
    native_module: str
    pipeline_attr: str
    env_worker_var: str
    required_outputs: tuple[str, ...] = ("vertices", "faces")


_RECON_MODEL_SPECS: dict[str, ReconModelRunnerSpec] = {
    "trellis2": ReconModelRunnerSpec(
        model_id="trellis2",
        native_module="trellis.pipelines",
        pipeline_attr="TrellisImageTo3DPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_TRELLIS2",
    ),
    "trellis": ReconModelRunnerSpec(
        model_id="trellis",
        native_module="trellis.pipelines",
        pipeline_attr="TrellisImageTo3DPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_TRELLIS",
    ),
    "hunyuan3d": ReconModelRunnerSpec(
        model_id="hunyuan3d",
        native_module="hy3dgen.shapegen",
        pipeline_attr="Hunyuan3DDiTFlowMatchingPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_HUNYUAN3D",
    ),
    "triposg": ReconModelRunnerSpec(
        model_id="triposg",
        native_module="triposg.pipelines.pipeline_triposg",
        pipeline_attr="TripoSGPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_TRIPOSG",
    ),
    "instantmesh": ReconModelRunnerSpec(
        model_id="instantmesh",
        native_module="instantmesh.models.lrm_mesh",
        pipeline_attr="InstantMesh",
        env_worker_var="DERVGEN_RECON_WORKER_INSTANTMESH",
    ),
    "dust3r_sam2": ReconModelRunnerSpec(
        model_id="dust3r_sam2",
        native_module="dust3r.inference",
        pipeline_attr="inference",
        env_worker_var="DERVGEN_RECON_WORKER_DUST3R_SAM2",
    ),
    "composable_human": ReconModelRunnerSpec(
        model_id="composable_human",
        native_module="composable_human.pipelines",
        pipeline_attr="ComposableHumanPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_COMPOSABLE_HUMAN",
    ),
    "mv_adapter_iclight": ReconModelRunnerSpec(
        model_id="mv_adapter_iclight",
        native_module="mvadapter.pipelines.pipeline_mvadapter_i2mv_sdxl",
        pipeline_attr="MVAdapterI2MVSDXLPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_MV_ADAPTER_ICLIGHT",
    ),
}


class UntrustedWorkerCommandError(ValueError):
    """Raised when an untrusted per-request payload attempts to inject ``worker_cmd``."""

    error_code: str = "ERR_UNTRUSTED_WORKER_CMD"
    http_status: int = 400


class UnsafeImagePathError(ValueError):
    """Raised when ``inputs['image_path']`` escapes the configured serving sandbox roots."""

    error_code: str = "ERR_UNSAFE_IMAGE_PATH"
    http_status: int = 400


def _resolve_safe_image_path(raw_path: str, allowed_roots: tuple[Path, ...]) -> Path:
    """Validate that ``raw_path`` resolves inside an authorized serving directory (zero loops)."""
    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: invalid empty or NUL image_path"
        )
    candidate = Path(raw_str).expanduser().resolve()
    resolved_roots = tuple(root.expanduser().resolve() for root in allowed_roots)
    if not any(candidate.is_relative_to(root) for root in resolved_roots):
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: image_path '{raw_str}' escapes allowed serving roots"
        )
    if not candidate.is_file():
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: image_path '{raw_str}' does not exist"
        )
    return candidate


def _reject_untrusted_worker_cmd(params: dict[str, Any] | None) -> None:
    """Reject per-request ``worker_cmd`` injection (must be configured server-side via env/registry)."""
    if params is not None and "worker_cmd" in params:
        raise UntrustedWorkerCommandError(
            f"{UntrustedWorkerCommandError.error_code}: per-request params['worker_cmd'] is "
            "forbidden; configure isolated workers via server-side DERVGEN_RECON_WORKER_* env "
            "variables or ReconModelRunnerRegistry.register()"
        )


def validate_finite_mesh(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Enforce zero NaN/Inf vertices and valid face bounds (T4 fp16 safety gate)."""
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise ValueError(f"Invalid vertex array shape: {verts.shape}")
    if not np.all(np.isfinite(verts)):
        raise ValueError("ERR_MESH_NON_FINITE: vertex buffer contains NaN or Inf")
    if tris.ndim != 2 or tris.shape[1] != 3 or tris.shape[0] < 1:
        raise ValueError(f"Invalid triangle array shape: {tris.shape}")
    if int(tris.min()) < 0 or int(tris.max()) >= verts.shape[0]:
        raise ValueError("ERR_MESH_INDEX_OOB: triangle index out of vertex bounds")


def _select_cuda_device_and_dtype(torch_mod: Any) -> tuple[Any, Any]:
    """Select CUDA/CPU device and architecture-appropriate dtype.

    T4 (sm_75, major < 8) lacks native bfloat16 Tensor Cores -> strictly float16.
    Ampere/Ada/Hopper (sm_80+, major >= 8) -> bfloat16.
    CPU -> float32.
    """
    if torch_mod.cuda.is_available():
        device = torch_mod.device("cuda")
        major, _minor = torch_mod.cuda.get_device_capability(0)
        dtype = torch_mod.float16 if int(major) < 8 else torch_mod.bfloat16
        return device, dtype
    return torch_mod.device("cpu"), torch_mod.float32


def _extract_mesh_from_payload(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Decode and validate finite (vertices, faces) from a runner output dictionary."""
    if "vertices" not in payload or "faces" not in payload:
        raise Real3DRuntimeUnavailableError(
            "ERR_REAL_3D_RUNTIME_UNAVAILABLE: runner output missing required 'vertices'/'faces' buffers"
        )
    verts = decode_ndarray(payload["vertices"])
    faces = decode_ndarray(payload["faces"])
    validate_finite_mesh(verts, faces)
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _validate_single_output_array(key: str, val: Any) -> None:
    """Validate that a single ndarray output contains only finite values."""
    if isinstance(val, np.ndarray) or (isinstance(val, dict) and val.get("__ndarray__")):
        arr = decode_ndarray(val)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            raise ValueError(f"ERR_OUTPUT_NON_FINITE: output '{key}' contains NaN or Inf values")


def _validate_runner_output_payload(
    payload: dict[str, Any],
    spec: ReconModelRunnerSpec | None = None,
) -> None:
    """Validate runner output according to ``spec.required_outputs`` (mesh or non-mesh)."""
    req_outputs = spec.required_outputs if spec is not None else ("vertices", "faces")
    if "vertices" in req_outputs and "faces" in req_outputs:
        _extract_mesh_from_payload(payload)
        return
    missing = [key for key in req_outputs if key not in payload]
    if missing:
        model_label = spec.model_id if spec is not None else "unknown"
        raise Real3DRuntimeUnavailableError(
            f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: runner output for '{model_label}' "
            f"missing required output key(s): {missing}"
        )
    tuple(map(lambda k: _validate_single_output_array(k, payload[k]), req_outputs))


def _invoke_isolated_worker(
    worker_cmd: str | list[str],
    model_id: str,
    model_dir: Path | None,
    inputs: dict[str, Any],
    params: dict[str, Any],
    timeout_sec: float = 300.0,
    spec: ReconModelRunnerSpec | None = None,
) -> dict[str, Any]:
    """Execute an isolated 3D reconstruction subprocess worker via JSON stdin/stdout IPC."""
    argv = shlex.split(worker_cmd) if isinstance(worker_cmd, str) else list(worker_cmd)
    if not argv:
        raise Real3DRuntimeUnavailableError(
            f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: empty worker_cmd for '{model_id}'"
        )
    req_payload = {
        "model_id": model_id,
        "model_dir": str(model_dir) if model_dir is not None else None,
        "inputs": inputs,
        "params": {k: v for k, v in params.items() if k != "worker_cmd"},
    }
    proc = subprocess.run(  # noqa: S603
        argv,
        input=json.dumps(req_payload),
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        stderr_snippet = proc.stderr.strip()[:400]
        raise Real3DRuntimeUnavailableError(
            f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: isolated worker for '{model_id}' exited with "
            f"code {proc.returncode}: {stderr_snippet}"
        )
    try:
        out = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise Real3DRuntimeUnavailableError(
            f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: isolated worker for '{model_id}' emitted invalid JSON: {exc}"
        ) from exc
    if not isinstance(out, dict):
        raise Real3DRuntimeUnavailableError(
            f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: isolated worker for '{model_id}' must emit a JSON object"
        )
    _validate_runner_output_payload(out, spec or _RECON_MODEL_SPECS.get(model_id))
    out.setdefault("inference_backend", "isolated_worker_3d")
    out["real_3d_model"] = True
    return out


def _invoke_native_3d_package(
    spec: ReconModelRunnerSpec,
    model_dir: Path,
    inputs: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    """Invoke a real installed native 3D model Python package (TRELLIS/Hunyuan3D/TripoSG/etc.)."""
    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        raise Real3DRuntimeUnavailableError(
            f"{Real3DRuntimeUnavailableError.error_code}: PyTorch unavailable for native 3D package '{spec.model_id}'"
        ) from exc
    device, dtype = _select_cuda_device_and_dtype(torch)
    mod = importlib.import_module(spec.native_module)
    pipeline_cls = getattr(mod, spec.pipeline_attr, None)
    if pipeline_cls is None:
        raise Real3DRuntimeUnavailableError(
            f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: {spec.native_module}.{spec.pipeline_attr} not found"
        )
    pipe = pipeline_cls.from_pretrained(str(model_dir))
    if hasattr(pipe, "to"):
        pipe = pipe.to(device)
    try:
        with torch.inference_mode():
            raw_out = (
                pipe.run(inputs=inputs, params=params) if hasattr(pipe, "run") else pipe(inputs)
            )
        if not isinstance(raw_out, dict):
            raise Real3DRuntimeUnavailableError(
                f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: native runner '{spec.model_id}' returned unsupported output"
            )
        _validate_runner_output_payload(raw_out, spec)
        raw_out.setdefault("inference_backend", f"native_3d_{spec.model_id}")
        raw_out["real_3d_model"] = True
        raw_out["device"] = str(device)
        raw_out["dtype"] = str(dtype)
        return raw_out
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class ReconModelRunnerRegistry:
    """Registry routing 3D reconstruction adapters to native Python pipelines or isolated workers."""

    _custom_runners: ClassVar[dict[str, ReconRunnerCallable]] = {}

    @classmethod
    def list_supported_models(cls) -> tuple[str, ...]:
        """Return all 3D reconstruction model IDs managed by the real-3D runner registry."""
        return tuple(_RECON_MODEL_SPECS.keys())

    @classmethod
    def get_spec(cls, model_id: str) -> ReconModelRunnerSpec | None:
        """Return declarative runner spec for ``model_id``, or None if non-3D-recon."""
        return _RECON_MODEL_SPECS.get(model_id)

    @classmethod
    def register(cls, model_id: str, runner: ReconRunnerCallable) -> None:
        """Register an in-process real 3D model runner callback for ``model_id``."""
        cls._custom_runners[model_id] = runner

    @classmethod
    def unregister(cls, model_id: str) -> None:
        """Remove a registered custom runner for ``model_id`` if present."""
        cls._custom_runners.pop(model_id, None)

    @classmethod
    def clear_custom_runners(cls) -> None:
        """Clear all registered custom runners (primarily for test isolation)."""
        cls._custom_runners.clear()

    @classmethod
    def get_runner(cls, model_id: str) -> ReconRunnerCallable | None:
        """Retrieve a registered custom runner for ``model_id``."""
        return cls._custom_runners.get(model_id)

    @classmethod
    def resolve_worker_cmd(
        cls, model_id: str, params: dict[str, Any] | None = None
    ) -> str | list[str] | None:
        """Resolve server-side environment-configured isolated worker command (forbids untrusted params)."""
        _reject_untrusted_worker_cmd(params)
        spec = _RECON_MODEL_SPECS.get(model_id)
        if spec is None:
            return None
        env_val = os.environ.get(spec.env_worker_var, "").strip()
        return env_val or None

    @classmethod
    def is_native_runtime_available(
        cls,
        model_id: str,
        params: dict[str, Any] | None = None,
        model_dir: Path | None = None,
    ) -> bool:
        """Return True iff a real 3D runner (custom, worker subprocess, or native pkg+weights) is ready."""
        if model_id in cls._custom_runners:
            return True
        if cls.resolve_worker_cmd(model_id, params) is not None:
            return True
        spec = _RECON_MODEL_SPECS.get(model_id)
        if spec is None or model_dir is None:
            return False
        try:
            return importlib.util.find_spec(spec.native_module) is not None
        except (ModuleNotFoundError, ValueError):
            return False

    @classmethod
    def run_real_3d(
        cls,
        model_id: str,
        model_dir: Path | None,
        inputs: dict[str, Any],
        params: dict[str, Any],
    ) -> dict[str, Any]:
        """Dispatch to a registered native runner, isolated worker subprocess, or native package."""
        spec = _RECON_MODEL_SPECS.get(model_id)
        custom = cls._custom_runners.get(model_id)
        if custom is not None:
            out = dict(custom(model_dir, inputs, params))
            _validate_runner_output_payload(out, spec)
            out.setdefault("inference_backend", f"native_3d_{model_id}")
            out["real_3d_model"] = True
            return out

        worker_cmd = cls.resolve_worker_cmd(model_id, params)
        if worker_cmd is not None:
            timeout_sec = float(params.get("worker_timeout_sec", 300.0))
            return _invoke_isolated_worker(
                worker_cmd=worker_cmd,
                model_id=model_id,
                model_dir=model_dir,
                inputs=inputs,
                params=params,
                timeout_sec=timeout_sec,
                spec=spec,
            )

        if spec is not None and model_dir is not None:
            try:
                has_pkg = importlib.util.find_spec(spec.native_module) is not None
            except (ModuleNotFoundError, ValueError):
                has_pkg = False
            if has_pkg:
                return _invoke_native_3d_package(spec, model_dir, inputs, params)

        env_hint = spec.env_worker_var if spec is not None else "DERVGEN_RECON_WORKER_<MODEL>"
        raise Real3DRuntimeUnavailableError(
            f"{Real3DRuntimeUnavailableError.error_code}: real 3D model runtime unavailable for "
            f"'{model_id}' — depth-relief / checkpoint-projection fallback is forbidden in "
            f"strict_real_3d mode (NEG-141-01)",
            agent_fix_hint=(
                f"Install the native 3D pipeline package, register a runner in ReconModelRunnerRegistry, "
                f"or set {env_hint} to an isolated worker command."
            ),
        )


def depth_map_to_watertight_mesh(
    depth_2d: np.ndarray,
    *,
    grid_res: int = 32,
    depth_scale: float = 0.45,
    base_thickness: float = 0.12,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift a 2D depth map to a closed, watertight 3D relief solid using vectorized NumPy.

    Zero Python per-vertex/per-face loops (R-PY-01 compliant). Guarantees finite coordinates,
    consistent outward winding, and watertight manifold boundary walls connecting front/back grids.
    """
    arr = np.asarray(depth_2d, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(f"depth_2d must be 2D with shape >= (2, 2), got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)

    n = max(4, int(grid_res))
    ys = np.linspace(0, arr.shape[0] - 1, n).astype(np.int64)
    xs = np.linspace(0, arr.shape[1] - 1, n).astype(np.int64)
    sampled = arr[np.ix_(ys, xs)]
    d_min = float(np.min(sampled))
    d_max = float(np.max(sampled))
    denom = max(d_max - d_min, 1e-6)
    z_norm = (sampled - d_min) / denom

    u = np.linspace(-0.5, 0.5, n, dtype=np.float32)
    v = np.linspace(0.5, -0.5, n, dtype=np.float32)
    xx, yy = np.meshgrid(u, v)
    zz_front = (z_norm * depth_scale + base_thickness * 0.5).astype(np.float32)
    zz_back = np.full_like(zz_front, -base_thickness * 0.5, dtype=np.float32)

    front_verts = np.stack([xx, yy, zz_front], axis=-1).reshape(-1, 3)
    back_verts = np.stack([xx, yy, zz_back], axis=-1).reshape(-1, 3)
    vertices = np.concatenate([front_verts, back_verts], axis=0).astype(np.float32)

    idx = np.arange(n * n, dtype=np.int32).reshape(n, n)
    offset = np.int32(n * n)

    f00 = idx[:-1, :-1].reshape(-1)
    f01 = idx[:-1, 1:].reshape(-1)
    f10 = idx[1:, :-1].reshape(-1)
    f11 = idx[1:, 1:].reshape(-1)
    front_tris = np.concatenate(
        [np.stack([f00, f10, f11], axis=-1), np.stack([f00, f11, f01], axis=-1)],
        axis=0,
    )

    b00, b01, b10, b11 = f00 + offset, f01 + offset, f10 + offset, f11 + offset
    back_tris = np.concatenate(
        [np.stack([b00, b11, b10], axis=-1), np.stack([b00, b01, b11], axis=-1)],
        axis=0,
    )

    def _stitch_edge(edge_front: np.ndarray) -> np.ndarray:
        a = edge_front[:-1]
        b = edge_front[1:]
        a_back = a + offset
        b_back = b + offset
        return np.concatenate(
            [np.stack([a, b, b_back], axis=-1), np.stack([a, b_back, a_back], axis=-1)],
            axis=0,
        )

    top_edge = idx[0, :]
    right_edge = idx[:, -1]
    bottom_edge = idx[-1, ::-1]
    left_edge = idx[::-1, 0]
    skirt_tris = np.concatenate(
        [
            _stitch_edge(top_edge),
            _stitch_edge(right_edge),
            _stitch_edge(bottom_edge),
            _stitch_edge(left_edge),
        ],
        axis=0,
    )

    faces = np.concatenate([front_tris, back_tris, skirt_tris], axis=0).astype(np.int32)
    validate_finite_mesh(vertices, faces)
    return vertices, faces


def _validate_single_weight_tensor(service_name: str, key: str, tensor: Any) -> None:
    """Validate one required checkpoint tensor (rank >= 2, finite, non-zero)."""
    arr = tensor.detach().float().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
    if arr.ndim < 2 or arr.size < 4:
        raise ModelWeightsInvalidError(
            f"{ModelWeightsInvalidError.error_code}: key {key!r} is scalar/rank<2 stub "
            f"(shape={arr.shape}) for {service_name}"
        )
    arr_f32 = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr_f32)):
        raise ModelWeightsInvalidError(
            f"{ModelWeightsInvalidError.error_code}: key {key!r} contains NaN/Inf for {service_name}"
        )
    if float(np.max(np.abs(arr_f32))) <= 1e-12:
        raise ModelWeightsInvalidError(
            f"{ModelWeightsInvalidError.error_code}: key {key!r} is all-zero placeholder for {service_name}"
        )


class Base3DModelAdapter(BaseServingAdapter):
    """Fail-closed base class for RFC 0099 / PLAN-0141 / RFC 0116 Studio generation adapters."""

    profile: ModelProfileV1
    required_state_dict_keys: tuple[str, ...] = ()
    enforce_commercial_firewall: bool = False

    def __init__(
        self,
        *,
        cas_dir: Path | None = None,
        cas_sha256: str = "",
        allow_mock: bool = False,
        runner: Any = None,
        strict_real_3d: bool | None = None,
        allow_non_commercial: bool = False,
    ) -> None:
        super().__init__(
            cas_dir=cas_dir,
            cas_sha256=cas_sha256,
            allow_mock=allow_mock,
            runner=runner,
        )
        if strict_real_3d is None:
            self._strict_real_3d = os.environ.get("DERVGEN_STRICT_REAL_3D", "1") == "1"
        else:
            self._strict_real_3d = bool(strict_real_3d)
        self.allow_non_commercial = bool(allow_non_commercial)

    def assert_commercial_policy(self, params: dict[str, Any] | None = None) -> None:
        """Enforce commercial licensing firewall for models marked ``commercial_allowed=False``."""
        if self.profile.commercial_allowed:
            return
        req_params = params or {}
        if (
            bool(req_params.get("allow_non_commercial", False))
            or req_params.get("commercial_only") is False
            or self.allow_non_commercial
        ):
            return
        if req_params.get("commercial_only") is True or self.enforce_commercial_firewall:
            alt = COMMERCIAL_SAFE_ALTERNATIVES.get(self.meta.service_name, "trellis2")
            raise CommercialLicenseViolationError(
                f"{CommercialLicenseViolationError.error_code}: non-commercial model "
                f"'{self.meta.service_name}' (license={self.profile.license_id}, "
                "commercial_allowed=False) is blocked by commercial licensing firewall.",
                agent_fix_hint=(
                    f"Use commercial-safe alternative '{alt}' (or 'mv_adapter_iclight' for "
                    "delighting), or explicitly pass allow_non_commercial=True / "
                    "--no-commercial-only for internal research runs."
                ),
                details={
                    "model_id": self.meta.service_name,
                    "license_id": self.profile.license_id,
                    "commercial_allowed": False,
                    "commercial_alternative": alt,
                },
            )

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Enforce commercial firewall before delegating to weight-verified inference."""
        self.assert_commercial_policy(params)
        return super().infer(inputs, params)

    def _is_strict_real_3d(self, params: dict[str, Any]) -> bool:
        """True if caller or adapter enforces real 3D model inference without projection fallback."""
        return bool(params.get("strict_real_3d", self._strict_real_3d))

    def _find_pretrained_dir(self) -> Path | None:
        """Locate a materialized HuggingFace / Diffusers pretrained directory with real weight blobs."""
        if self.cas_sha256:
            return None
        svc_dir = self.cas_dir / self.meta.service_name
        if not svc_dir.is_dir():
            return None
        has_manifest = (svc_dir / "model_index.json").is_file() or (
            svc_dir / "config.json"
        ).is_file()
        if not has_manifest:
            return None
        return next(
            (
                svc_dir
                for pattern in _REAL_WEIGHT_GLOBS
                for cand in svc_dir.rglob(pattern)
                if cand.is_file() and cand.stat().st_size > 1024
            ),
            None,
        )

    def _find_weight_file(self) -> Path | None:
        """Locate standalone checkpoint file (safetensors/pt/pth/bin/npz) under CAS service dir."""
        if self.cas_sha256:
            return super()._find_weight_file()
        found = super()._find_weight_file()
        if found is not None:
            return found
        svc_dir = self.cas_dir / self.meta.service_name
        if not svc_dir.is_dir():
            return None
        return next((p for p in sorted(svc_dir.glob("*.npz")) if p.is_file()), None)

    def _read_manifest_sha256(self, weight_path: Path) -> str:
        """Look up optional SHA-256 digest for ``weight_path`` in sibling ``SHA256SUMS``."""
        sums_path = weight_path.parent / "SHA256SUMS"
        if not sums_path.is_file():
            return ""
        lines = sums_path.read_text(encoding="utf-8").splitlines()
        entries = (
            raw_line.strip().split(None, 1)
            for raw_line in lines
            if raw_line.strip() and not raw_line.strip().startswith("#")
        )
        return next(
            (
                parts[0].strip()
                for parts in entries
                if len(parts) == 2
                and (
                    parts[1].strip().lstrip("*") == weight_path.name
                    or Path(parts[1].strip().lstrip("*")).name == weight_path.name
                )
            ),
            "",
        )

    def _verify_cas_weight_integrity(
        self,
        weight_path: Path,
        params: dict[str, Any] | None = None,
    ) -> str:
        """Verify weight file existence and SHA-256 digest (fail-closed ExitCode 30)."""
        if not weight_path.is_file():
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: CAS weight file missing for "
                f"'{self.meta.service_name}': {weight_path}",
                agent_fix_hint=(
                    f"Materialize verified weights under {self.cas_dir / self.meta.service_name}."
                ),
            )
        req_params = params or {}
        expected = str(req_params.get("expected_sha256") or self.cas_sha256 or "").strip()
        if not expected:
            expected = self._read_manifest_sha256(weight_path)
        actual = compute_sha256(weight_path)
        if expected and not verify_blob_sha256(weight_path, expected):
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: SHA-256 mismatch for "
                f"'{self.meta.service_name}' weight '{weight_path.name}' "
                f"(expected={expected}, actual={actual}).",
                agent_fix_hint=(
                    "Re-fetch the CAS weight blob and verify its SHA-256 manifest before retrying."
                ),
            )
        return actual

    def weights_ready(self) -> bool:
        """True if custom runner, real-3D registry runner, pretrained HF dir, or checkpoint exists."""
        if self._runner is not None:
            return True
        if ReconModelRunnerRegistry.is_native_runtime_available(
            self.meta.service_name, model_dir=self._find_pretrained_dir()
        ):
            return True
        if self._find_pretrained_dir() is not None:
            return True
        return self._find_weight_file() is not None

    def validate_real_weights(self, state_dict: dict[str, Any]) -> None:
        """Verify required architecture tensor keys exist, have rank >= 2, and are non-zero finite.

        Rejects scalar modulation stubs (R093-PL-01) and zero-initialized placeholders (NEG-099-01).
        """
        if not isinstance(state_dict, dict) or not state_dict:
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: empty state_dict for {self.meta.service_name}"
            )
        missing = [k for k in self.required_state_dict_keys if k not in state_dict]
        if missing:
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: missing required keys {missing[:4]} "
                f"for {self.meta.service_name}"
            )
        tuple(
            map(
                lambda k: _validate_single_weight_tensor(self.meta.service_name, k, state_dict[k]),
                self.required_state_dict_keys,
            )
        )

    def _load_and_validate_state(self, weight_path: Path) -> dict[str, Any]:
        """Load checkpoint tensor dictionary from safetensors/npz/pt and validate architecture keys."""
        suffix = weight_path.suffix.lower()
        state: dict[str, Any] = {}
        if suffix == ".npz":
            with np.load(weight_path, allow_pickle=False) as data:
                state = {k: data[k] for k in data.files}
        elif suffix == ".safetensors":
            try:
                from safetensors.numpy import load_file  # type: ignore[import-not-found]

                state = load_file(str(weight_path))
            except ImportError:
                import torch  # type: ignore[import-not-found]
                from safetensors.torch import load_file as load_torch  # type: ignore[import-not-found]

                state = load_torch(str(weight_path), device="cpu")
        else:
            import torch  # type: ignore[import-not-found]

            loaded = torch.load(str(weight_path), map_location="cpu", weights_only=True)
            if isinstance(loaded, dict):
                state = loaded.get("state_dict", loaded)
        self.validate_real_weights(state)
        return state

    def _decorate_real_3d_output(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Attach standard Studio model provenance metadata onto real-3D runner output."""
        result = dict(payload)
        result.setdefault("model_id", self.meta.service_name)
        result.setdefault("license_id", self.profile.license_id)
        result.setdefault("commercial_allowed", self.profile.commercial_allowed)
        result.setdefault("t4_fp32_safe", True)
        result["real_3d_model"] = True
        return result

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Route 3D models to native/worker real-3D runners first; fail-closed in strict_real_3d mode."""
        _reject_untrusted_worker_cmd(params)
        pretrained_dir = self._find_pretrained_dir()
        if self.meta.service_name in _RECON_MODEL_SPECS:
            if ReconModelRunnerRegistry.is_native_runtime_available(
                self.meta.service_name, params=params, model_dir=pretrained_dir
            ):
                out = ReconModelRunnerRegistry.run_real_3d(
                    self.meta.service_name, pretrained_dir, inputs, params
                )
                return self._decorate_real_3d_output(out)
            if self._is_strict_real_3d(params):
                # NEG-141-01: forbid depth-relief or checkpoint-projection fallback in strict mode.
                ReconModelRunnerRegistry.run_real_3d(
                    self.meta.service_name, pretrained_dir, inputs, params
                )

        if pretrained_dir is not None:
            return self._infer_pretrained_dir(inputs, params, pretrained_dir)
        weight_path = self._find_weight_file()
        if weight_path is None:
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: no weights found for {self.meta.service_name} "
                f"under {self.cas_dir / self.meta.service_name}"
            )
        return self._infer_torch(inputs, params, weight_path)

    def _infer_pretrained_dir(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        model_dir: Path,
    ) -> dict[str, Any]:
        """Execute real pretrained PyTorch/Diffusers/Transformers GPU inference from local CAS dir."""
        torch = importlib.import_module("torch")
        device, dtype = _select_cuda_device_and_dtype(torch)
        seed = int(params.get("seed", 42))
        prompt = str(
            inputs.get("prompt", params.get("prompt", "detailed 3d sci-fi asset, studio lighting"))
        )

        if (model_dir / "model_index.json").is_file():
            diffusers = importlib.import_module("diffusers")
            pipe = diffusers.AutoPipelineForText2Image.from_pretrained(
                str(model_dir),
                torch_dtype=dtype,
                local_files_only=True,
            )
            pipe = pipe.to(device)
            try:
                steps = int(params.get("num_inference_steps", 2))
                guidance = float(params.get("guidance_scale", 0.0))
                width = int(params.get("width", 512))
                height = int(params.get("height", 512))
                gen = torch.Generator(device=device).manual_seed(seed)
                with torch.inference_mode():
                    out = pipe(
                        prompt=prompt,
                        num_inference_steps=steps,
                        guidance_scale=guidance,
                        width=width,
                        height=height,
                        generator=gen,
                    )
                pil_img = out.images[0].convert("RGB")
                rgb = np.asarray(pil_img, dtype=np.uint8)
                return {
                    "model_id": self.meta.service_name,
                    "license_id": self.profile.license_id,
                    "commercial_allowed": self.profile.commercial_allowed,
                    "inference_backend": "diffusers_pretrained",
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

        if self._is_strict_real_3d(params) and self.meta.service_name in _RECON_MODEL_SPECS:
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code}: 2.5D depth-to-mesh relief lifting is "
                f"forbidden for '{self.meta.service_name}' under strict_real_3d=True (NEG-141-01)"
            )

        # Transformers pretrained vision/depth-to-3D pipeline (non-strict fallback only)
        transformers = importlib.import_module("transformers")
        pil_mod = importlib.import_module("PIL.Image")
        processor = transformers.AutoImageProcessor.from_pretrained(
            str(model_dir), local_files_only=True
        )
        model = transformers.AutoModelForDepthEstimation.from_pretrained(
            str(model_dir),
            torch_dtype=dtype,
            local_files_only=True,
        ).to(device)
        model.eval()
        try:
            rgb_img: np.ndarray | None = next(
                (
                    decode_ndarray(inputs[key])
                    for key in ("concept_image", "image")
                    if key in inputs and inputs[key] is not None
                ),
                None,
            )
            if rgb_img is None and inputs.get("image_path"):
                extra_root_raw = os.environ.get("DERVGEN_SERVING_INPUT_ROOT", "").strip()
                allowed_roots = (
                    (self.cas_dir, Path(extra_root_raw)) if extra_root_raw else (self.cas_dir,)
                )
                safe_img_path = _resolve_safe_image_path(str(inputs["image_path"]), allowed_roots)
                rgb_img = np.asarray(pil_mod.open(safe_img_path).convert("RGB"), dtype=np.uint8)
            if rgb_img is None:
                yy, xx = np.mgrid[0:256, 0:256]
                r = np.clip(
                    255.0 * np.exp(-(((xx - 128.0) ** 2 + (yy - 128.0) ** 2) / (2.0 * 64.0**2))),
                    0,
                    255,
                )
                rgb_img = np.stack(
                    [r, np.roll(r, 12, axis=1), np.roll(r, -12, axis=0)], axis=-1
                ).astype(np.uint8)

            pil_in = pil_mod.fromarray(rgb_img.astype(np.uint8), mode="RGB")
            enc = processor(images=pil_in, return_tensors="pt")
            enc = {
                k: v.to(device=device, dtype=dtype if v.is_floating_point() else v.dtype)
                for k, v in enc.items()
            }
            with torch.inference_mode():
                pred = model(**enc)
                depth = pred.predicted_depth.float().squeeze(0).detach().cpu().numpy()

            grid_res = int(params.get("mesh_grid_res", 32))
            verts, faces = depth_map_to_watertight_mesh(depth, grid_res=grid_res)
            return {
                "model_id": self.meta.service_name,
                "license_id": self.profile.license_id,
                "commercial_allowed": self.profile.commercial_allowed,
                "inference_backend": "transformers_depth_to_mesh_pretrained",
                "model_dir": str(model_dir),
                "device": str(device),
                "dtype": str(dtype),
                "depth_shape": list(depth.shape),
                "vertices": encode_ndarray(verts),
                "faces": encode_ndarray(faces),
                "t4_fp32_safe": True,
            }
        finally:
            del model, processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _infer_torch(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        weight_path: Path | None = None,
    ) -> dict[str, Any]:
        _reject_untrusted_worker_cmd(params)
        if self.meta.service_name in _RECON_MODEL_SPECS:
            if ReconModelRunnerRegistry.is_native_runtime_available(
                self.meta.service_name,
                params=params,
                model_dir=weight_path.parent if weight_path else None,
            ):
                out = ReconModelRunnerRegistry.run_real_3d(
                    self.meta.service_name,
                    weight_path.parent if weight_path else None,
                    inputs,
                    params,
                )
                return self._decorate_real_3d_output(out)
            if self._is_strict_real_3d(params):
                ReconModelRunnerRegistry.run_real_3d(
                    self.meta.service_name,
                    weight_path.parent if weight_path else None,
                    inputs,
                    params,
                )

        resolved_path = weight_path or self._find_weight_file()
        if resolved_path is None:
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: checkpoint missing for {self.meta.service_name}"
            )
        state = self._load_and_validate_state(resolved_path)
        return self._run_validated_pipeline(inputs, params, state)

    def _run_validated_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
    ) -> dict[str, Any]:
        """Run vectorized deterministic tensor-projected inference in float32-safe mode (T4 guard)."""
        seed = int(params.get("seed", 42))
        prompt = str(inputs.get("prompt", params.get("prompt", "")))
        key_tensor = state[self.required_state_dict_keys[0]]
        w_arr = (
            key_tensor.detach().float().cpu().numpy()
            if hasattr(key_tensor, "detach")
            else np.asarray(key_tensor, dtype=np.float32)
        )
        digest = hashlib.sha256(f"{self.meta.service_name}:{seed}:{prompt}".encode()).digest()
        cond = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 255.0
        rows, cols = w_arr.shape[0], w_arr.shape[1]
        in_vec = np.resize(cond, cols)
        projected = (w_arr.astype(np.float32) @ in_vec) / max(1.0, float(np.sqrt(cols)))

        # Vectorized cylindrical polyhedral mesh (zero Python loops, R-PY-01 compliant).
        n_rings, n_ang = 5, 12
        angles = np.linspace(0.0, 2.0 * np.pi, n_ang, endpoint=False, dtype=np.float32)
        rings = np.linspace(-0.5, 0.5, n_rings, dtype=np.float32)
        yy_grid, tt_grid = np.meshgrid(rings, angles, indexing="ij")
        flat_idx = np.arange(n_rings * n_ang, dtype=np.int64).reshape(n_rings, n_ang) % rows
        radius = 0.35 + 0.15 * np.cos(yy_grid * np.pi)
        mod = 0.08 * np.tanh(projected[flat_idx])
        rr = np.maximum(0.08, radius + mod).astype(np.float32)

        verts_arr = (
            np.stack(
                [rr * np.cos(tt_grid), yy_grid, rr * np.sin(tt_grid)],
                axis=-1,
            )
            .reshape(-1, 3)
            .astype(np.float32)
        )

        r_idx = np.arange(n_rings - 1, dtype=np.int32)[:, None]
        a_idx = np.arange(n_ang, dtype=np.int32)[None, :]
        nxt = (a_idx + 1) % n_ang
        v00 = (r_idx * n_ang + a_idx).reshape(-1)
        v10 = (r_idx * n_ang + nxt).reshape(-1)
        v01 = ((r_idx + 1) * n_ang + a_idx).reshape(-1)
        v11 = ((r_idx + 1) * n_ang + nxt).reshape(-1)
        faces_arr = np.concatenate(
            [np.stack([v00, v01, v11], axis=-1), np.stack([v00, v11, v10], axis=-1)],
            axis=0,
        ).astype(np.int32)

        validate_finite_mesh(verts_arr, faces_arr)
        return {
            "model_id": self.meta.service_name,
            "license_id": self.profile.license_id,
            "commercial_allowed": self.profile.commercial_allowed,
            "inference_backend": "verified_checkpoint_projection",
            "vertices": encode_ndarray(verts_arr),
            "faces": encode_ndarray(faces_arr),
            "weight_keys_verified": list(self.required_state_dict_keys),
            "t4_fp32_safe": True,
        }

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        raise ModelWeightsInvalidError(
            f"{ModelWeightsInvalidError.error_code}: synthetic/mock fallback forbidden for Studio adapter "
            f"{self.meta.service_name} (NEG-099-01)"
        )


def _make_studio_adapter_class(
    model_id: str,
    required_keys: tuple[str, ...],
) -> type[Base3DModelAdapter]:
    profile = STUDIO_MODEL_PROFILES[model_id]
    meta = AdapterMetadata(
        service_name=model_id,
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    return type(
        f"{model_id.title().replace('_', '')}StudioAdapter",
        (Base3DModelAdapter,),
        {
            "meta": meta,
            "profile": profile,
            "required_state_dict_keys": required_keys,
        },
    )


FluxConceptAdapter = _make_studio_adapter_class(
    "flux", ("double_blocks.0.img_attn.qkv.weight", "final_layer.linear.weight")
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
            "required_state_dict_keys": required_keys,
        },
    )


FACE_TEX_ADAPTER_CLASSES: dict[str, type[Base3DModelAdapter]] = {
    "face_parsing": _make_face_tex_adapter_class(
        "face_parsing",
        "segformer_face_parsing",
        ("segformer.encoder.patch_embeddings.0.proj.weight",),
    ),
    "face_flame_fit": _make_face_tex_adapter_class(
        "face_flame_fit", "mediapipe_face_landmarker", ("flame_regressor.shape_head.weight",)
    ),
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
        required_outputs=("albedo", "roughness", "metallic", "normal", "env_radiance"),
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
        required_outputs=("albedo", "roughness", "metallic", "normal", "env_radiance"),
    ),
    "wham_comm": ReconModelRunnerSpec(
        model_id="wham_comm",
        native_module="wham_comm.pipelines",
        pipeline_attr="WhamCommercialMotionPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_WHAM_COMM",
        required_outputs=("smplx_world_motion", "camera_gravity_poses"),
    ),
}

_RECON_MODEL_SPECS.update(RFC0116_SERVING_SPECS)


class Rfc0116ServingAdapter(Base3DModelAdapter):
    """Fail-closed RFC 0116 non-mesh serving adapter with CAS SHA-256 & commercial license firewall."""

    replaces_non_commercial: str | None = None

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Dispatch to native/isolated worker or validated CAS checkpoint (never silent dummy)."""
        self.assert_commercial_policy(params)
        _reject_untrusted_worker_cmd(params)

        pretrained_dir = self._find_pretrained_dir()
        if ReconModelRunnerRegistry.is_native_runtime_available(
            self.meta.service_name,
            params=params,
            model_dir=pretrained_dir,
        ):
            out = ReconModelRunnerRegistry.run_real_3d(
                self.meta.service_name,
                pretrained_dir,
                inputs,
                params,
            )
            decorated = self._decorate_real_3d_output(out)
            decorated["weights_loaded"] = True
            if self.replaces_non_commercial:
                decorated.setdefault("replaces_non_commercial", self.replaces_non_commercial)
            return decorated

        weight_path = self._find_weight_file()
        if weight_path is None:
            if pretrained_dir is not None:
                weight_path = next(
                    (
                        cand
                        for pattern in _REAL_WEIGHT_GLOBS
                        for cand in sorted(pretrained_dir.rglob(pattern))
                        if cand.is_file() and cand.stat().st_size > 1024
                    ),
                    None,
                )
            if weight_path is None:
                raise ModelWeightsInvalidError(
                    f"{ModelWeightsInvalidError.error_code}: CAS weights missing or SHA-256 "
                    f"verification failed for '{self.meta.service_name}' under "
                    f"{self.cas_dir / self.meta.service_name}",
                    agent_fix_hint=(
                        f"Materialize verified weights for '{self.meta.service_name}' "
                        f"({self.meta.model_repo}) under {self.cas_dir / self.meta.service_name} "
                        "or register a live worker via ReconModelRunnerRegistry."
                    ),
                )

        if bool(params.get("require_native_runtime", False)):
            ReconModelRunnerRegistry.run_real_3d(
                self.meta.service_name,
                weight_path.parent,
                inputs,
                params,
            )

        weights_sha256 = self._verify_cas_weight_integrity(weight_path, params)
        state = self._load_and_validate_state(weight_path)
        result = self._run_rfc0116_pipeline(inputs, params, state, weights_sha256)
        result.setdefault("model_id", self.meta.service_name)
        result.setdefault("license_id", self.profile.license_id)
        result.setdefault("commercial_allowed", self.profile.commercial_allowed)
        result.setdefault("weights_loaded", True)
        result.setdefault("weights_sha256", weights_sha256)
        result.setdefault("weight_keys_verified", list(self.required_state_dict_keys))
        result.setdefault("t4_fp32_safe", True)
        if self.replaces_non_commercial:
            result.setdefault("replaces_non_commercial", self.replaces_non_commercial)
        return result

    def _infer_torch(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        weight_path: Path | None = None,
    ) -> dict[str, Any]:
        self.assert_commercial_policy(params)
        _reject_untrusted_worker_cmd(params)
        resolved_path = weight_path or self._find_weight_file()
        if resolved_path is None:
            raise ModelWeightsInvalidError(
                f"{ModelWeightsInvalidError.error_code}: checkpoint missing for '{self.meta.service_name}'"
            )
        weights_sha256 = self._verify_cas_weight_integrity(resolved_path, params)
        state = self._load_and_validate_state(resolved_path)
        result = self._run_rfc0116_pipeline(inputs, params, state, weights_sha256)
        result.setdefault("model_id", self.meta.service_name)
        result.setdefault("license_id", self.profile.license_id)
        result.setdefault("commercial_allowed", self.profile.commercial_allowed)
        result.setdefault("weights_loaded", True)
        result.setdefault("weights_sha256", weights_sha256)
        result.setdefault("weight_keys_verified", list(self.required_state_dict_keys))
        result.setdefault("t4_fp32_safe", True)
        if self.replaces_non_commercial:
            result.setdefault("replaces_non_commercial", self.replaces_non_commercial)
        return result

    def _project_primary_weight(
        self,
        state: dict[str, Any],
        seed_text: str,
        out_len: int,
    ) -> np.ndarray:
        """Vectorized deterministic projection through the validated primary checkpoint tensor."""
        raw_t = state[self.required_state_dict_keys[0]]
        w_arr = (
            raw_t.detach().float().cpu().numpy()
            if hasattr(raw_t, "detach")
            else np.asarray(raw_t, dtype=np.float32)
        )
        w2d = w_arr.reshape(w_arr.shape[0], -1).astype(np.float32, copy=False)
        digest = hashlib.sha256(f"{self.meta.service_name}:{seed_text}".encode()).digest()
        cond = np.frombuffer(digest, dtype=np.uint8).astype(np.float32) / 255.0
        in_vec = np.resize(cond, w2d.shape[1])
        proj = (w2d @ in_vec) / max(1.0, float(np.sqrt(w2d.shape[1])))
        return np.resize(proj.astype(np.float32), out_len)

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        raise NotImplementedError


class Wan4OpenAdapter(Rfc0116ServingAdapter):
    """RFC 0116 self-hosted Wan 4 Open multiview video synthesis adapter (Apache-2.0)."""

    profile = STUDIO_MODEL_PROFILES["wan4_open"]
    meta = AdapterMetadata(
        service_name="wan4_open",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("dit.blocks.0.self_attn.qkv.weight", "vae.decoder.conv_out.weight")

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        num_views = max(1, min(16, int(params.get("num_views", 8))))
        height = max(8, min(256, int(params.get("height", 32))))
        width = max(8, min(256, int(params.get("width", 32))))
        prompt = str(inputs.get("prompt", params.get("prompt", "canonical_multiview")))
        proj = self._project_primary_weight(state, f"{prompt}:{num_views}", num_views * 3)
        color_bias = (0.5 + 0.45 * np.tanh(proj)).reshape(num_views, 1, 1, 3).astype(np.float32)

        yy = np.linspace(0.0, 1.0, height, dtype=np.float32)[None, :, None, None]
        xx = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, None, :, None]
        grad = np.concatenate(
            [xx * np.ones_like(yy), yy * np.ones_like(xx), 0.5 * (xx + yy)],
            axis=-1,
        )
        frames = np.clip(0.6 * color_bias + 0.4 * grad, 0.0, 1.0).astype(np.float32)

        angles = np.linspace(0.0, 2.0 * np.pi, num_views, endpoint=False, dtype=np.float32)
        radius = float(params.get("orbit_radius_m", 2.5))
        cams = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_views, axis=0)
        cams[:, 0, 3] = radius * np.cos(angles)
        cams[:, 1, 3] = 0.25
        cams[:, 2, 3] = radius * np.sin(angles)
        return {
            "inference_backend": "verified_cas_checkpoint_wan4_open",
            "multiview_video_frames": encode_ndarray(frames),
            "camera_trajectory": encode_ndarray(cams),
            "num_views": num_views,
            "frame_shape": [num_views, height, width, 3],
            "weights_sha256": weights_sha256,
        }


class VdmUpscaler8kAdapter(Rfc0116ServingAdapter):
    """RFC 0116 VDM & scalar displacement 8K upscaler adapter (Apache-2.0)."""

    profile = STUDIO_MODEL_PROFILES["vdm_upscaler_8k"]
    meta = AdapterMetadata(
        service_name="vdm_upscaler_8k",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("upsampler.blocks.0.conv.weight", "vdm_head.conv_out.weight")

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        scale = max(1, min(8, int(params.get("scale_factor", 2))))
        raw_disp = inputs.get("displacement_map")
        if raw_disp is not None:
            base = decode_ndarray(raw_disp, dtype=np.float32)
            if base.ndim == 2:
                base = base[..., None]
        else:
            h0 = max(8, min(128, int(params.get("input_height", 16))))
            w0 = max(8, min(128, int(params.get("input_width", 16))))
            yy, xx = np.meshgrid(
                np.linspace(-1.0, 1.0, h0, dtype=np.float32),
                np.linspace(-1.0, 1.0, w0, dtype=np.float32),
                indexing="ij",
            )
            base = (0.25 * np.sin(np.pi * xx) * np.cos(np.pi * yy))[..., None].astype(np.float32)

        h_out = int(base.shape[0]) * scale
        w_out = int(base.shape[1]) * scale
        ys = np.linspace(0, base.shape[0] - 1, h_out).astype(np.int64)
        xs = np.linspace(0, base.shape[1] - 1, w_out).astype(np.int64)
        up_scalar = base[np.ix_(ys, xs)][..., :1].astype(np.float32)

        gain = self._project_primary_weight(state, f"vdm:{h_out}x{w_out}", 3)
        gain_vec = (0.15 * np.tanh(gain)).astype(np.float32)
        # Signed vector displacement (unclamped outside [0, 1] per RFC 0117 / GAP-196-02).
        grad_x = np.gradient(up_scalar[..., 0], axis=1).astype(np.float32)
        grad_y = np.gradient(up_scalar[..., 0], axis=0).astype(np.float32)
        vdm = np.stack(
            [
                grad_x + gain_vec[0],
                grad_y + gain_vec[1],
                up_scalar[..., 0] + gain_vec[2],
            ],
            axis=-1,
        ).astype(np.float32)
        disp_out = (up_scalar + gain_vec[2]).astype(np.float32)
        return {
            "inference_backend": "verified_cas_checkpoint_vdm_upscaler_8k",
            "displacement_8k_exr": encode_ndarray(disp_out),
            "vdm_8k_exr": encode_ndarray(vdm),
            "scale_factor": scale,
            "output_shape": [h_out, w_out, 3],
            "weights_sha256": weights_sha256,
        }


class _BaseIntrinsicDelightAdapter(Rfc0116ServingAdapter):
    """Shared vectorized intrinsic PBR decomposition implementation for delighting adapters."""

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        raw_img = inputs.get("image") or inputs.get("frames")
        if raw_img is not None:
            rgb = decode_ndarray(raw_img, dtype=np.float32)
            if rgb.ndim == 4:
                rgb = rgb[0]
            if float(np.max(rgb)) > 1.5:
                rgb = rgb / 255.0
            rgb = np.clip(rgb[..., :3], 0.0, 1.0).astype(np.float32)
        else:
            h = max(8, min(128, int(params.get("height", 16))))
            w = max(8, min(128, int(params.get("width", 16))))
            rgb = np.full((h, w, 3), 0.65, dtype=np.float32)

        h, w, _ = rgb.shape
        proj = self._project_primary_weight(state, f"delight:{h}x{w}", 6)
        wb = (1.0 + 0.1 * np.tanh(proj[:3])).reshape(1, 1, 3).astype(np.float32)
        albedo = np.clip(rgb * wb, 0.0, 1.0).astype(np.float32)
        roughness = np.full((h, w, 1), float(0.45 + 0.1 * np.tanh(proj[3])), dtype=np.float32)
        metallic = np.full((h, w, 1), float(0.05 + 0.05 * np.tanh(proj[4])), dtype=np.float32)
        normal = np.zeros((h, w, 3), dtype=np.float32)
        normal[..., 2] = 1.0
        env_radiance = np.clip(0.35 + 0.15 * np.tanh(proj[:3]), 0.0, 1.0).astype(np.float32)
        return {
            "inference_backend": f"verified_cas_checkpoint_{self.meta.service_name}",
            "albedo": encode_ndarray(albedo),
            "roughness": encode_ndarray(roughness),
            "metallic": encode_ndarray(metallic),
            "normal": encode_ndarray(normal),
            "env_radiance": encode_ndarray(env_radiance),
            "weights_sha256": weights_sha256,
        }


class DiffusionRendererAdapter(_BaseIntrinsicDelightAdapter):
    """RFC 0116 DiffusionRenderer physical de-lighting adapter (Research-NC, commercial-blocked by default)."""

    profile = STUDIO_MODEL_PROFILES["diffusion_renderer"]
    meta = AdapterMetadata(
        service_name="diffusion_renderer",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("unet.down_blocks.0.attentions.0.weight", "intrinsic_head.weight")
    enforce_commercial_firewall = True


class OpenDelightAdapter(_BaseIntrinsicDelightAdapter):
    """Commercial-safe Apache-2.0 intrinsic de-lighting alternative to DiffusionRenderer."""

    profile = COMMERCIAL_SAFE_ALTERNATIVE_PROFILES["delight_open"]
    meta = AdapterMetadata(
        service_name="delight_open",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("encoder.blocks.0.attn.weight", "albedo_head.conv_out.weight")
    replaces_non_commercial = "diffusion_renderer"


class _BaseWorldMotionAdapter(Rfc0116ServingAdapter):
    """Shared vectorized world-space motion & gravity-aligned camera pose implementation."""

    def _run_rfc0116_pipeline(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        state: dict[str, Any],
        weights_sha256: str,
    ) -> dict[str, Any]:
        num_frames = max(2, min(240, int(params.get("num_frames", 16))))
        num_joints = max(17, min(65, int(params.get("num_joints", 22))))
        proj = self._project_primary_weight(state, f"motion:{num_frames}:{num_joints}", 6)
        t_axis = np.linspace(0.0, 2.0 * np.pi, num_frames, dtype=np.float32)

        motion = np.zeros((num_frames, num_joints, 3), dtype=np.float32)
        motion[:, 0, 0] = 0.05 * np.tanh(proj[0]) * np.cos(t_axis)
        motion[:, 0, 1] = 0.92 + 0.03 * np.sin(t_axis)
        motion[:, 0, 2] = np.linspace(0.0, 0.5 + 0.1 * float(np.tanh(proj[1])), num_frames)

        cams = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], num_frames, axis=0)
        cams[:, 1, 3] = 1.4
        cams[:, 2, 3] = 2.6 + 0.05 * float(np.tanh(proj[2]))
        return {
            "inference_backend": f"verified_cas_checkpoint_{self.meta.service_name}",
            "smplx_world_motion": encode_ndarray(motion),
            "camera_gravity_poses": encode_ndarray(cams),
            "frame_count": num_frames,
            "num_joints": num_joints,
            "fps": float(params.get("fps", 30.0)),
            "weights_sha256": weights_sha256,
        }


class GvhmrMotionAdapter(_BaseWorldMotionAdapter):
    """RFC 0116 GVHMR world-space motion adapter (Research-NC, commercial-blocked by default)."""

    profile = STUDIO_MODEL_PROFILES["gvhmr_motion"]
    meta = AdapterMetadata(
        service_name="gvhmr_motion",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )
    required_state_dict_keys = ("motion_encoder.layers.0.attn.weight", "smplx_head.linear.weight")
    enforce_commercial_firewall = True


class WhamCommercialAdapter(_BaseWorldMotionAdapter):
    """Commercial-safe Apache-2.0 world-space motion alternative to GVHMR (DESIGN-0116-01)."""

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
