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
import importlib
import importlib.util
import json
import os
import shlex
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from synapse.errors import ContractValidationError

from dervgen_serving._errors import ServiceWeightsUnavailableError
from dervgen_serving.schemas import (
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


@dataclass(frozen=True)
class SubprocessWorkerSpec:
    """Declarative isolated subprocess worker specification for serving adapters (PR-M88-04)."""

    service_name: str
    env_worker_vars: tuple[str, ...]
    default_worker_script: str | None = None
    protocol: str = "json_stdin_stdout"
    required_outputs: tuple[str, ...] = ()


_RECON_MODEL_SPECS: dict[str, ReconModelRunnerSpec] = {
    "flux": ReconModelRunnerSpec(
        model_id="flux",
        native_module="diffusers",
        pipeline_attr="FluxPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_FLUX",
        required_outputs=("concept_image",),
    ),
    "trellis2": ReconModelRunnerSpec(
        model_id="trellis2",
        native_module="trellis2.pipelines",
        pipeline_attr="Trellis2ImageTo3DPipeline",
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
    "hamer": ReconModelRunnerSpec(
        model_id="hamer",
        native_module="hamer.models",
        pipeline_attr="load_hamer",
        env_worker_var="DERVGEN_RECON_WORKER_HAMER",
        required_outputs=("left_hand_joints", "right_hand_joints", "hand_confidence"),
    ),
    "smirk": ReconModelRunnerSpec(
        model_id="smirk",
        native_module="smirk.models",
        pipeline_attr="SmirkEncoder",
        env_worker_var="DERVGEN_RECON_WORKER_SMIRK",
        required_outputs=("arkit52_weights", "jaw_pose", "gaze_direction"),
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


def _resolve_safe_input_path(raw_path: str, allowed_roots: tuple[Path, ...]) -> Path:
    """Validate that an input path resolves inside authorized serving roots without symlink escapes.

    Unlike :func:`_resolve_safe_image_path`, does not reject nonexistent paths inside the sandbox so
    callers can map missing files to ``FileNotFoundError`` / ``ExitCode.ASSET_NOT_FOUND (20)``.
    """
    import sys

    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: invalid empty or NUL input path"
        )
    raw_p = Path(raw_str).expanduser()
    sys_links = (
        {Path("/") / "tmp", Path("/") / "var", Path("/") / "etc"}
        if sys.platform == "darwin"
        else set()
    )
    symlink_anc = next(
        (anc for anc in (raw_p, *raw_p.parents) if anc not in sys_links and anc.is_symlink()),
        None,
    )
    if symlink_anc is not None:
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: symlink detected in input path '{symlink_anc}'"
        )
    candidate = raw_p.resolve()
    resolved_roots = tuple(root.expanduser().resolve() for root in allowed_roots)
    if not any(candidate.is_relative_to(root) for root in resolved_roots):
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: input path '{raw_str}' escapes allowed serving roots"
        )
    return candidate


def _resolve_safe_image_path(raw_path: str, allowed_roots: tuple[Path, ...]) -> Path:
    """Validate that ``raw_path`` resolves inside an authorized serving directory (zero loops)."""
    import sys

    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: invalid empty or NUL image_path"
        )
    raw_p = Path(raw_str).expanduser()
    sys_links = (
        {Path("/") / "tmp", Path("/") / "var", Path("/") / "etc"}
        if sys.platform == "darwin"
        else set()
    )
    symlink_anc = next(
        (anc for anc in (raw_p, *raw_p.parents) if anc not in sys_links and anc.is_symlink()),
        None,
    )
    if symlink_anc is not None:
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: symlink detected in path '{symlink_anc}'"
        )
    candidate = raw_p.resolve()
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


def _resolve_safe_output_path(
    raw_path: str,
    allowed_roots: tuple[Path, ...],
    *,
    allow_temp_root: bool = False,
) -> Path:
    """Validate a serving output file/directory path against sandbox roots and symlinks (zero loops)."""
    import sys
    import tempfile

    raw_str = str(raw_path).strip()
    if not raw_str or "\x00" in raw_str:
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: invalid empty or NUL output path"
        )
    raw_p = Path(raw_str).expanduser()
    sys_links = (
        {Path("/") / "tmp", Path("/") / "var", Path("/") / "etc"}
        if sys.platform == "darwin"
        else set()
    )
    symlink_anc = next(
        (anc for anc in (raw_p, *raw_p.parents) if anc not in sys_links and anc.is_symlink()),
        None,
    )
    if symlink_anc is not None:
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: symlink detected in output path '{symlink_anc}'"
        )
    candidate = raw_p.resolve()
    roots_list = [root.expanduser().resolve() for root in allowed_roots]
    extra_out = os.environ.get("DERVGEN_SERVING_OUTPUT_ROOT", "").strip()
    if extra_out:
        roots_list.append(Path(extra_out).expanduser().resolve())
    if allow_temp_root:
        roots_list.append(Path(tempfile.gettempdir()).expanduser().resolve())
    if not any(candidate.is_relative_to(root) for root in roots_list):
        raise UnsafeImagePathError(
            f"{UnsafeImagePathError.error_code}: output path '{raw_str}' escapes allowed serving roots"
        )
    return candidate


def _allowed_input_roots_for_adapter(cas_dir: Path) -> tuple[Path, ...]:
    """Return authorized sandbox root directories for local image/video reads (zero loops)."""
    extra_root_raw = os.environ.get("DERVGEN_SERVING_INPUT_ROOT", "").strip()
    extra_multi = os.environ.get("DERVGEN_SERVING_ALLOWED_IMAGE_ROOTS", "").strip()
    extra_items = tuple(
        Path(item.strip()) for item in extra_multi.split(os.pathsep) if item.strip()
    )
    base_roots = (cas_dir, Path(extra_root_raw)) if extra_root_raw else (cas_dir,)
    return base_roots + extra_items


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
    params: dict[str, Any] | None = None,
) -> None:
    """Validate runner output according to ``spec.required_outputs`` (mesh or non-mesh)."""
    if spec is not None and spec.model_id in ("diffusion_renderer", "delight_open", "open_delight"):
        mode = str((params or {}).get("mode", payload.get("mode", "inverse"))).strip().lower()
        if mode == "forward":
            if "relit_rgb" not in payload:
                raise Real3DRuntimeUnavailableError(
                    f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: runner output for '{spec.model_id}' "
                    "in forward mode missing required output key 'relit_rgb'"
                )
            _validate_single_output_array("relit_rgb", payload["relit_rgb"])
            return
        if "normals" not in payload and "normal" in payload:
            payload["normals"] = payload["normal"]
        elif "normal" not in payload and "normals" in payload:
            payload["normal"] = payload["normals"]
        inv_required = ("depth", "normals", "albedo", "roughness", "metallic")
        missing_inv = [key for key in inv_required if key not in payload]
        if missing_inv:
            raise Real3DRuntimeUnavailableError(
                f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: runner output for '{spec.model_id}' "
                f"in inverse mode missing required output key(s): {missing_inv}"
            )
        tuple(map(lambda k: _validate_single_output_array(k, payload[k]), inv_required))
        return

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
        "service": model_id,
        "model_id": model_id,
        "model_dir": str(model_dir) if model_dir is not None else None,
        "inputs": inputs,
        "params": {k: v for k, v in params.items() if k != "worker_cmd"},
    }
    py_root = str(Path(__file__).resolve().parents[2])
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    if py_root not in existing_pp.split(os.pathsep):
        env["PYTHONPATH"] = f"{py_root}{os.pathsep}{existing_pp}" if existing_pp else py_root
    proc = subprocess.run(  # noqa: S603
        argv,
        input=json.dumps(req_payload),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
        check=False,
    )
    if proc.returncode != 0:
        stderr_snippet = (proc.stderr.strip() or proc.stdout.strip())[:400]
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
    if bool(out.get("is_mock", False)):
        err = Real3DRuntimeUnavailableError(
            f"ERR_WORKER_UNAVAILABLE: isolated worker for '{model_id}' returned is_mock=True (NEG-207-08).",
            agent_fix_hint=(
                f"Provide a real weight-backed worker for '{model_id}'; "
                "mock outputs are forbidden on serving acceptance paths."
            ),
        )
        err.error_code = "ERR_WORKER_UNAVAILABLE"
        raise err
    _validate_runner_output_payload(out, spec or _RECON_MODEL_SPECS.get(model_id), params)
    out.setdefault("inference_backend", "isolated_worker_3d")
    out["real_3d_model"] = True
    return out


def _decode_rgb_image_for_native(
    inputs: dict[str, Any],
    allowed_root: Path | None = None,
) -> np.ndarray | None:
    """Decode a finite RGB uint8/float image from ``inputs`` without imperative Python loops."""
    raw = next(
        (
            inputs[k]
            for k in ("image", "concept_image", "frames", "uv_albedo", "uv_image")
            if k in inputs and inputs[k] is not None
        ),
        None,
    )
    if raw is not None:
        arr = decode_ndarray(raw)
        if arr.size == 0 or arr.ndim not in (3, 4) or arr.shape[-1] < 3:
            raise ValueError(
                f"ERR_INVALID_INPUT: expected 3D/4D RGB image array, got shape={arr.shape}"
            )
        if arr.ndim == 4:
            arr = arr[0]
        arr_f = arr[..., :3].astype(np.float32, copy=False)
        if not bool(np.all(np.isfinite(arr_f))):
            raise ValueError("ERR_INVALID_INPUT: image contains NaN or Inf values")
        if float(np.max(arr_f)) <= 1.5 and np.issubdtype(arr.dtype, np.floating):
            return np.round(np.clip(arr_f, 0.0, 1.0) * 255.0).astype(np.uint8)
        return np.clip(arr_f, 0.0, 255.0).astype(np.uint8)

    raw_path = inputs.get("image_path")
    if raw_path:
        extra_root_raw = os.environ.get("DERVGEN_SERVING_INPUT_ROOT", "").strip()
        roots_list = [
            r
            for r in (allowed_root, Path(extra_root_raw) if extra_root_raw else None)
            if r is not None
        ]
        if not roots_list:
            raise UnsafeImagePathError(
                f"{UnsafeImagePathError.error_code}: no authorized serving root configured for image_path"
            )
        safe_path = _resolve_safe_image_path(str(raw_path), tuple(roots_list))
        pil_mod = importlib.import_module("PIL.Image")
        return np.asarray(pil_mod.open(safe_path).convert("RGB"), dtype=np.uint8)
    return None


def _to_pil_or_rgb(rgb_u8: np.ndarray) -> Any:
    """Convert uint8 RGB ndarray to PIL Image when Pillow is installed, else pass ndarray."""
    try:
        pil_mod = importlib.import_module("PIL.Image")
        return pil_mod.fromarray(np.asarray(rgb_u8, dtype=np.uint8), mode="RGB")
    except ImportError:
        return np.asarray(rgb_u8, dtype=np.uint8)


def _derive_landmarks_from_parsing_mask(parsing_mask: np.ndarray) -> np.ndarray:
    """Derive 68 finite 2D anchor coordinates from a segmentation mask using vectorized NumPy."""
    h, w = int(parsing_mask.shape[0]), int(parsing_mask.shape[1])
    fg_y, fg_x = np.nonzero(parsing_mask > 0)
    if fg_y.size > 0:
        y_min, y_max = float(np.min(fg_y)), float(np.max(fg_y))
        x_min, x_max = float(np.min(fg_x)), float(np.max(fg_x))
    else:
        y_min, y_max = float(h) * 0.2, float(h) * 0.8
        x_min, x_max = float(w) * 0.2, float(w) * 0.8
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    rx = max(1.0, 0.5 * (x_max - x_min))
    ry = max(1.0, 0.5 * (y_max - y_min))
    angles = np.linspace(0.0, 2.0 * np.pi, 68, endpoint=False, dtype=np.float32)
    radii = (0.35 + 0.55 * (np.arange(68, dtype=np.float32) / 67.0)).astype(np.float32)
    xs = cx + rx * radii * np.cos(angles)
    ys = cy + ry * radii * np.sin(angles)
    return np.stack([xs, ys], axis=-1).astype(np.float32)


def _dispatch_transformers_package(
    mod: Any,
    pipeline_cls: Any,
    spec: ReconModelRunnerSpec,
    model_dir: Path,
    inputs: dict[str, Any],
    params: dict[str, Any],
    torch: Any,
    device: Any,
    dtype: Any,
) -> dict[str, Any]:
    """Dispatch HuggingFace ``transformers`` vision models (e.g. SegformerForSemanticSegmentation)."""
    rgb_u8 = _decode_rgb_image_for_native(inputs, allowed_root=model_dir.parent)
    if rgb_u8 is None:
        raise ValueError(
            f"ERR_INVALID_INPUT: transformers pipeline '{spec.model_id}' requires 'image', "
            "'frames', or 'image_path' input"
        )
    proc_cls = getattr(mod, "AutoImageProcessor", None)
    if proc_cls is None:
        raise Real3DRuntimeUnavailableError(
            f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: transformers.AutoImageProcessor not found for '{spec.model_id}'"
        )
    processor = proc_cls.from_pretrained(str(model_dir), local_files_only=True)
    model = pipeline_cls.from_pretrained(str(model_dir), local_files_only=True)
    if hasattr(model, "to"):
        model = model.to(device)
    if hasattr(model, "eval"):
        model.eval()
    try:
        enc = processor(images=_to_pil_or_rgb(rgb_u8), return_tensors="pt")
        moved_enc = (
            {k: (v.to(device) if hasattr(v, "to") else v) for k, v in enc.items()}
            if isinstance(enc, dict)
            else enc
        )
        with torch.inference_mode():
            outputs = model(**moved_enc) if isinstance(moved_enc, dict) else model(moved_enc)
        if isinstance(outputs, dict) and all(k in outputs for k in spec.required_outputs):
            return dict(outputs)
        logits = getattr(outputs, "logits", None)
        if logits is None:
            raise Real3DRuntimeUnavailableError(
                f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: transformers model '{spec.model_id}' "
                "returned neither required dict keys nor '.logits'"
            )
        logits_np = (
            logits.detach().float().cpu().numpy()
            if hasattr(logits, "detach")
            else np.asarray(logits, dtype=np.float32)
        )
        mask_arr = (
            np.argmax(logits_np[0], axis=0).astype(np.uint8)
            if logits_np.ndim == 4
            else np.argmax(logits_np, axis=0).astype(np.uint8)
        )
        landmarks = _derive_landmarks_from_parsing_mask(mask_arr)
        return {
            "parsing_mask": encode_ndarray(mask_arr),
            "landmarks_2d": encode_ndarray(landmarks),
            "num_classes": int(logits_np.shape[1] if logits_np.ndim >= 3 else 1),
            "input_shape": list(rgb_u8.shape),
        }
    finally:
        del model, processor
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _dispatch_diffusers_package(
    mod: Any,
    pipeline_cls: Any,
    spec: ReconModelRunnerSpec,
    model_dir: Path,
    inputs: dict[str, Any],
    params: dict[str, Any],
    torch: Any,
    device: Any,
    dtype: Any,
) -> dict[str, Any]:
    """Dispatch Diffusers pipelines (FluxPipeline, StableDiffusionPipeline, ControlNetInpaint)."""
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype, "local_files_only": True}
    if spec.pipeline_attr == "StableDiffusionControlNetInpaintPipeline":
        controlnet_dir = model_dir / "controlnet"
        controlnet_cls = getattr(mod, "ControlNetModel", None)
        if controlnet_dir.is_dir() and controlnet_cls is not None:
            load_kwargs["controlnet"] = controlnet_cls.from_pretrained(
                str(controlnet_dir),
                torch_dtype=dtype,
                local_files_only=True,
            )
    pipe = pipeline_cls.from_pretrained(str(model_dir), **load_kwargs)
    if hasattr(pipe, "to"):
        pipe = pipe.to(device)
    try:
        prompt = str(
            inputs.get("prompt", params.get("prompt", "detailed studio asset, neutral lighting"))
        ).strip()
        if not prompt:
            raise ValueError(
                f"ERR_INVALID_INPUT: diffusers pipeline '{spec.model_id}' requires non-empty prompt"
            )
        default_guidance = 0.0 if spec.pipeline_attr == "FluxPipeline" else 7.5
        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "num_inference_steps": int(params.get("num_inference_steps", 4)),
            "guidance_scale": float(params.get("guidance_scale", default_guidance)),
        }
        if "width" in params:
            call_kwargs["width"] = int(params["width"])
        if "height" in params:
            call_kwargs["height"] = int(params["height"])
        rgb_in = _decode_rgb_image_for_native(inputs, allowed_root=model_dir.parent)
        if rgb_in is not None:
            call_kwargs["image"] = _to_pil_or_rgb(rgb_in)
        if inputs.get("mask_image") is not None:
            mask_arr = decode_ndarray(inputs["mask_image"])
            call_kwargs["mask_image"] = (
                _to_pil_or_rgb(np.repeat(mask_arr[..., None], 3, axis=-1))
                if mask_arr.ndim == 2
                else _to_pil_or_rgb(mask_arr)
            )
        if inputs.get("control_image") is not None:
            ctrl_arr = decode_ndarray(inputs["control_image"])
            call_kwargs["control_image"] = _to_pil_or_rgb(ctrl_arr)
        if hasattr(torch, "Generator"):
            seed = int(params.get("seed", 42))
            call_kwargs["generator"] = torch.Generator(device=device).manual_seed(seed)

        with torch.inference_mode():
            out = pipe(**call_kwargs)

        if isinstance(out, dict) and all(k in out for k in spec.required_outputs):
            return dict(out)
        images = getattr(out, "images", None)
        if not images:
            raise Real3DRuntimeUnavailableError(
                f"ERR_REAL_3D_RUNTIME_UNAVAILABLE: diffusers pipeline '{spec.model_id}' emitted no images"
            )
        first_img = images[0]
        rgb_u8 = np.asarray(
            first_img.convert("RGB") if hasattr(first_img, "convert") else first_img,
            dtype=np.uint8,
        )
        if "delit_albedo" in spec.required_outputs:
            return {
                "delit_albedo": encode_ndarray(rgb_u8.astype(np.float32) / 255.0),
                "image_shape": list(rgb_u8.shape),
            }
        if "completed_uv_albedo" in spec.required_outputs:
            return {
                "completed_uv_albedo": encode_ndarray(rgb_u8.astype(np.float32) / 255.0),
                "image_shape": list(rgb_u8.shape),
            }
        primary_key = spec.required_outputs[0] if spec.required_outputs else "concept_image"
        return {
            primary_key: encode_ndarray(rgb_u8),
            "image_shape": list(rgb_u8.shape),
        }
    finally:
        del pipe
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
