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
import os
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from dervgen_serving._studio._mesh_utils import (
    depth_map_to_watertight_mesh as depth_map_to_watertight_mesh,
)
from dervgen_serving._studio.dispatch_native import (
    _invoke_native_3d_package,
)
from dervgen_serving._studio.security import (
    _RECON_MODEL_SPECS,
    ModelWeightsInvalidError,
    Real3DRuntimeUnavailableError,
    ReconModelRunnerSpec,
    ReconRunnerCallable,
    _invoke_isolated_worker,
    _reject_untrusted_worker_cmd,
    _validate_runner_output_payload,
)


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
        from dervgen_serving._studio._worker_specs import RFC0116_WORKER_SPECS

        _reject_untrusted_worker_cmd(params)
        spec = _RECON_MODEL_SPECS.get(model_id)
        worker_spec = RFC0116_WORKER_SPECS.get(model_id)
        candidate_vars: tuple[str, ...] = ()
        if worker_spec is not None:
            candidate_vars = worker_spec.env_worker_vars
        elif spec is not None:
            candidate_vars = (spec.env_worker_var,)
        if spec is not None and spec.env_worker_var not in candidate_vars:
            candidate_vars = (spec.env_worker_var, *candidate_vars)
        return next(
            (
                os.environ.get(var, "").strip()
                for var in candidate_vars
                if os.environ.get(var, "").strip()
            ),
            None,
        )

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
            if bool(out.get("is_mock", False)):
                err = Real3DRuntimeUnavailableError(
                    f"ERR_WORKER_UNAVAILABLE: registered runner for '{model_id}' returned is_mock=True (NEG-207-08).",
                    agent_fix_hint=(
                        f"Replace mock runner with real weight-backed inference for '{model_id}'."
                    ),
                )
                err.error_code = "ERR_WORKER_UNAVAILABLE"
                raise err
            _validate_runner_output_payload(out, spec, params)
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
