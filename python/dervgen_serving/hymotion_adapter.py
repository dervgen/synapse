"""Stateless GPU serving adapters for Tencent HY-Motion 1.0 (SYN-RFC-0075 / PR-HM03).

Provides ``/v1/hy_motion_1_0`` (1.0B) and ``/v1/hy_motion_1_0_lite`` (0.46B) with:
- Dual-plane compliance enforcement (EU-27/UK/GB/KR territory exclusion, <=1M MAU,
  restricted-community opt-in, commercial_only=True -> HTTP 403 / ExitCode 10).
- Colab L4 (22.5 GB safe VRAM budget) compatibility via ``supports_offload=True`` and
  two-phase sequential offload in the isolated worker (``scripts/workers/hymotion_worker.py``).
- Fail-closed ``strict_real_3d=True`` runtime enforcement (HTTP 503 when weights/worker
  are unavailable; never returns silent zero poses or sine noise).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError
from synapse.errors import ContractValidationError
from synapse.mocap.hymotion_codec import (
    HYMOTION_FPS,
    HYMOTION_MAX_FRAMES,
    HYMOTION_MIN_FRAMES,
    HyMotionDecodeConfig,
    build_synthetic_o6dp_walk_fixture,
    decode_o6dp_to_kinematics,
    validate_o6dp_tensor,
)
from synapse.models.profiles import (
    MOTION_GEN_MODEL_PROFILES,
    assert_restricted_community_policy,
)

from dervgen_serving._adapters.base import AdapterMetadata
from dervgen_serving._studio.dispatch_3d import ReconModelRunnerRegistry
from dervgen_serving._studio.rfc0116_video import Rfc0116ServingAdapter
from dervgen_serving._studio.security import (
    _RECON_MODEL_SPECS,
    CommercialLicenseViolationError,
    Real3DRuntimeUnavailableError,
    ReconModelRunnerSpec,
    _reject_untrusted_worker_cmd,
)
from dervgen_serving.schemas import HyMotionParamsV1, decode_ndarray, encode_ndarray

__all__ = [
    "HY_MOTION_ADAPTER_CLASSES",
    "HY_MOTION_SERVING_SPECS",
    "HyMotion1Adapter",
    "HyMotion1LiteAdapter",
]

HY_MOTION_SERVING_SPECS: dict[str, ReconModelRunnerSpec] = {
    "hy_motion_1_0": ReconModelRunnerSpec(
        model_id="hy_motion_1_0",
        native_module="hymotion.pipeline.motion_diffusion",
        pipeline_attr="MotionDiffusionPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_HY_MOTION",
        required_outputs=("o6dp",),
    ),
    "hy_motion_1_0_lite": ReconModelRunnerSpec(
        model_id="hy_motion_1_0_lite",
        native_module="hymotion.pipeline.motion_diffusion",
        pipeline_attr="MotionDiffusionPipeline",
        env_worker_var="DERVGEN_RECON_WORKER_HY_MOTION_LITE",
        required_outputs=("o6dp",),
    ),
}

_RECON_MODEL_SPECS.update(HY_MOTION_SERVING_SPECS)


def _extract_prompt(inputs: dict[str, Any]) -> str:
    raw = inputs.get("prompt") or inputs.get("text") or ""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(
            "ERR_INVALID_INPUT: HY-Motion requires a non-empty UTF-8 'prompt' string (NEG-HM06)."
        )
    return raw.strip()


def _parse_hymotion_params(params: dict[str, Any]) -> HyMotionParamsV1:
    try:
        return HyMotionParamsV1.model_validate(params)
    except ValidationError as exc:
        raise ValueError(f"ERR_INVALID_INPUT: invalid HY-Motion params: {exc}") from exc


def _resolve_worker_cmd(service_name: str) -> str | None:
    if service_name == "hy_motion_1_0_lite":
        lite_cmd = os.environ.get("DERVGEN_RECON_WORKER_HY_MOTION_LITE", "").strip()
        if lite_cmd:
            return lite_cmd
    shared_cmd = os.environ.get("DERVGEN_RECON_WORKER_HY_MOTION", "").strip()
    return shared_cmd or None


class _BaseHyMotionAdapter(Rfc0116ServingAdapter):
    """Shared stateless Text-to-Motion serving adapter with dual-plane NEG-HM01 firewall."""

    commercial_allowed: bool = False
    license_id: str = "Tencent-HY-Motion-1.0-Community"
    enforce_commercial_firewall: bool = True
    required_state_dict_keys = ("dit.blocks.0.attn.qkv.weight", "final_layer.linear.weight")
    variant_name: str = "full"

    def assert_commercial_policy(self, params: dict[str, Any] | None = None) -> None:
        """Enforce commercial_only, EU-27/UK/GB/KR territory, MAU, and community opt-in."""
        eff = params or {}
        if "commercial_only" in eff and eff["commercial_only"] is not None:
            comm_only = bool(eff["commercial_only"])
        elif bool(eff.get("allow_non_commercial", False)) or self.allow_non_commercial:
            comm_only = False
        else:
            # Default fail-closed commercial gate unless explicitly opted out
            comm_only = not bool(eff.get("allow_restricted_community", False))

        raw_mau = eff.get("mau_estimate")
        mau_est = int(raw_mau) if raw_mau is not None else None
        territory = str(eff["territory"]) if eff.get("territory") is not None else None
        allow_comm_opt = bool(eff.get("allow_restricted_community", False))

        try:
            assert_restricted_community_policy(
                self.profile,
                commercial_only=comm_only,
                territory=territory,
                mau_estimate=mau_est,
                allow_restricted_community=allow_comm_opt,
            )
        except ContractValidationError as exc:
            raise CommercialLicenseViolationError(
                f"{CommercialLicenseViolationError.error_code}: {exc}",
                agent_fix_hint=exc.agent_fix_hint,
            ) from exc

    def _run_isolated_worker(
        self,
        worker_cmd: str,
        prompt: str,
        parsed: HyMotionParamsV1,
        num_frames: int,
        pretrained_dir: Path | None,
    ) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="hymotion_worker_") as tmp:
            req_path = Path(tmp) / "request.json"
            resp_path = Path(tmp) / "response.json"
            req_payload = {
                "service": self.meta.service_name,
                "variant": self.variant_name,
                "prompt": prompt,
                "num_frames": int(num_frames),
                "duration_sec": float(parsed.duration_sec),
                "fps": float(parsed.fps),
                "seed": int(parsed.seed),
                "cfg_scale": float(parsed.cfg_scale),
                "num_steps": int(parsed.num_steps),
                "disable_prompt_engineering": bool(parsed.disable_prompt_engineering),
                "sequential_offload": bool(self.profile.supports_offload),
                "cas_dir": str(self.cas_dir),
                "model_dir": str(pretrained_dir) if pretrained_dir is not None else "",
                "use_hf_models": os.environ.get("USE_HF_MODELS", "0") == "1",
            }
            req_path.write_text(json.dumps(req_payload), encoding="utf-8")
            argv = [
                *shlex.split(worker_cmd),
                "--request",
                str(req_path),
                "--response",
                str(resp_path),
            ]
            py_root = str(Path(__file__).resolve().parents[1])
            env = dict(os.environ)
            existing_pp = env.get("PYTHONPATH", "")
            if py_root not in existing_pp.split(os.pathsep):
                env["PYTHONPATH"] = (
                    f"{py_root}{os.pathsep}{existing_pp}" if existing_pp else py_root
                )
            proc = subprocess.run(  # noqa: S603
                argv, env=env, capture_output=True, text=True, timeout=600, check=False
            )
            if proc.returncode != 0 or not resp_path.is_file():
                raise Real3DRuntimeUnavailableError(
                    f"{Real3DRuntimeUnavailableError.error_code}: isolated HY-Motion worker "
                    f"failed (rc={proc.returncode}): {proc.stderr.strip()[:400]}",
                    agent_fix_hint=(
                        "Verify HY-Motion-1.0 / Qwen3-8B / CLIP-L CAS weights and CUDA GPU "
                        "availability, or run scripts/fetch_hymotion_assets.py --verify."
                    ),
                )
            return dict(json.loads(resp_path.read_text(encoding="utf-8")))

    def _format_response(
        self,
        o6dp_raw: np.ndarray,
        *,
        parsed: HyMotionParamsV1,
        is_mock: bool,
        inference_backend: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        arr = validate_o6dp_tensor(o6dp_raw, enforce_frame_bounds=True).astype(np.float32)
        out: dict[str, Any] = {
            "model_id": self.meta.service_name,
            "provenance": self.meta.service_name,
            "license_id": self.profile.license_id,
            "commercial_allowed": False,
            "compliance_tier": "research_only",
            "research_only": True,
            "weights_loaded": not bool(is_mock),
            "is_mock": bool(is_mock),
            "real_3d_model": not bool(is_mock),
            "inference_backend": inference_backend,
            "fps": float(HYMOTION_FPS),
            "frame_count": int(arr.shape[0]),
            "o6dp": encode_ndarray(arr),
            "sequential_offload_supported": bool(self.profile.supports_offload),
        }
        if parsed.return_format == "kinematics":
            kin = decode_o6dp_to_kinematics(
                arr,
                config=HyMotionDecodeConfig(
                    fps=float(HYMOTION_FPS),
                    apply_zero_slip_ik=bool(parsed.apply_zero_slip_ik),
                    provenance=self.meta.service_name,
                    license_id=self.profile.license_id,
                ),
            )
            out["joint_positions"] = encode_ndarray(kin.joint_positions)
            if kin.joint_rotations_xyzw is not None:
                out["joint_rotations_xyzw"] = encode_ndarray(kin.joint_rotations_xyzw)
            if kin.root_translations is not None:
                out["root_translations"] = encode_ndarray(kin.root_translations)
            out["joint_names"] = list(kin.joint_names)
            out["parent_indices"] = list(kin.parent_indices)
            out["kinematics_telemetry"] = kin.to_telemetry()
        if extra:
            for k, v in extra.items():
                out.setdefault(k, v)
        return out

    def _try_run_real_runtime(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
        pretrained_dir: Path | None,
    ) -> dict[str, Any] | None:
        prompt = _extract_prompt(inputs)
        parsed = _parse_hymotion_params(params)
        num_frames = round(float(parsed.duration_sec) * float(HYMOTION_FPS))
        if num_frames < HYMOTION_MIN_FRAMES or num_frames > HYMOTION_MAX_FRAMES:
            raise ValueError(
                f"ERR_INVALID_INPUT: duration_sec={parsed.duration_sec} maps to {num_frames} frames "
                f"outside [{HYMOTION_MIN_FRAMES}, {HYMOTION_MAX_FRAMES}] (NEG-HM06)."
            )

        runner = ReconModelRunnerRegistry.get_runner(self.meta.service_name)
        if runner is not None:
            raw_out = runner(
                pretrained_dir,
                {"prompt": prompt, "num_frames": num_frames},
                parsed.model_dump(),
            )
            if bool(raw_out.get("is_mock", False)):
                err = Real3DRuntimeUnavailableError(
                    f"ERR_WORKER_UNAVAILABLE: runner for '{self.meta.service_name}' "
                    "returned is_mock=True (NEG-207-08).",
                    agent_fix_hint="Replace mock runner with real HY-Motion weight-backed inference.",
                )
                err.error_code = "ERR_WORKER_UNAVAILABLE"
                raise err
            if "o6dp" not in raw_out:
                raise Real3DRuntimeUnavailableError(
                    f"{Real3DRuntimeUnavailableError.error_code}: runner for "
                    f"'{self.meta.service_name}' omitted required 'o6dp' array.",
                    agent_fix_hint="Return {'o6dp': np.ndarray((T, 201))} from registered runner.",
                )
            o6dp_arr = decode_ndarray(raw_out["o6dp"], dtype=np.float32)
            return self._format_response(
                o6dp_arr,
                parsed=parsed,
                is_mock=False,
                inference_backend=str(
                    raw_out.get("inference_backend", f"registered_{self.meta.service_name}")
                ),
                extra={
                    k: v
                    for k, v in raw_out.items()
                    if k not in ("o6dp", "inference_backend", "is_mock")
                },
            )

        worker_cmd = _resolve_worker_cmd(self.meta.service_name)
        if worker_cmd is not None:
            raw_out = self._run_isolated_worker(
                worker_cmd, prompt, parsed, num_frames, pretrained_dir
            )
            if bool(raw_out.get("is_mock", False)):
                err = Real3DRuntimeUnavailableError(
                    f"ERR_WORKER_UNAVAILABLE: isolated worker for '{self.meta.service_name}' "
                    "returned is_mock=True (NEG-207-08).",
                    agent_fix_hint="Replace mock HY-Motion worker with real weight-backed inference.",
                )
                err.error_code = "ERR_WORKER_UNAVAILABLE"
                raise err
            if "o6dp" not in raw_out:
                raise Real3DRuntimeUnavailableError(
                    f"{Real3DRuntimeUnavailableError.error_code}: worker omitted 'o6dp' output."
                )
            o6dp_arr = decode_ndarray(raw_out["o6dp"], dtype=np.float32)
            return self._format_response(
                o6dp_arr,
                parsed=parsed,
                is_mock=False,
                inference_backend=str(
                    raw_out.get("inference_backend", f"isolated_worker_{self.meta.service_name}")
                ),
                extra={
                    k: v
                    for k, v in raw_out.items()
                    if k not in ("o6dp", "inference_backend", "is_mock")
                },
            )
        return None

    def infer(self, inputs: dict[str, Any], params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Run HY-Motion inference with strict NEG-HM01/NEG-HM02/NEG-HM06 enforcement."""
        eff = dict(params or {})
        self.assert_commercial_policy(eff)
        _reject_untrusted_worker_cmd(eff)

        prompt = _extract_prompt(inputs)
        parsed = _parse_hymotion_params(eff)
        num_frames = round(float(parsed.duration_sec) * float(HYMOTION_FPS))

        pretrained_dir = self._find_pretrained_dir()
        real_out = self._try_run_real_runtime(inputs, eff, pretrained_dir)
        if real_out is not None:
            return real_out

        if not self._is_explicit_mock_allowed(eff) or bool(
            eff.get("require_native_runtime", False)
        ):
            env_var = HY_MOTION_SERVING_SPECS[self.meta.service_name].env_worker_var
            raise Real3DRuntimeUnavailableError(
                f"{Real3DRuntimeUnavailableError.error_code}: HY-Motion real GPU runtime or "
                f"isolated worker unavailable for '{self.meta.service_name}' (NEG-HM02).",
                agent_fix_hint=(
                    f"Configure {env_var}='python scripts/workers/hymotion_worker.py' with "
                    "verified CAS weights, register a ReconModelRunnerRegistry runner, or pass "
                    "allow_mock=True in isolated CPU unit tests."
                ),
            )

        o6dp_syn = build_synthetic_o6dp_walk_fixture(num_frames=num_frames)
        return self._format_response(
            o6dp_syn,
            parsed=parsed,
            is_mock=True,
            inference_backend=f"mock_{self.meta.service_name}",
            extra={"prompt": prompt},
        )


class HyMotion1Adapter(_BaseHyMotionAdapter):
    """Tencent HY-Motion 1.0 (1.0B DiT) stateless GPU serving adapter."""

    profile = MOTION_GEN_MODEL_PROFILES["hy_motion_1_0"]
    variant_name = "full"
    meta = AdapterMetadata(
        service_name="hy_motion_1_0",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )


class HyMotion1LiteAdapter(_BaseHyMotionAdapter):
    """Tencent HY-Motion 1.0 Lite (0.46B DiT, Colab L4 22.5GB sequential offload)."""

    profile = MOTION_GEN_MODEL_PROFILES["hy_motion_1_0_lite"]
    variant_name = "lite"
    meta = AdapterMetadata(
        service_name="hy_motion_1_0_lite",
        model_repo=profile.model_repo,
        role=profile.family,
        min_vram_gb=int(np.ceil(profile.min_vram_gb)),
    )


HY_MOTION_ADAPTER_CLASSES: dict[str, type[_BaseHyMotionAdapter]] = {
    "hy_motion_1_0": HyMotion1Adapter,
    "hy_motion_1_0_lite": HyMotion1LiteAdapter,
}
