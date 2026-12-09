"""Client transport and orchestration for Tencent HY-Motion 1.0 Text-to-Motion (SYN-RFC-0075).

Maintains strict one-way package layering (``synapse`` NEVER imports ``dervgen_serving``):
- Enforces Tier-1 ``ProviderRouter`` compliance policy (``NEG-HM01``) before network I/O.
- Dispatches to registered in-process test hooks, ``dervgen_serving`` HTTP endpoints
  (``/v1/hy_motion_1_0`` or ``/v1/hy_motion_1_0_lite``), or explicit ``allow_mock=True``
  fixtures for offline unit tests.
- Decodes returned ``o6dp (T, 201)`` tensors via pure-NumPy :mod:`synapse.mocap.hymotion_codec`
  with zero-slip IK and lossless ``.npz`` provenance persistence.
"""

from __future__ import annotations

import base64
import json
import math
import time
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.mocap.hymotion_codec import (
    HYMOTION_DEFAULT_LICENSE_ID,
    HYMOTION_FPS,
    HYMOTION_MAX_FRAMES,
    HYMOTION_MIN_FRAMES,
    HyMotionDecodeConfig,
    build_synthetic_o6dp_walk_fixture,
    decode_o6dp_to_kinematics,
    load_hymotion_stats,
)
from synapse.mocap.types import MocapKinematics
from synapse.orchestration.provider_router import ProviderRouter

__all__ = [
    "HyMotionModelId",
    "HyMotionRunnerCallable",
    "HyMotionRunnerRegistry",
    "TextToMotionConfig",
    "TextToMotionResult",
    "generate_text_to_motion",
]

HyMotionModelId = Literal["hy_motion_1_0", "hy_motion_1_0_lite"]
HyMotionRunnerCallable = Callable[[str, dict[str, Any]], dict[str, Any]]
_MAX_DECODED_BYTES = 128 * 1024 * 1024


class HyMotionRunnerRegistry:
    """In-process runner hook registry for isolated CPU unit tests."""

    _runners: ClassVar[dict[str, HyMotionRunnerCallable]] = {}

    @classmethod
    def register(cls, model_id: str, runner: HyMotionRunnerCallable) -> None:
        cls._runners[model_id.strip().lower()] = runner

    @classmethod
    def unregister(cls, model_id: str) -> None:
        cls._runners.pop(model_id.strip().lower(), None)

    @classmethod
    def get(cls, model_id: str) -> HyMotionRunnerCallable | None:
        return cls._runners.get(model_id.strip().lower())

    @classmethod
    def clear(cls) -> None:
        cls._runners.clear()


@dataclass(frozen=True)
class TextToMotionConfig:
    """Configuration for HY-Motion 1.0 Text-to-Motion generation."""

    model_id: HyMotionModelId = "hy_motion_1_0_lite"
    duration_sec: float = 4.0
    fps: float = HYMOTION_FPS
    seed: int = 42
    cfg_scale: float = 5.0
    num_steps: int = 50
    disable_prompt_engineering: bool = True
    apply_zero_slip_ik: bool = True
    strict_slip_gate: bool = False
    max_foot_slide_cm: float = 0.5
    serving_url: str | None = None
    stats_dir: str | Path | None = None
    output_dir: str | Path | None = None
    commercial_only: bool = True
    allow_restricted_community: bool = False
    territory: str | None = None
    mau_estimate: int | None = None
    allow_mock: bool = False
    timeout_seconds: float = 300.0


@dataclass
class TextToMotionResult:
    """Structured result emitted by :func:`generate_text_to_motion`."""

    prompt: str
    model_id: str
    kinematics: MocapKinematics
    o6dp: np.ndarray
    is_mock: bool = False
    inference_backend: str = ""
    elapsed_seconds: float = 0.0
    motion_npz_path: Path | None = None
    metadata_json_path: Path | None = None
    telemetry: dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize JSON-safe summary envelope for CLI ``--json`` and pipeline stages."""
        return {
            "prompt": self.prompt,
            "model_id": self.model_id,
            "provenance": self.kinematics.provenance,
            "license_id": self.kinematics.license_id,
            "commercial_allowed": False,
            "is_mock": self.is_mock,
            "inference_backend": self.inference_backend,
            "frame_count": int(self.kinematics.frame_count),
            "fps": float(self.kinematics.fps),
            "skeleton_convention": self.kinematics.skeleton_convention,
            "elapsed_seconds": round(float(self.elapsed_seconds), 4),
            "motion_npz": str(self.motion_npz_path) if self.motion_npz_path else None,
            "metadata_json": str(self.metadata_json_path) if self.metadata_json_path else None,
            "kinematics": self.kinematics.to_telemetry(),
            "telemetry": dict(self.telemetry),
        }


def _decode_wire_ndarray(value: Any) -> np.ndarray:
    """Decode a ``dervgen_serving`` zlib+base64 ndarray envelope without importing serving."""
    if isinstance(value, np.ndarray):
        return value.astype(np.float32, copy=False)
    if isinstance(value, dict) and value.get("__ndarray__"):
        shape = tuple(int(d) for d in value["shape"])
        dtype = np.dtype(str(value["dtype"]))
        expected = int(math.prod(shape)) * int(dtype.itemsize)
        if expected > _MAX_DECODED_BYTES:
            raise ContractValidationError("Decoded ndarray payload exceeds 128 MiB limit.")
        compressed = base64.b64decode(str(value["data"]).encode("ascii"))
        decompressor = zlib.decompressobj()
        raw = decompressor.decompress(compressed, _MAX_DECODED_BYTES + 1)
        if len(raw) > _MAX_DECODED_BYTES or decompressor.unconsumed_tail:
            raise ContractValidationError("Decoded ndarray payload exceeds 128 MiB limit.")
        tail = decompressor.flush()
        if len(raw) + len(tail) > _MAX_DECODED_BYTES:
            raise ContractValidationError("Decoded ndarray payload exceeds 128 MiB limit.")
        raw += tail
        if len(raw) != expected:
            raise ContractValidationError(
                f"Corrupt ndarray wire payload: {len(raw)} bytes != expected {expected}."
            )
        return np.frombuffer(raw, dtype=dtype).reshape(shape).astype(np.float32, copy=True)
    return np.asarray(value, dtype=np.float32)


def _post_serving_request(
    base_url: str,
    model_id: str,
    prompt: str,
    cfg: TextToMotionConfig,
) -> dict[str, Any]:
    url = base_url.strip().rstrip("/")
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ContractValidationError(
            f"Invalid serving_url {base_url!r}: must start with http:// or https://.",
            agent_fix_hint="Pass e.g. --serving-url http://127.0.0.1:8080.",
        )
    endpoint = f"{url}/v1/{model_id}"
    payload = {
        "service": model_id,
        "inputs": {"prompt": prompt},
        "params": {
            "duration_sec": float(cfg.duration_sec),
            "fps": float(cfg.fps),
            "seed": int(cfg.seed),
            "cfg_scale": float(cfg.cfg_scale),
            "num_steps": int(cfg.num_steps),
            "disable_prompt_engineering": bool(cfg.disable_prompt_engineering),
            "apply_zero_slip_ik": bool(cfg.apply_zero_slip_ik),
            "return_format": "o6dp",
            "commercial_only": bool(cfg.commercial_only),
            "allow_restricted_community": bool(cfg.allow_restricted_community),
            "territory": cfg.territory,
            "mau_estimate": cfg.mau_estimate,
            "allow_mock": bool(cfg.allow_mock),
        },
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    from synapse.bridge.http_security import safe_urlopen

    try:
        with safe_urlopen(req, timeout=float(cfg.timeout_seconds), allow_loopback=True) as resp:
            body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return dict(body.get("outputs") or body)
    except urllib.error.HTTPError as err:
        raw_err = err.read().decode("utf-8", errors="replace")
        if err.code in (400, 403):
            raise ContractValidationError(
                f"HY-Motion serving rejected request (HTTP {err.code}): {raw_err[:400]}",
                agent_fix_hint=(
                    "Check territory (exclude EU-27/UK/GB/KR), MAU <= 1M, "
                    "--allow-restricted-community, and valid prompt/duration."
                ),
            ) from err
        raise BackendUnavailableError(
            f"HY-Motion serving unavailable at {endpoint} (HTTP {err.code}): {raw_err[:400]}",
            agent_fix_hint=(
                "Start dervgen_serving with verified HY-Motion CAS weights and CUDA GPU, "
                "or pass --allow-mock in isolated CPU unit tests."
            ),
        ) from err
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BackendUnavailableError(
            f"Failed to reach HY-Motion serving at {endpoint}: {exc}",
            agent_fix_hint=(
                "Verify --serving-url points to a running dervgen_serving instance "
                "or pass --allow-mock in offline unit tests."
            ),
        ) from exc


def generate_text_to_motion(
    prompt: str,
    *,
    config: TextToMotionConfig | None = None,
) -> TextToMotionResult:
    """Generate grounded SMPL22 :class:`MocapKinematics` from a text prompt (SYN-RFC-0075)."""
    t0 = time.monotonic()
    cfg = config or TextToMotionConfig()

    clean_prompt = prompt.strip() if isinstance(prompt, str) else ""
    if not clean_prompt:
        raise ContractValidationError(
            "HY-Motion text-to-motion requires a non-empty prompt (NEG-HM06).",
            agent_fix_hint="Pass a descriptive motion prompt (e.g. 'a person walks forward').",
        )
    if float(cfg.fps) != HYMOTION_FPS:
        raise ContractValidationError(
            f"HY-Motion requires fps == {HYMOTION_FPS}, got {cfg.fps}.",
            agent_fix_hint=f"Set fps={HYMOTION_FPS}.",
        )
    num_frames = round(float(cfg.duration_sec) * float(cfg.fps))
    if num_frames < HYMOTION_MIN_FRAMES or num_frames > HYMOTION_MAX_FRAMES:
        raise ContractValidationError(
            f"duration_sec={cfg.duration_sec} maps to {num_frames} frames outside "
            f"[{HYMOTION_MIN_FRAMES}, {HYMOTION_MAX_FRAMES}] (NEG-HM06).",
            agent_fix_hint="Set duration_sec in [0.67, 12.0] seconds.",
        )

    # 1. Enforce NEG-HM01 policy via Tier-1 ProviderRouter BEFORE any I/O
    router = ProviderRouter(commercial_only=cfg.commercial_only)
    route = router.resolve(
        cfg.model_id,
        commercial_only=cfg.commercial_only,
        territory=cfg.territory,
        mau_estimate=cfg.mau_estimate,
        allow_restricted_community=cfg.allow_restricted_community,
    )

    stats = load_hymotion_stats(cfg.stats_dir) if cfg.stats_dir is not None else None

    # 2. Dispatch: in-process test hook -> HTTP serving -> explicit allow_mock -> ExitCode 30
    hook = HyMotionRunnerRegistry.get(cfg.model_id)
    is_mock = False
    is_normalized = False
    inference_backend = ""
    extra_telemetry: dict[str, Any] = {"route_endpoint": route.endpoint_hint}

    if hook is not None:
        raw_resp = hook(
            clean_prompt,
            {
                "model_id": cfg.model_id,
                "num_frames": num_frames,
                "duration_sec": cfg.duration_sec,
                "seed": cfg.seed,
            },
        )
        o6dp = _decode_wire_ndarray(raw_resp["o6dp"])
        is_mock = bool(raw_resp.get("is_mock", False))
        is_normalized = bool(raw_resp.get("is_normalized", False))
        inference_backend = str(raw_resp.get("inference_backend", f"hook_{cfg.model_id}"))
    elif cfg.serving_url:
        raw_resp = _post_serving_request(cfg.serving_url, cfg.model_id, clean_prompt, cfg)
        if "o6dp" not in raw_resp:
            raise BackendUnavailableError(
                f"HY-Motion serving response for {cfg.model_id!r} omitted 'o6dp' payload.",
                agent_fix_hint="Verify dervgen_serving HY-Motion adapter version.",
            )
        o6dp = _decode_wire_ndarray(raw_resp["o6dp"])
        is_mock = bool(raw_resp.get("is_mock", False))
        is_normalized = bool(raw_resp.get("is_normalized", False))
        inference_backend = str(raw_resp.get("inference_backend", f"serving_{cfg.model_id}"))
        if "peak_vram_gb" in raw_resp:
            extra_telemetry["peak_vram_gb"] = raw_resp["peak_vram_gb"]
    elif cfg.allow_mock:
        o6dp = build_synthetic_o6dp_walk_fixture(num_frames=num_frames).astype(np.float32)
        is_mock = True
        inference_backend = f"mock_{cfg.model_id}"
    else:
        raise BackendUnavailableError(
            f"HY-Motion backend unavailable for '{cfg.model_id}': no --serving-url configured "
            "and allow_mock=False (NEG-HM02).",
            agent_fix_hint=(
                "Start dervgen_serving and pass --serving-url http://127.0.0.1:8080, "
                "or pass --allow-mock in offline CPU unit tests."
            ),
        )

    kin = decode_o6dp_to_kinematics(
        o6dp,
        config=HyMotionDecodeConfig(
            fps=float(cfg.fps),
            is_normalized=is_normalized,
            apply_zero_slip_ik=bool(cfg.apply_zero_slip_ik),
            strict_slip_gate=bool(cfg.strict_slip_gate),
            max_foot_slide_cm=float(cfg.max_foot_slide_cm),
            provenance=cfg.model_id,
            license_id=HYMOTION_DEFAULT_LICENSE_ID,
        ),
        stats=stats,
    )

    motion_npz_path: Path | None = None
    metadata_json_path: Path | None = None
    if cfg.output_dir is not None:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        motion_npz_path = kin.to_npz(out_dir / "motion.npz")
        metadata_json_path = out_dir / "metadata.json"

    elapsed = time.monotonic() - t0
    result = TextToMotionResult(
        prompt=clean_prompt,
        model_id=cfg.model_id,
        kinematics=kin,
        o6dp=np.asarray(o6dp, dtype=np.float32),
        is_mock=is_mock,
        inference_backend=inference_backend,
        elapsed_seconds=elapsed,
        motion_npz_path=motion_npz_path,
        metadata_json_path=metadata_json_path,
        telemetry=extra_telemetry,
    )
    if metadata_json_path is not None:
        metadata_json_path.write_text(
            json.dumps(result.to_summary_dict(), indent=2),
            encoding="utf-8",
        )
    return result
