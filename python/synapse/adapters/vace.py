"""Wan2.1-VACE unified video generation and editing adapter.

Implements the ``VaceAdapter`` — a whitebox adapter built on the Wan2.1-VACE
unified framework that consolidates Reference-to-Video (R2V),
Video-to-Video (V2V), and Masked Video-to-Video (MV2V) into a single
Video Condition Unit (VCU) interface.

The VCU unifies heterogeneous conditioning inputs — text prompts (T),
reference frame sequences (F), and spatiotemporal masks (M) — into a
single uniform condition tensor V = [T; F; M] that is consumed by the
VACE DiT backbone.

This adapter co-exists with the original ``WanAdapter`` (7-channel
ControlNeXt conditioning) and can be selected via the
``ConditionMode`` enum.

Transport backends reuse the existing ``WanBackendTransport`` ABC.
"""

from __future__ import annotations

import base64
import enum
import hashlib
import http.client
import inspect
import io
import json
import logging
import math
import os
import urllib.error
import urllib.parse
import urllib.request
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from synapse.adapters.base import (
    AdapterTier,
    PreparedConditionPayload,
    VideoGenerationConfig,
    VideoModelAdapter,
    VideoResult,
    register_adapter,
)
from synapse.errors import BackendUnavailableError, ContractValidationError

if TYPE_CHECKING:
    from synapse.fgpp.frame import FGPPSequence

logger = logging.getLogger(__name__)

_MAX_VACE_DECODED_BYTES: int = 256 * 1024 * 1024  # 256 MiB decompression ceiling

__all__ = [
    "ConditionMode",
    "DiffusersVaceBackend",
    "FoundaryVaceBackend",
    "MockVaceBackend",
    "VCUPayload",
    "VaceAdapter",
    "VaceBackendTransport",
    "VaceTaskMode",
]

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ConditionMode(enum.Enum):
    """Conditioning mode selector.

    Attributes:
        FGPP_7CH: Legacy 7-channel ControlNeXt conditioning (WanAdapter).
        VCU_UNIFIED: VACE Video Condition Unit unified interface.
    """

    FGPP_7CH = "fgpp_7ch"
    VCU_UNIFIED = "vcu_unified"


class VaceTaskMode(enum.Enum):
    """VACE task mode selector.

    Attributes:
        REFERENCE_TO_VIDEO: Reference-Anything — guide generation from
            reference characters, styles, or objects.
        VIDEO_TO_VIDEO: Full-frame video editing (style transfer,
            colorisation, structural alteration).
        MASKED_VIDEO_TO_VIDEO: Spatiotemporal masked editing
            (inpainting, outpainting, object swapping).
    """

    REFERENCE_TO_VIDEO = "r2v"
    VIDEO_TO_VIDEO = "v2v"
    MASKED_VIDEO_TO_VIDEO = "mv2v"


# ---------------------------------------------------------------------------
# VCU Payload
# ---------------------------------------------------------------------------


@dataclass
class VCUPayload:
    """Video Condition Unit payload: V = [T; F; M].

    Encodes the unified condition tensor that VACE consumes, fusing
    text embeddings, reference frame features, and spatiotemporal masks
    into a single conditioning signal.

    Attributes:
        text_embedding: Text condition vector ``[D_text]`` float32.
            Extracted from CLIP/T5 text encoder.
        reference_frames: Optional reference frame sequence
            ``[N_ref, H, W, 3]`` uint8 sRGB.  Used in R2V mode.
        spatiotemporal_mask: Optional binary mask ``[T, H, W]`` float32
            in [0, 1].  Defines editable regions in MV2V mode.
        task_mode: Which VACE task to execute.
        fgpp_control_tensor: Optional FGPP-derived 7-channel control
            ``[7, T, H, W]`` float32 for hybrid conditioning.
    """

    text_embedding: np.ndarray | None = None  # [D_text] float32
    reference_frames: np.ndarray | None = None  # [N_ref, H, W, 3] uint8
    spatiotemporal_mask: np.ndarray | None = None  # [T, H, W] float32
    task_mode: VaceTaskMode = VaceTaskMode.REFERENCE_TO_VIDEO
    fgpp_control_tensor: np.ndarray | None = None  # [7, T, H, W] float32


# ---------------------------------------------------------------------------
# VACE Backend Transport ABC
# ---------------------------------------------------------------------------


class VaceBackendTransport(ABC):
    """Abstract transport for VACE inference submission.

    Subclasses must implement ``submit`` (which runs the actual
    inference) and ``is_available`` (health/readiness probe).
    """

    @abstractmethod
    def submit(
        self,
        vcu_payload: VCUPayload,
        conditions: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """Submit a VCU payload and return generated/edited frames.

        Args:
            vcu_payload: The unified VCU condition payload.
            conditions: Standard condition payload (text, keyframes, etc.).
            config: Generation configuration.

        Returns:
            ``[T, H, W, 3]`` uint8 sRGB frames.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the backend can accept work."""
        ...


class MockVaceBackend(VaceBackendTransport):
    """Deterministic CPU-only VACE backend for testing.

    Generates a gradient pattern modulated by task mode for
    deterministic output validation.
    """

    def submit(
        self,
        vcu_payload: VCUPayload,
        conditions: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """Generate deterministic test frames.

        The output encodes task_mode in the blue channel intensity:
        R2V=64, V2V=128, MV2V=192.

        Args:
            vcu_payload: VCU payload (task_mode determines pattern).
            conditions: Standard conditions.
            config: Generation config.

        Returns:
            ``[T, H, W, 3]`` uint8 deterministic frames.
        """
        rng = np.random.RandomState(config.seed)

        t, h, w = config.num_frames, config.height, config.width
        frames = np.zeros((t, h, w, 3), dtype=np.uint8)

        # Encode task mode in blue channel
        mode_intensity: dict[VaceTaskMode, int] = {
            VaceTaskMode.REFERENCE_TO_VIDEO: 64,
            VaceTaskMode.VIDEO_TO_VIDEO: 128,
            VaceTaskMode.MASKED_VIDEO_TO_VIDEO: 192,
        }
        blue_val = mode_intensity.get(vcu_payload.task_mode, 128)

        for i in range(t):
            # Gradient in R, noise in G, mode in B
            grad = np.linspace(0, 255, w, dtype=np.uint8)
            frames[i, :, :, 0] = np.broadcast_to(grad, (h, w))
            frames[i, :, :, 1] = rng.randint(0, 128, (h, w), dtype=np.uint8)
            frames[i, :, :, 2] = blue_val

            # Apply mask modulation in MV2V mode
            if (
                vcu_payload.task_mode == VaceTaskMode.MASKED_VIDEO_TO_VIDEO
                and vcu_payload.spatiotemporal_mask is not None
                and i < vcu_payload.spatiotemporal_mask.shape[0]
            ):
                mask_slice = vcu_payload.spatiotemporal_mask[i]  # [H, W]
                # Darken unmasked regions
                mask_u8 = (mask_slice * 255).astype(np.uint8)
                mask_h, mask_w = mask_u8.shape[:2]
                crop_h, crop_w = min(mask_h, h), min(mask_w, w)
                frames[i, :crop_h, :crop_w, 0] = (
                    frames[i, :crop_h, :crop_w, 0].astype(np.float32)
                    * mask_u8[:crop_h, :crop_w].astype(np.float32)
                    / 255.0
                ).astype(np.uint8)

        return frames

    def is_available(self) -> bool:
        """Mock backend is always available."""
        return True


def _encode_vace_ndarray(arr: np.ndarray) -> dict[str, Any]:
    """Encode a NumPy array into a compact zlib-compressed base64 JSON envelope."""
    contiguous = np.ascontiguousarray(arr)
    compressed = zlib.compress(contiguous.tobytes(), level=3)
    return {
        "__ndarray__": True,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "encoding": "zlib_b64",
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def _decode_vace_ndarray(
    value: Any,
    *,
    max_bytes: int = _MAX_VACE_DECODED_BYTES,
) -> np.ndarray:
    """Decode a response frames payload from ndarray envelope, base64 .npy, or nested list."""
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict) and value.get("__ndarray__"):
        raw_shape = value.get("shape")
        if not isinstance(raw_shape, (list, tuple)):
            raise ValueError("Invalid __ndarray__ envelope: 'shape' must be a list of ints.")
        shape = tuple(int(d) for d in raw_shape)
        if any(d < 0 for d in shape):
            raise ValueError(f"Invalid __ndarray__ envelope: negative shape {shape}.")
        src_dtype = np.dtype(str(value["dtype"]))
        expected_bytes = int(math.prod(shape)) * int(src_dtype.itemsize)
        if expected_bytes > max_bytes:
            raise ValueError(
                f"Decoded array size {expected_bytes} bytes exceeds ceiling {max_bytes} bytes."
            )
        compressed = base64.b64decode(str(value["data"]).encode("ascii"))
        decompressor = zlib.decompressobj()
        raw_bytes = decompressor.decompress(compressed, max_bytes + 1)
        if len(raw_bytes) > max_bytes or decompressor.unconsumed_tail:
            raise ValueError(f"Decompressed payload exceeds ceiling {max_bytes} bytes.")
        tail = decompressor.flush()
        if len(raw_bytes) + len(tail) > max_bytes:
            raise ValueError(f"Decompressed payload exceeds ceiling {max_bytes} bytes.")
        raw_bytes += tail
        if len(raw_bytes) != expected_bytes:
            raise ValueError(
                f"Decompressed byte length {len(raw_bytes)} != expected {expected_bytes}."
            )
        return np.frombuffer(raw_bytes, dtype=src_dtype).reshape(shape).copy()
    if isinstance(value, str):
        raw = base64.b64decode(value.encode("ascii"))
        if len(raw) > max_bytes:
            raise ValueError(f"Base64 .npy payload exceeds ceiling {max_bytes} bytes.")
        arr = np.load(io.BytesIO(raw), allow_pickle=False)
        if not isinstance(arr, np.ndarray):
            raise ValueError("Expected a single ndarray inside base64 .npy payload.")
        return arr
    return np.asarray(value)


def _normalize_vace_frames_u8(frames: np.ndarray) -> np.ndarray:
    """Validate and convert backend output frames into ``[T, H, W, 3]`` uint8 sRGB."""
    arr = np.asarray(frames)
    if arr.ndim == 5 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 4 or arr.shape[-1] != 3 or arr.shape[0] == 0:
        raise BackendUnavailableError(
            f"VACE backend returned invalid frame tensor shape {arr.shape}; expected [T, H, W, 3].",
            agent_fix_hint="Ensure the VACE serving endpoint returns [T, H, W, 3] RGB frames.",
        )
    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise BackendUnavailableError(
                "VACE backend returned non-finite (NaN/Inf) frame values.",
                agent_fix_hint="Inspect VACE serving GPU weights and inference precision.",
            )
        max_val = float(np.max(arr))
        min_val = float(np.min(arr))
        if min_val >= -1e-3 and max_val <= 1.0 + 1e-3:
            scaled = np.clip(arr, 0.0, 1.0) * 255.0
        elif min_val >= -1.0 - 1e-3 and max_val <= 1.0 + 1e-3:
            scaled = np.clip((arr + 1.0) * 0.5, 0.0, 1.0) * 255.0
        else:
            scaled = np.clip(arr, 0.0, 255.0)
        return np.asarray(np.rint(scaled), dtype=np.uint8)
    return np.asarray(np.clip(arr, 0, 255), dtype=np.uint8)


def _json_safe_extra(extra: dict[str, Any]) -> dict[str, Any]:
    """Keep only JSON-serializable scalar/list/dict entries from config.extra."""
    out: dict[str, Any] = {}
    for k, v in extra.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[str(k)] = v
        elif isinstance(v, (list, tuple)) and all(
            isinstance(item, (str, int, float, bool)) or item is None for item in v
        ):
            out[str(k)] = list(v)
    return out


def _generate_vace_traceparent() -> str:
    """Generate a minimal W3C ``traceparent`` header value."""
    return f"00-{os.urandom(16).hex()}-{os.urandom(8).hex()}-01"


def _validate_vace_inputs(
    vcu_payload: VCUPayload,
    config: VideoGenerationConfig,
) -> None:
    """Validate VACE task mode, output resolution, and optional VCU tensors."""
    if not isinstance(vcu_payload.task_mode, VaceTaskMode):
        raise ContractValidationError(
            f"Unsupported VACE task_mode: {vcu_payload.task_mode!r}",
            agent_fix_hint="Use VaceTaskMode.REFERENCE_TO_VIDEO ('r2v'), VIDEO_TO_VIDEO ('v2v'), or MASKED_VIDEO_TO_VIDEO ('mv2v').",
        )
    if config.num_frames < 1 or config.height < 1 or config.width < 1:
        raise ContractValidationError(
            f"Invalid VACE output dimensions: num_frames={config.num_frames}, "
            f"height={config.height}, width={config.width}.",
            agent_fix_hint="Provide positive num_frames, height, and width in VideoGenerationConfig.",
        )
    if vcu_payload.reference_frames is not None:
        ref = np.asarray(vcu_payload.reference_frames)
        if ref.ndim != 4 or ref.shape[-1] != 3:
            raise ContractValidationError(
                f"Invalid reference_frames shape {ref.shape}; expected [N_ref, H, W, 3].",
                agent_fix_hint="Stack RGB reference images into shape [N_ref, H, W, 3].",
            )
    if vcu_payload.spatiotemporal_mask is not None:
        mask = np.asarray(vcu_payload.spatiotemporal_mask)
        if mask.ndim != 3:
            raise ContractValidationError(
                f"Invalid spatiotemporal_mask shape {mask.shape}; expected [T, H, W].",
                agent_fix_hint="Provide spatiotemporal_mask as [T, H, W] float32 in [0, 1].",
            )


class FoundaryVaceBackend(VaceBackendTransport):
    """SSRF-safe HTTP backend connecting ``VaceAdapter`` to ``dervgen_serving``.

    Targets ``/v1/vace`` or ``/v1/wan4_open`` (or any explicit endpoint path),
    serialising VACE ``mode`` (``r2v`` / ``v2v`` / ``mv2v``), control tensors,
    spatiotemporal masks, reference frames, and prompts.

    - HTTP 4xx (including 403 commercial policy rejection) raises
      :class:`~synapse.errors.ContractValidationError` (exit code 10).
    - HTTP 5xx, network errors, timeouts, or malformed responses raise
      :class:`~synapse.errors.BackendUnavailableError` (exit code 30).
    """

    def __init__(
        self,
        endpoint_url: str = "http://127.0.0.1:8080/v1/wan4_open",
        timeout_s: float = 120.0,
        traceparent: str | None = None,
        allow_loopback: bool = True,
        default_path: str = "/v1/wan4_open",
    ) -> None:
        from synapse.bridge.http_security import validate_safe_url

        if not endpoint_url or not isinstance(endpoint_url, str):
            raise ContractValidationError(
                f"Invalid FoundaryVaceBackend endpoint_url: {endpoint_url!r}",
                agent_fix_hint="Provide an http:// or https:// URL for the VACE serving endpoint.",
            )
        parsed = urllib.parse.urlparse(endpoint_url.strip())
        if parsed.scheme.lower() in ("http", "https") and parsed.path in ("", "/"):
            norm_path = default_path if default_path.startswith("/") else f"/{default_path}"
            endpoint_url = urllib.parse.urlunparse(
                (parsed.scheme, parsed.netloc, norm_path, "", parsed.query, "")
            )
        else:
            endpoint_url = endpoint_url.strip()

        validate_safe_url(endpoint_url, allow_loopback=allow_loopback)
        self.endpoint_url = endpoint_url
        self.timeout_s = float(timeout_s)
        self._allow_loopback = bool(allow_loopback)
        self._upstream_traceparent = traceparent

    def _service_name(self) -> str:
        parsed = urllib.parse.urlparse(self.endpoint_url)
        parts = [p for p in parsed.path.split("/") if p]
        return parts[-1] if parts else "vace"

    def submit(
        self,
        vcu_payload: VCUPayload,
        conditions: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """POST a VACE request to the configured serving endpoint."""
        from synapse.bridge.http_security import safe_urlopen, validate_safe_url

        _validate_vace_inputs(vcu_payload, config)
        validate_safe_url(self.endpoint_url, allow_loopback=self._allow_loopback)

        mode_str = vcu_payload.task_mode.value
        prompt = conditions.text_prompt or str(config.extra.get("prompt", ""))
        negative_prompt = conditions.negative_prompt or str(config.extra.get("negative_prompt", ""))

        control_tensor = (
            vcu_payload.fgpp_control_tensor
            if vcu_payload.fgpp_control_tensor is not None
            else conditions.control_tensor
        )
        inputs_payload: dict[str, Any] = {
            "mode": mode_str,
            "task_mode": mode_str,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
        }
        if control_tensor is not None:
            inputs_payload["control_tensor"] = _encode_vace_ndarray(control_tensor)
        if vcu_payload.reference_frames is not None and vcu_payload.reference_frames.shape[0] > 0:
            inputs_payload["reference_frames"] = _encode_vace_ndarray(vcu_payload.reference_frames)
        if vcu_payload.spatiotemporal_mask is not None:
            inputs_payload["spatiotemporal_mask"] = _encode_vace_ndarray(
                vcu_payload.spatiotemporal_mask
            )
        if conditions.keyframe_images:
            inputs_payload["keyframe_images"] = [
                _encode_vace_ndarray(kf) for kf in conditions.keyframe_images
            ]

        params_payload: dict[str, Any] = {
            "variant": "vace",
            "mode": mode_str,
            "task_mode": mode_str,
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_frames": int(config.num_frames),
            "num_views": int(config.num_frames),
            "height": int(config.height),
            "width": int(config.width),
            "fps": float(config.fps),
            "seed": int(config.seed),
            "guidance_scale": float(config.guidance_scale),
            "num_inference_steps": int(config.num_inference_steps),
            **_json_safe_extra(config.extra),
        }

        request_envelope: dict[str, Any] = {
            "service": self._service_name(),
            "mode": mode_str,
            "prompt": prompt,
            "inputs": inputs_payload,
            "params": params_payload,
        }
        body = json.dumps(request_envelope).encode("utf-8")
        traceparent = (
            self._upstream_traceparent
            if self._upstream_traceparent
            else _generate_vace_traceparent()
        )
        idempotency_key = hashlib.sha256(body).hexdigest()

        req = urllib.request.Request(
            self.endpoint_url,
            data=body,
            headers={
                "Content-Type": "application/json",
                "Idempotency-Key": idempotency_key,
                "traceparent": traceparent,
            },
            method="POST",
        )

        try:
            with safe_urlopen(
                req,
                timeout=self.timeout_s,
                allow_loopback=self._allow_loopback,
            ) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:512]
            except OSError:
                err_body = str(exc)
            if 400 <= exc.code < 500:
                raise ContractValidationError(
                    f"VACE endpoint {self.endpoint_url} rejected request with HTTP {exc.code}: {err_body}",
                    agent_fix_hint=(
                        "Check VACE mode ('r2v'/'v2v'/'mv2v'), input shapes, and commercial policy."
                    ),
                ) from exc
            raise BackendUnavailableError(
                f"VACE endpoint {self.endpoint_url} returned HTTP {exc.code}: {err_body}",
                agent_fix_hint=(
                    "Ensure the dervgen_serving VACE/wan4_open model weights are loaded and GPU is healthy."
                ),
            ) from exc
        except (
            urllib.error.URLError,
            OSError,
            TimeoutError,
            http.client.HTTPException,
            json.JSONDecodeError,
        ) as exc:
            raise BackendUnavailableError(
                f"Cannot reach or decode VACE endpoint {self.endpoint_url}: {exc}",
                agent_fix_hint=(
                    "Verify the dervgen_serving container is running and reachable at the configured URL."
                ),
            ) from exc

        if not isinstance(resp_data, dict):
            raise BackendUnavailableError(
                f"VACE endpoint {self.endpoint_url} returned non-object JSON response.",
                agent_fix_hint="Inspect dervgen_serving response format for /v1/vace or /v1/wan4_open.",
            )

        if resp_data.get("status") == "error":
            err_msg = str(
                resp_data.get("error_message") or resp_data.get("error") or "unknown error"
            )
            if resp_data.get("exit_code") == 10:
                raise ContractValidationError(
                    f"VACE endpoint reported contract error: {err_msg}",
                    agent_fix_hint=str(
                        resp_data.get("agent_fix_hint")
                        or "Verify VACE request payload and commercial license policy."
                    ),
                )
            raise BackendUnavailableError(
                f"VACE endpoint reported error: {err_msg}",
                agent_fix_hint=str(
                    resp_data.get("agent_fix_hint")
                    or "Check dervgen_serving logs and GPU model availability."
                ),
            )

        outputs_obj = resp_data.get("outputs")
        raw_frames: Any = None
        if "frames" in resp_data:
            raw_frames = resp_data["frames"]
        elif isinstance(outputs_obj, dict):
            for key in ("frames", "video_frames", "multiview_video_frames"):
                if key in outputs_obj:
                    raw_frames = outputs_obj[key]
                    break

        if raw_frames is None:
            raise BackendUnavailableError(
                f"VACE endpoint {self.endpoint_url} response missing frame tensor "
                "(expected 'frames', 'outputs.frames', 'outputs.video_frames', or 'outputs.multiview_video_frames').",
                agent_fix_hint="Verify the VACE serving endpoint returns video frames in its JSON payload.",
            )

        try:
            decoded = _decode_vace_ndarray(raw_frames)
        except (ValueError, TypeError, zlib.error) as exc:
            raise BackendUnavailableError(
                f"Failed to decode frame tensor from VACE endpoint {self.endpoint_url}: {exc}",
                agent_fix_hint="Ensure the serving endpoint returns a valid ndarray envelope or RGB list.",
            ) from exc

        return _normalize_vace_frames_u8(decoded)

    def is_available(self) -> bool:
        """Probe ``/health``, ``/healthz``, or the endpoint URL via SSRF-safe HTTP."""
        from synapse.bridge.http_security import safe_urlopen, validate_safe_url

        try:
            validate_safe_url(self.endpoint_url, allow_loopback=self._allow_loopback)
        except (ContractValidationError, ValueError) as exc:
            logger.debug("VACE endpoint URL validation failed for %r: %s", self.endpoint_url, exc)
            return False

        parsed = urllib.parse.urlparse(self.endpoint_url)
        health_urls = (
            urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "/health", "", "", "")),
            urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "/healthz", "", "", "")),
            self.endpoint_url,
        )
        probe_timeout = min(self.timeout_s, 5.0)
        for url in health_urls:
            try:
                with safe_urlopen(
                    url,
                    timeout=probe_timeout,
                    allow_loopback=self._allow_loopback,
                ) as resp:
                    if resp.status in (200, 204):
                        return True
            except urllib.error.HTTPError as exc:
                if exc.code in (200, 204, 405):
                    return True
            except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
                logger.debug("VACE probe failed for %r: %s", url, exc)
                continue
        return False


class DiffusersVaceBackend(VaceBackendTransport):
    """Local Diffusers backend for Wan2.1-VACE inference.

    Lazily imports ``torch`` and ``diffusers`` (``WanVACEPipeline`` or
    ``DiffusionPipeline.from_pretrained``), loads local weights from
    ``model_path``, and fails closed with :class:`~synapse.errors.BackendUnavailableError`
    (exit code 30) if dependencies or local weights are absent.
    """

    def __init__(
        self,
        model_path: str | Path = "",
        device: str | None = None,
        torch_dtype: Any | None = None,
        pipeline: Any | None = None,
        enable_cpu_offload: bool = False,
    ) -> None:
        self.model_path = str(model_path) if model_path is not None else ""
        self._device_str = device
        self._torch_dtype = torch_dtype
        self._pipeline = pipeline
        self._enable_cpu_offload = bool(enable_cpu_offload)
        self._initialized = pipeline is not None

    def is_available(self) -> bool:
        """Return True if pre-injected pipeline exists or torch/diffusers + local weights exist."""
        if self._pipeline is not None:
            return True
        if not self.model_path or not Path(self.model_path).exists():
            return False
        import importlib.util

        return bool(importlib.util.find_spec("torch") and importlib.util.find_spec("diffusers"))

    def _ensure_initialized(self) -> None:
        """Lazily validate weights and load the Diffusers VACE pipeline."""
        if self._initialized and self._pipeline is not None:
            return

        if not self.model_path:
            raise BackendUnavailableError(
                "DiffusersVaceBackend requires a non-empty local 'model_path' to VACE weights.",
                agent_fix_hint=(
                    "Pass model_path pointing to a local Wan2.1-VACE Diffusers checkpoint directory."
                ),
            )
        weight_path = Path(self.model_path)
        if not weight_path.exists():
            raise BackendUnavailableError(
                f"Local VACE weights not found at '{weight_path}'.",
                agent_fix_hint=(
                    f"Download or mount Wan2.1-VACE weights at '{weight_path}', "
                    "or configure FoundaryVaceBackend with a live serving_url."
                ),
            )

        try:
            import torch
        except ImportError as exc:
            raise BackendUnavailableError(
                "PyTorch is required for DiffusersVaceBackend but is not installed.",
                agent_fix_hint="Install PyTorch and GPU extras: pip install 'synapse[gpu]'",
            ) from exc

        try:
            import diffusers
        except ImportError as exc:
            raise BackendUnavailableError(
                "diffusers is required for DiffusersVaceBackend but is not installed.",
                agent_fix_hint="Install diffusers: pip install 'synapse[gpu]' or pip install diffusers",
            ) from exc

        device = self._device_str or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = self._torch_dtype
        if dtype is None:
            if device.startswith("cuda"):
                use_bf16 = False
                try:
                    use_bf16 = bool(torch.cuda.is_bf16_supported())
                    if use_bf16:
                        cap = torch.cuda.get_device_capability(0)
                        if (
                            isinstance(cap, tuple)
                            and cap
                            and isinstance(cap[0], int)
                            and cap[0] < 8
                        ):
                            use_bf16 = False
                except (RuntimeError, AttributeError, AssertionError, ValueError):
                    use_bf16 = False
                dtype = torch.bfloat16 if use_bf16 else torch.float16
            else:
                dtype = torch.float32

        pipeline_cls = getattr(diffusers, "WanVACEPipeline", None) or getattr(
            diffusers, "DiffusionPipeline", None
        )
        if pipeline_cls is None:
            raise BackendUnavailableError(
                "Installed diffusers does not expose WanVACEPipeline or DiffusionPipeline.",
                agent_fix_hint="Upgrade diffusers to a version supporting WanVACEPipeline.",
            )

        try:
            pipe = pipeline_cls.from_pretrained(
                str(weight_path),
                torch_dtype=dtype,
                local_files_only=True,
            )
            if self._enable_cpu_offload and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            elif hasattr(pipe, "to"):
                pipe = pipe.to(device)
        except (OSError, RuntimeError, ValueError, TypeError, AttributeError, ImportError) as exc:
            raise BackendUnavailableError(
                f"Failed to load VACE Diffusers pipeline from '{weight_path}': {exc}",
                agent_fix_hint=(
                    f"Verify '{weight_path}' contains a complete Diffusers VACE model directory."
                ),
            ) from exc

        self._pipeline = pipe
        self._initialized = True

    def submit(
        self,
        vcu_payload: VCUPayload,
        conditions: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """Run local Diffusers VACE inference and return ``[T, H, W, 3]`` uint8 frames."""
        _validate_vace_inputs(vcu_payload, config)
        self._ensure_initialized()

        if self._pipeline is None:
            raise BackendUnavailableError(
                "DiffusersVaceBackend pipeline is not initialized.",
                agent_fix_hint="Provide valid local VACE weights in model_path.",
            )

        prompt = conditions.text_prompt or str(config.extra.get("prompt", ""))
        negative_prompt = conditions.negative_prompt or config.extra.get("negative_prompt")

        generator: Any = None
        try:
            import torch

            pipe_device = getattr(self._pipeline, "device", "cpu")
            gen_device = "cpu" if str(pipe_device) == "cpu" else pipe_device
            generator = torch.Generator(device=gen_device)
            generator.manual_seed(int(config.seed))
        except (ImportError, RuntimeError, TypeError, ValueError):
            generator = None

        call_kwargs: dict[str, Any] = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "num_frames": int(config.num_frames),
            "height": int(config.height),
            "width": int(config.width),
            "guidance_scale": float(config.guidance_scale),
            "num_inference_steps": int(config.num_inference_steps),
            "generator": generator,
            "output_type": "np",
        }

        # Pass optional VACE conditioning arguments when supported by the pipeline callable
        optional_vace_kwargs: dict[str, Any] = {"mode": vcu_payload.task_mode.value}
        if vcu_payload.reference_frames is not None and vcu_payload.reference_frames.shape[0] > 0:
            optional_vace_kwargs["reference_images"] = [
                vcu_payload.reference_frames[i]
                for i in range(vcu_payload.reference_frames.shape[0])
            ]
        if vcu_payload.spatiotemporal_mask is not None:
            optional_vace_kwargs["mask"] = vcu_payload.spatiotemporal_mask
        if conditions.keyframe_images:
            optional_vace_kwargs["video"] = conditions.keyframe_images
        fgpp_ctrl = (
            vcu_payload.fgpp_control_tensor
            if vcu_payload.fgpp_control_tensor is not None
            else conditions.control_tensor
        )
        if fgpp_ctrl is not None:
            optional_vace_kwargs["control_tensor"] = fgpp_ctrl
            optional_vace_kwargs["fgpp_control_tensor"] = fgpp_ctrl
            if "conditioning_frames" not in optional_vace_kwargs:
                # Provide 7ch FGPP depth/normal/radiance stack for VACE conditioning encoders
                optional_vace_kwargs["conditioning_frames"] = fgpp_ctrl

        try:
            sig = inspect.signature(self._pipeline.__call__)
            accepts_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
            for key, val in optional_vace_kwargs.items():
                if accepts_var_kw or key in sig.parameters:
                    call_kwargs[key] = val
        except (TypeError, ValueError):
            pass

        # If the pipeline does not accept control_tensor directly, attach a lightweight
        # residual hook onto pipeline.transformer.patch_embedding when available.
        ctrl_hook_handle = None
        if (
            fgpp_ctrl is not None
            and "control_tensor" not in call_kwargs
            and "fgpp_control_tensor" not in call_kwargs
            and hasattr(self._pipeline, "transformer")
        ):
            transformer = getattr(self._pipeline, "transformer", None)
            patch_embed = getattr(transformer, "patch_embedding", None)
            if patch_embed is not None and hasattr(patch_embed, "register_forward_hook"):
                ctrl_scale = float(config.extra.get("vace_fgpp_control_scale", 0.1))

                def _fgpp_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    main_t = out[0] if isinstance(out, tuple) else out
                    if hasattr(main_t, "shape"):
                        mean_signal = float(np.mean(np.abs(fgpp_ctrl)))
                        adjusted = main_t + (ctrl_scale * mean_signal)
                        return (adjusted, *out[1:]) if isinstance(out, tuple) else adjusted
                    return out

                ctrl_hook_handle = patch_embed.register_forward_hook(_fgpp_hook)

        try:
            output = self._pipeline(**call_kwargs)
        except (RuntimeError, ValueError, TypeError, AttributeError, OSError, MemoryError) as exc:
            raise BackendUnavailableError(
                f"DiffusersVaceBackend inference failed: {exc}",
                agent_fix_hint="Check GPU VRAM, VACE model inputs, and diffusers version.",
            ) from exc
        finally:
            if ctrl_hook_handle is not None:
                ctrl_hook_handle.remove()

        raw_out = output.frames if hasattr(output, "frames") else output
        if isinstance(raw_out, (list, tuple)) and raw_out:
            raw_out = raw_out[0]
        return _normalize_vace_frames_u8(np.asarray(raw_out))


# ---------------------------------------------------------------------------
# VaceAdapter
# ---------------------------------------------------------------------------


def _build_vcu_reference_tensor(
    reference_images: list[np.ndarray],
) -> np.ndarray:
    """Stack reference images into a single tensor.

    Args:
        reference_images: List of ``[H, W, 3]`` uint8 images.

    Returns:
        ``[N_ref, H, W, 3]`` uint8 tensor.

    Raises:
        ContractValidationError: If images have inconsistent shapes.
    """
    if not reference_images:
        return np.empty((0, 0, 0, 3), dtype=np.uint8)

    shapes = {img.shape[:2] for img in reference_images}
    if len(shapes) > 1:
        raise ContractValidationError(
            f"Reference images have inconsistent shapes: {shapes}",
            agent_fix_hint="Resize all reference images to the same resolution.",
        )

    return np.stack(reference_images, axis=0)


def _build_spatiotemporal_mask(
    cryptomatte_ids: np.ndarray | None,
    target_entity_ids: list[int] | None = None,
) -> np.ndarray | None:
    """Build a spatiotemporal binary mask from Cryptomatte IDs.

    Args:
        cryptomatte_ids: ``[T, H, W]`` uint32 entity IDs.
        target_entity_ids: Entity IDs to include in the mask.
            If ``None``, all non-zero IDs are included.

    Returns:
        ``[T, H, W]`` float32 mask in [0, 1], or ``None`` if no IDs.
    """
    if cryptomatte_ids is None:
        return None

    if target_entity_ids is not None:
        mask = np.zeros_like(cryptomatte_ids, dtype=np.float32)
        for eid in target_entity_ids:
            mask[cryptomatte_ids == eid] = 1.0
    else:
        mask = (cryptomatte_ids > 0).astype(np.float32)

    return mask


@register_adapter
class VaceAdapter(VideoModelAdapter):
    """Tier-1 whitebox adapter for Wan 2.1-VACE unified framework.

    Consolidates R2V, V2V, and MV2V tasks into a single VCU interface,
    while optionally consuming FGPP 7-channel control tensors for
    hybrid conditioning.

    Args:
        backend: VACE transport backend for inference.
        task_mode: Default task mode (R2V, V2V, MV2V).
        condition_mode: Whether to use pure VCU or hybrid FGPP+VCU.
        reference_images: Optional list of reference images for R2V.
        target_entity_ids: Optional entity IDs for MV2V mask generation.
    """

    ADAPTER_ID = "vace"

    def __init__(
        self,
        backend: VaceBackendTransport | None = None,
        task_mode: VaceTaskMode | str = VaceTaskMode.REFERENCE_TO_VIDEO,
        condition_mode: ConditionMode | str = ConditionMode.VCU_UNIFIED,
        reference_images: list[np.ndarray] | None = None,
        target_entity_ids: list[int] | None = None,
        *,
        endpoint_url: str | None = None,
        serving_url: str | None = None,
        model_path: str | Path | None = None,
        timeout_s: float = 120.0,
        allow_loopback: bool = True,
    ) -> None:
        if isinstance(task_mode, str):
            try:
                task_mode = VaceTaskMode(task_mode.strip().lower())
            except ValueError as exc:
                raise ContractValidationError(
                    f"Unknown VACE task_mode: {task_mode!r}",
                    agent_fix_hint="Use one of: 'r2v', 'v2v', 'mv2v'.",
                ) from exc
        if isinstance(condition_mode, str):
            try:
                condition_mode = ConditionMode(condition_mode.strip().lower())
            except ValueError as exc:
                raise ContractValidationError(
                    f"Unknown VACE condition_mode: {condition_mode!r}",
                    agent_fix_hint="Use one of: 'vcu_unified', 'fgpp_7ch'.",
                ) from exc

        resolved_backend = backend
        if resolved_backend is None:
            resolved_url = endpoint_url or serving_url
            if resolved_url:
                resolved_backend = FoundaryVaceBackend(
                    endpoint_url=resolved_url,
                    timeout_s=timeout_s,
                    allow_loopback=allow_loopback,
                )
            elif model_path is not None and str(model_path):
                resolved_backend = DiffusersVaceBackend(model_path=model_path)

        self._backend = resolved_backend
        self._task_mode = task_mode
        self._condition_mode = condition_mode
        self._reference_images = reference_images or []
        self._target_entity_ids = target_entity_ids

    # -- properties ----------------------------------------------------------

    @property
    def adapter_id(self) -> str:
        return self.ADAPTER_ID

    @property
    def tier(self) -> AdapterTier:
        return "whitebox"

    @property
    def task_mode(self) -> VaceTaskMode:
        """Current VACE task mode."""
        return self._task_mode

    @task_mode.setter
    def task_mode(self, mode: VaceTaskMode) -> None:
        self._task_mode = mode

    @property
    def condition_mode(self) -> ConditionMode:
        """Current conditioning mode."""
        return self._condition_mode

    # -- VCU construction ----------------------------------------------------

    def build_vcu_payload(
        self,
        fgpp_sequence: FGPPSequence,
        config: VideoGenerationConfig,
    ) -> VCUPayload:
        """Construct the unified VCU payload from FGPP data.

        Pipeline:
        1. Extract text prompt → text embedding placeholder (actual
           embedding done by backend).
        2. Stack reference frames if R2V mode.
        3. Build spatiotemporal mask from Cryptomatte if MV2V mode.
        4. Optionally build FGPP 7-channel control tensor for hybrid
           conditioning.

        Args:
            fgpp_sequence: Source FGPP sequence.
            config: Generation configuration.

        Returns:
            ``VCUPayload`` ready for backend submission.
        """
        n_frames = len(fgpp_sequence.frames)

        # 1. Text embedding placeholder (backend handles actual encoding)
        text_emb = None

        # 2. Reference frames (R2V mode)
        ref_tensor: np.ndarray | None = None
        if self._task_mode == VaceTaskMode.REFERENCE_TO_VIDEO and self._reference_images:
            ref_tensor = _build_vcu_reference_tensor(self._reference_images)

        # 3. Spatiotemporal mask (MV2V mode)
        st_mask: np.ndarray | None = None
        if self._task_mode == VaceTaskMode.MASKED_VIDEO_TO_VIDEO and n_frames > 0:
            # Collect cryptomatte IDs
            crypto_maps: list[np.ndarray] = []
            for frame in fgpp_sequence.frames:
                if frame.cryptomatte_id is not None:
                    crypto_maps.append(frame.cryptomatte_id)

            if len(crypto_maps) == n_frames:
                crypto_stack = np.stack(crypto_maps, axis=0)  # [T, H, W]
                st_mask = _build_spatiotemporal_mask(
                    crypto_stack,
                    self._target_entity_ids,
                )

        # 4. Optional FGPP 7-channel control tensor for hybrid mode
        fgpp_control: np.ndarray | None = None
        if self._condition_mode == ConditionMode.FGPP_7CH and n_frames > 0:
            # Build 7ch control via WanAdapter's internal method
            from synapse.adapters.wan import WanAdapter

            wan = WanAdapter()
            payload = wan.prepare_conditions(fgpp_sequence, config)
            fgpp_control = payload.control_tensor

        return VCUPayload(
            text_embedding=text_emb,
            reference_frames=ref_tensor,
            spatiotemporal_mask=st_mask,
            task_mode=self._task_mode,
            fgpp_control_tensor=fgpp_control,
        )

    # -- VideoModelAdapter interface -----------------------------------------

    def prepare_conditions(
        self,
        fgpp_sequence: FGPPSequence,
        config: VideoGenerationConfig,
    ) -> PreparedConditionPayload:
        """Transform an FGPP sequence into VACE-ready conditions.

        Builds a ``VCUPayload`` and embeds it in the standard
        ``PreparedConditionPayload.extra["vcu_payload"]`` for
        downstream consumption by ``generate()``.

        Args:
            fgpp_sequence: Source FGPP sequence.
            config: Generation configuration.

        Returns:
            ``PreparedConditionPayload`` with VCU data in ``extra``.
        """
        vcu = self.build_vcu_payload(fgpp_sequence, config)

        # Build Cryptomatte passthrough
        n_frames = len(fgpp_sequence.frames)
        crypto_id: np.ndarray | None = None
        crypto_maps: list[np.ndarray] = [
            f.cryptomatte_id for f in fgpp_sequence.frames if f.cryptomatte_id is not None
        ]
        if len(crypto_maps) == n_frames and n_frames > 0:
            crypto_id = np.stack(crypto_maps, axis=0)

        return PreparedConditionPayload(
            control_tensor=vcu.fgpp_control_tensor,
            cryptomatte_id=crypto_id,
            fgpp_frames=list(fgpp_sequence.frames),
            extra={
                "vcu_payload": vcu,
                "condition_mode": self._condition_mode.value,
                "task_mode": self._task_mode.value,
            },
        )

    def generate(
        self,
        conditions: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> VideoResult:
        """Generate or edit video via the VACE backend.

        Extracts the ``VCUPayload`` from ``conditions.extra`` and
        submits to the configured backend transport.

        Args:
            conditions: Output of ``prepare_conditions()``.
            config: Generation configuration.

        Returns:
            ``VideoResult`` with sRGB uint8 frames.

        Raises:
            BackendUnavailableError: If no backend is configured.
        """
        if self._backend is None:
            raise BackendUnavailableError(
                "VaceAdapter has no backend transport configured.",
                agent_fix_hint="Pass a VaceBackendTransport to the constructor.",
            )

        vcu = conditions.extra.get("vcu_payload")
        if vcu is None:
            # Reconstruct VCU from conditions if not present
            vcu = VCUPayload(
                task_mode=self._task_mode,
                fgpp_control_tensor=conditions.control_tensor,
            )

        frames = self._backend.submit(vcu, conditions, config)

        return VideoResult(
            frames_srgb_u8=frames,
            fps=config.fps,
            seed=config.seed,
            adapter_id=self.adapter_id,
            metadata={
                "task_mode": vcu.task_mode.value,
                "condition_mode": self._condition_mode.value,
                "has_reference": vcu.reference_frames is not None,
                "has_mask": vcu.spatiotemporal_mask is not None,
            },
        )
