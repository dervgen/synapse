"""Transports, tensor builders, and reanchor serialization helpers for WanAdapter."""

from __future__ import annotations

import base64
import hashlib
import io
import logging
import os
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    pass

import numpy as np

from synapse.adapters.base import (
    PreparedConditionPayload,
    VideoGenerationConfig,
)
from synapse.errors import BackendUnavailableError

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_FLOW_BIAS_GAMMA_MAX: float = 2.5
"""Maximum allowed value for ``gamma_flow_bias``."""

_RADIANCE_NORM_MAX: float = 4.0
"""Normalization ceiling for ``soft_knee_forward_tonemap`` output (maps linear HDR [0, 12] -> [0, 1])."""


def _json_sanitize_extra(obj: Any) -> Any:
    """Recursively encode NumPy arrays and scalars inside ``extra`` for JSON HTTP transport."""
    if isinstance(obj, np.ndarray):
        from synapse.bridge.foundary_client import encode_foundary_ndarray

        return encode_foundary_ndarray(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _json_sanitize_extra(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize_extra(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


_BACKGROUND_NORMAL: np.ndarray = np.array(
    [0.0, 0.0, 1.0],
    dtype=np.float32,
)
"""Default normal for background pixels (zero-magnitude world normals)."""

# ---------------------------------------------------------------------------
# Backend transport ABCs & implementations
# ---------------------------------------------------------------------------


class WanBackendTransport(ABC):
    """Abstract transport for submitting generation payloads.

    Subclasses must implement ``submit`` (which runs the actual
    inference) and ``is_available`` (health/readiness probe).
    """

    @abstractmethod
    def submit(
        self,
        payload: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """Submit a prepared payload and return generated frames.

        Args:
            payload: Condition payload from ``WanAdapter.prepare_conditions``.
            config: Generation configuration.

        Returns:
            ``[T, H, W, 3]`` uint8 sRGB frames.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the backend can accept work."""
        ...


class FoundaryHttpTransport(WanBackendTransport):
    """HTTP transport for the ``foundary`` container runtime.

    Serialises the condition payload as JSON and POSTs to the Wan 2.1
    inference endpoint, carrying a W3C ``traceparent`` header for
    distributed tracing.

    Raises ``BackendUnavailableError`` (exit_code=30) on timeout or
    connection-refused errors.
    """

    def __init__(
        self,
        endpoint_url: str = "http://localhost:8090/v1/generate",
        timeout_s: float = 120.0,
        traceparent: str | None = None,
        allow_loopback: bool = True,
    ) -> None:
        self._allow_loopback = allow_loopback
        if endpoint_url:
            from synapse.bridge.http_security import validate_safe_url

            validate_safe_url(endpoint_url, allow_loopback=allow_loopback)
        self.endpoint_url = endpoint_url
        self.timeout_s = timeout_s
        self._upstream_traceparent = traceparent

    # -- WanBackendTransport -------------------------------------------------

    def submit(
        self,
        payload: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """POST the payload to the inference endpoint.

        Fully serialises ``control_tensor`` (compressed binary),
        ``keyframe_images``, and ``payload.extra``, and forwards the
        upstream ``traceparent`` from ``TraceContext`` if provided.

        Args:
            payload: Condition payload.
            config: Generation configuration.

        Returns:
            ``[T, H, W, 3]`` uint8 sRGB frames.

        Raises:
            BackendUnavailableError: On timeout, connection refused, or
                non-200 HTTP status.
        """
        import http.client
        import json
        import urllib.error
        import urllib.request

        from synapse.bridge.http_security import safe_urlopen, validate_safe_url

        validate_safe_url(self.endpoint_url, allow_loopback=self._allow_loopback)

        # Serialize control_tensor as compressed base64 numpy binary
        control_tensor_b64: str | None = None
        if payload.control_tensor is not None:
            buf = io.BytesIO()
            np.save(buf, payload.control_tensor)
            control_tensor_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        # Serialize keyframe images as base64 list
        keyframe_images_b64: list[str] = []
        for kf in payload.keyframe_images:
            buf = io.BytesIO()
            np.save(buf, kf)
            keyframe_images_b64.append(base64.b64encode(buf.getvalue()).decode("ascii"))

        sanitized_extra = _json_sanitize_extra({**config.extra, **payload.extra})
        body = json.dumps(
            {
                "text_prompt": payload.text_prompt,
                "negative_prompt": payload.negative_prompt,
                "control_tensor": control_tensor_b64,
                "keyframe_images": keyframe_images_b64,
                "seed": config.seed,
                "fps": config.fps,
                "width": config.width,
                "height": config.height,
                "guidance_scale": config.guidance_scale,
                "num_inference_steps": config.num_inference_steps,
                "num_frames": config.num_frames,
                "extra": sanitized_extra,
            }
        ).encode("utf-8")

        # Forward upstream traceparent or generate a new one
        traceparent = (
            self._upstream_traceparent if self._upstream_traceparent else _generate_traceparent()
        )
        idempotency_key = hashlib.sha256(body).hexdigest()

        req_headers = {
            "Content-Type": "application/json",
            "Idempotency-Key": idempotency_key,
            "traceparent": traceparent,
        }
        api_token = (
            os.environ.get("FOUNDRY_API_TOKEN", "").strip()
            or os.environ.get("FOUNDARY_API_TOKEN", "").strip()
        )
        if api_token:
            req_headers["Authorization"] = f"Bearer {api_token}"

        if not self.endpoint_url.startswith(("http://", "https://")):
            raise BackendUnavailableError(
                f"Unsupported Wan endpoint URL scheme: {self.endpoint_url!r}"
            )
        req = urllib.request.Request(  # noqa: S310
            self.endpoint_url,
            data=body,
            headers=req_headers,
            method="POST",
        )

        try:
            with safe_urlopen(
                req, timeout=self.timeout_s, allow_loopback=self._allow_loopback
            ) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
                if isinstance(resp_data, dict) and resp_data.get("status") == "error":
                    raise BackendUnavailableError(
                        f"Wan 2.1 endpoint reported error: {resp_data.get('error', 'unknown')}",
                        agent_fix_hint="Check foundary container logs and GPU health.",
                    )
                frames = np.array(
                    resp_data["frames"],
                    dtype=np.uint8,
                )
                return frames
        except urllib.error.URLError as exc:
            raise BackendUnavailableError(
                f"Cannot reach Wan 2.1 endpoint at {self.endpoint_url}: {exc}",
                agent_fix_hint=(
                    "Ensure the foundary container is running and "
                    "accessible. Restart with: "
                    "`docker compose up -d foundary`"
                ),
            ) from exc
        except (TimeoutError, http.client.HTTPException, json.JSONDecodeError) as exc:
            raise BackendUnavailableError(
                f"Error or timeout ({self.timeout_s}s) contacting {self.endpoint_url}: {exc}",
                agent_fix_hint=("Increase timeout_s or check GPU load on the foundary node."),
            ) from exc

    def is_available(self) -> bool:
        """Probe the endpoint with /healthz or lightweight check."""
        import urllib.error
        import urllib.parse
        import urllib.request

        from synapse.bridge.http_security import safe_urlopen, validate_safe_url

        try:
            validate_safe_url(self.endpoint_url, allow_loopback=self._allow_loopback)
        except (ValueError, Exception) as exc:
            logger.debug(
                "Foundary endpoint URL validation failed for %r: %s", self.endpoint_url, exc
            )
            return False

        parsed = urllib.parse.urlparse(self.endpoint_url)
        health_url = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, "/healthz", "", "", ""))
        for url in (health_url, self.endpoint_url):
            try:
                with safe_urlopen(url, timeout=5.0, allow_loopback=self._allow_loopback) as resp:
                    if resp.status in (200, 204):
                        return True
            except urllib.error.HTTPError as exc:
                if exc.code in (200, 204, 405):
                    return True
            except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
                logger.debug("Foundary probe failed for %r: %s", url, exc)
                continue
        return False


class LocalCallableBackend(WanBackendTransport):
    """In-process callable backend for testing and local pipelines.

    Wraps any callable with signature
    ``(payload, config) -> np.ndarray`` where the return is
    ``[T, H, W, 3]`` uint8.
    """

    def __init__(
        self,
        pipeline_fn: Callable[..., np.ndarray],
    ) -> None:
        self._fn = pipeline_fn

    def submit(
        self,
        payload: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """Invoke the wrapped callable directly.

        Args:
            payload: Condition payload.
            config: Generation configuration.

        Returns:
            ``[T, H, W, 3]`` uint8 sRGB frames.
        """
        return self._fn(payload, config)

    def is_available(self) -> bool:
        """Local backend is always available."""
        return True


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _world_normal_to_camera(
    normals_world: np.ndarray,
    view_matrix: np.ndarray,
) -> np.ndarray:
    """Rotate world-space normals to camera space.

    Args:
        normals_world: ``[H, W, 3]`` float32 world-space normals.
        view_matrix: ``4x4`` row-major world-to-camera matrix.

    Returns:
        ``[H, W, 3]`` float32 camera-space normals.  Background pixels
        (zero-magnitude world normal) are mapped to ``[0, 0, 1]``.
    """
    h, w, _ = normals_world.shape
    normals = normals_world.astype(np.float64)

    # Detect background: magnitude near zero
    mag = np.linalg.norm(normals, axis=-1, keepdims=True)
    is_bg = mag < 1e-6  # [H, W, 1]

    # Extract 3x3 rotation from view matrix
    R = np.asarray(view_matrix[:3, :3], dtype=np.float64)

    # Rotate: result[i,j] = R @ normals[i,j]
    flat = normals.reshape(-1, 3)  # [H*W, 3]
    rotated = (R @ flat.T).T  # [H*W, 3]
    rotated = rotated.reshape(h, w, 3)

    # Re-normalise rotated normals
    rot_mag = np.linalg.norm(rotated, axis=-1, keepdims=True)
    rot_mag = np.where(rot_mag < 1e-9, 1.0, rot_mag)
    rotated = rotated / rot_mag

    # Replace background pixels with [0, 0, 1]
    bg_normal = _BACKGROUND_NORMAL.astype(np.float64)
    is_bg_3 = np.broadcast_to(is_bg, rotated.shape)
    result = np.where(is_bg_3, bg_normal, rotated)

    return result.astype(np.float32)


def _build_control_tensor(
    depth_norm: np.ndarray,
    cam_normals: np.ndarray,
    radiance_norm: np.ndarray,
) -> np.ndarray:
    """Stack condition channels into a single control tensor.

    Args:
        depth_norm: ``[H, W]`` float32 log-normalised depth in [0, 1].
        cam_normals: ``[H, W, 3]`` float32 camera-space normals.
        radiance_norm: ``[H, W, 3]`` float32 normalised radiance in
            [0, 1].

    Returns:
        ``[C, H, W]`` float32 where ``C = 1 + 3 + 3 = 7``.
    """
    # depth: [H, W] -> [1, H, W]
    d = depth_norm[np.newaxis, :, :]
    # normals: [H, W, 3] -> [3, H, W]
    n = np.transpose(cam_normals, (2, 0, 1))
    # radiance: [H, W, 3] -> [3, H, W]
    r = np.transpose(radiance_norm, (2, 0, 1))
    return np.concatenate([d, n, r], axis=0).astype(np.float32)


def _generate_traceparent() -> str:
    """Generate a minimal W3C ``traceparent`` header value via Tier-0 wire_codec."""
    from synapse.bridge.wire_codec import generate_traceparent

    return generate_traceparent()


def _encode_depth(
    depth_raw: np.ndarray,
    z_near: float,
    z_far: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Log-normalise raw depth preserving float64 until quantisation.

    Args:
        depth_raw: ``[H, W]`` raw linear depth.
        z_near: Near plane in metres.
        z_far: Far plane in metres.

    Returns:
        Tuple of ``(depth_norm_f64, depth_norm_f32)`` where the f64
        version is the authoritative precision and f32 is for tensor
        construction.
    """
    from synapse.fgpp.schema import linear_to_log_normalized_depth

    depth_raw_f64 = depth_raw.astype(np.float64)
    depth_norm_f64 = linear_to_log_normalized_depth(
        depth_raw_f64,
        z_near_m=z_near,
        z_far_m=z_far,
    )
    depth_norm_f32 = depth_norm_f64.astype(np.float32)
    return depth_norm_f64, depth_norm_f32


def _serialize_reanchor_requests(
    scheduled_windows: list[Any],
) -> list[dict[str, Any]]:
    """Collect and deduplicate ``ReanchorRequest`` records across scheduled windows."""
    by_frame: dict[int, dict[str, Any]] = {}
    for sw in scheduled_windows:
        win_idx = int(getattr(sw, "window_index", 0))
        for req in getattr(sw, "reanchor_requests", ()):
            fidx = int(req.frame_index)
            sub_win = [int(req.subframe_window[0]), int(req.subframe_window[1])]
            kappa = float(req.kappa)
            is_phys = bool(req.is_physical_anchor)
            existing = by_frame.get(fidx)
            if existing is None:
                by_frame[fidx] = {
                    "frame_index": fidx,
                    "subframe_window": sub_win,
                    "kappa": kappa,
                    "is_physical_anchor": is_phys,
                    "window_index": win_idx,
                }
            else:
                existing["kappa"] = max(float(existing["kappa"]), kappa)
                existing["is_physical_anchor"] = bool(existing["is_physical_anchor"]) or is_phys
                existing["window_index"] = min(int(existing["window_index"]), win_idx)
    return [by_frame[k] for k in sorted(by_frame)]
