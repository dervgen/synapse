"""NVIDIA DiffusionRenderer neural inverse/forward rendering transport.

Bridges the NVIDIA DiffusionRenderer (CVPR 2025) / Cosmos-Transfer1-
DiffusionRenderer pipeline into synapse's inverse rendering stack.

DiffusionRenderer performs bidirectional G-buffer ↔ photorealistic image
translation using a video diffusion backbone:

- **Inverse mode**: Input video → G-buffers (depth, normals, albedo,
  roughness, metallic).
- **Forward mode**: G-buffers + lighting → relit photorealistic video.

This module maps DiffusionRenderer's G-buffer schema to/from synapse's
FGPP 15-channel wire format, enabling dual-track inverse rendering
(classical ``synapse.recon.delight`` SH path vs neural DiffusionRenderer
path) with cross-validation.

Transport backends:

- :class:`MockDiffusionRendererBackend` — deterministic CPU-only mock
  for zero-GPU regression testing.
- :class:`FoundaryDiffusionRendererBackend` — routes to the foundary
  container's ``diffusion_renderer`` service endpoint.
"""

from __future__ import annotations

import base64
import enum
import http.client
import json
import math
import urllib.error
import urllib.request
import zlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from synapse.bridge.http_security import safe_urlopen, validate_safe_url
from synapse.errors import BackendUnavailableError, ContractValidationError

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class DiffRendererMode(enum.Enum):
    """DiffusionRenderer operation mode.

    Attributes:
        INVERSE: Input video → G-buffer decomposition.
        FORWARD: G-buffers + lighting → relit video.
    """

    INVERSE = "inverse"
    FORWARD = "forward"


# ---------------------------------------------------------------------------
# G-buffer result container
# ---------------------------------------------------------------------------


@dataclass
class GBufferResult:
    """G-buffer decomposition result from DiffusionRenderer inverse mode.

    All spatial arrays share the same ``[T, H, W, ...]`` layout where
    T is the number of frames.

    Attributes:
        depth: ``[T, H, W]`` float32 linear depth in metres.
        normals: ``[T, H, W, 3]`` float32 world-space unit normals.
        albedo: ``[T, H, W, 3]`` float32 linear RGB base colour.
        roughness: ``[T, H, W]`` float32 perceptual roughness in [0, 1].
        metallic: ``[T, H, W]`` float32 metalness in [0, 1].
        metadata: Arbitrary backend metadata (timings, model version, etc.).
    """

    depth: np.ndarray  # [T, H, W] float32
    normals: np.ndarray  # [T, H, W, 3] float32
    albedo: np.ndarray  # [T, H, W, 3] float32
    roughness: np.ndarray  # [T, H, W] float32
    metallic: np.ndarray  # [T, H, W] float32
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Relit result container
# ---------------------------------------------------------------------------


@dataclass
class RelitResult:
    """Relit video result from DiffusionRenderer forward mode.

    Attributes:
        frames_srgb_u8: ``[T, H, W, 3]`` uint8 sRGB relit frames.
        metadata: Arbitrary backend metadata.
    """

    frames_srgb_u8: np.ndarray  # [T, H, W, 3] uint8
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# FGPP ↔ G-buffer mapping
# ---------------------------------------------------------------------------


def gbuffer_to_fgpp_channels(gbuf: GBufferResult) -> dict[str, np.ndarray]:
    """Map a DiffusionRenderer G-buffer to FGPP-compatible channels.

    Performs the following conversions:

    - ``depth`` → FGPP ``CameraLinearDepth.Z`` (identity, metres)
    - ``normals`` → FGPP ``WorldNormal.XYZ`` (identity, unit vectors)
    - ``albedo`` → FGPP ``BaseColor.RGB`` (linear RGB)
    - ``roughness`` + ``metallic`` → FGPP ``RoughnessMetallic.RG``

    Args:
        gbuf: DiffusionRenderer G-buffer result.

    Returns:
        Dict mapping FGPP channel names to numpy arrays.

    Raises:
        ContractValidationError: If array shapes are inconsistent.
    """
    t = gbuf.depth.shape[0]
    h, w = gbuf.depth.shape[1], gbuf.depth.shape[2]

    # Validate spatial consistency
    expected_3d = (t, h, w)
    expected_4d = (t, h, w, 3)

    if gbuf.normals.shape != expected_4d:
        raise ContractValidationError(
            f"normals shape {gbuf.normals.shape} != expected {expected_4d}",
            agent_fix_hint="Ensure DiffusionRenderer outputs consistent spatial dims.",
        )
    if gbuf.albedo.shape != expected_4d:
        raise ContractValidationError(
            f"albedo shape {gbuf.albedo.shape} != expected {expected_4d}",
            agent_fix_hint="Ensure DiffusionRenderer outputs consistent spatial dims.",
        )
    if gbuf.roughness.shape != expected_3d:
        raise ContractValidationError(
            f"roughness shape {gbuf.roughness.shape} != expected {expected_3d}",
            agent_fix_hint="Ensure DiffusionRenderer outputs consistent spatial dims.",
        )
    if gbuf.metallic.shape != expected_3d:
        raise ContractValidationError(
            f"metallic shape {gbuf.metallic.shape} != expected {expected_3d}",
            agent_fix_hint="Ensure DiffusionRenderer outputs consistent spatial dims.",
        )

    # Pack roughness + metallic → [T, H, W, 2]
    roughness_metallic = np.stack(
        [gbuf.roughness, gbuf.metallic],
        axis=-1,
    ).astype(np.float32)

    return {
        "depth": gbuf.depth.astype(np.float32),
        "world_normal": gbuf.normals.astype(np.float32),
        "base_color": gbuf.albedo.astype(np.float32),
        "roughness_metallic": roughness_metallic,
    }


def fgpp_channels_to_gbuffer_inputs(
    depth: np.ndarray,
    world_normal: np.ndarray,
    base_color: np.ndarray,
    roughness_metallic: np.ndarray,
) -> dict[str, np.ndarray]:
    """Map FGPP channels to DiffusionRenderer forward-mode inputs.

    This is the reverse of :func:`gbuffer_to_fgpp_channels`, preparing
    the G-buffer tensor for the neural forward renderer.

    Args:
        depth: ``[T, H, W]`` float32 linear depth.
        world_normal: ``[T, H, W, 3]`` float32 normals.
        base_color: ``[T, H, W, 3]`` float32 linear RGB.
        roughness_metallic: ``[T, H, W, 2]`` float32 roughness+metallic.

    Returns:
        Dict with ``depth``, ``normals``, ``albedo``, ``roughness``,
        ``metallic`` arrays ready for the forward renderer.
    """
    return {
        "depth": depth.astype(np.float32),
        "normals": world_normal.astype(np.float32),
        "albedo": base_color.astype(np.float32),
        "roughness": roughness_metallic[..., 0].astype(np.float32),
        "metallic": roughness_metallic[..., 1].astype(np.float32),
    }


# ---------------------------------------------------------------------------
# Transport ABC
# ---------------------------------------------------------------------------


class DiffusionRendererTransport(ABC):
    """Abstract transport for DiffusionRenderer inference.

    Subclasses implement the inverse and forward rendering pipelines.
    """

    @abstractmethod
    def inverse_render(
        self,
        frames_srgb_u8: np.ndarray,
    ) -> GBufferResult:
        """Decompose input video frames into G-buffers.

        Args:
            frames_srgb_u8: ``[T, H, W, 3]`` uint8 sRGB input video.

        Returns:
            :class:`GBufferResult` with per-pixel material decomposition.
        """
        ...

    @abstractmethod
    def forward_render(
        self,
        gbuffer: GBufferResult,
        environment_map: np.ndarray | None = None,
    ) -> RelitResult:
        """Render G-buffers into photorealistic video under new lighting.

        Args:
            gbuffer: G-buffer decomposition to render.
            environment_map: Optional ``[H_env, W_env, 3]`` float32
                HDR environment map.  If ``None``, uses a default
                uniform white lighting.

        Returns:
            :class:`RelitResult` with relit sRGB frames.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the backend is ready to accept work."""
        ...


# ---------------------------------------------------------------------------
# Mock backend
# ---------------------------------------------------------------------------


class MockDiffusionRendererBackend(DiffusionRendererTransport):
    """Deterministic CPU-only mock for DiffusionRenderer.

    Inverse mode produces synthetic G-buffers from the input video's
    luminance and gradients.  Forward mode applies a simple Lambertian
    shading to the G-buffers.
    """

    def inverse_render(
        self,
        frames_srgb_u8: np.ndarray,
    ) -> GBufferResult:
        """Generate synthetic G-buffers from input video luminance.

        - ``depth``: normalised mean luminance per pixel.
        - ``normals``: constant [0, 0, 1] (front-facing).
        - ``albedo``: input sRGB / 255 (approximate linear).
        - ``roughness``: constant 0.5.
        - ``metallic``: constant 0.0.

        Args:
            frames_srgb_u8: ``[T, H, W, 3]`` uint8 sRGB.

        Returns:
            Deterministic :class:`GBufferResult`.
        """
        t, h, w, _ = frames_srgb_u8.shape
        f32 = frames_srgb_u8.astype(np.float32) / 255.0

        # Depth from mean luminance (synthetic)
        depth = np.mean(f32, axis=-1)  # [T, H, W]

        # Front-facing normals
        normals = np.zeros((t, h, w, 3), dtype=np.float32)
        normals[..., 2] = 1.0  # z = 1 (towards camera)

        # Approximate linear albedo
        albedo = f32

        # Uniform material properties
        roughness = np.full((t, h, w), 0.5, dtype=np.float32)
        metallic = np.zeros((t, h, w), dtype=np.float32)

        return GBufferResult(
            depth=depth,
            normals=normals,
            albedo=albedo,
            roughness=roughness,
            metallic=metallic,
            metadata={"backend": "mock", "mode": "inverse"},
        )

    def forward_render(
        self,
        gbuffer: GBufferResult,
        environment_map: np.ndarray | None = None,
    ) -> RelitResult:
        """Apply simple Lambertian shading to G-buffers.

        Uses ``n · l`` with a fixed directional light at [0.577, 0.577, 0.577].

        Args:
            gbuffer: G-buffer to render.
            environment_map: Ignored in mock mode.

        Returns:
            Deterministic :class:`RelitResult`.
        """
        normals = gbuffer.normals  # [T, H, W, 3]
        albedo = gbuffer.albedo  # [T, H, W, 3]

        # Fixed directional light (normalised [1, 1, 1])
        light_dir = np.array([0.57735, 0.57735, 0.57735], dtype=np.float32)
        n_dot_l = np.sum(normals * light_dir, axis=-1, keepdims=True)
        n_dot_l = np.clip(n_dot_l, 0.0, 1.0)

        # Lambertian: albedo * max(n·l, 0) + ambient
        ambient = 0.1
        lit = albedo * (n_dot_l + ambient)
        if environment_map is not None:
            env = np.asarray(environment_map, dtype=np.float32)
            if env.ndim == 3 and env.shape[-1] >= 3:
                tint = np.clip(np.mean(env[..., :3], axis=(0, 1)), 0.1, 3.0)
                lit = lit * tint.reshape((1, 1, 1, 3))
        lit = np.clip(lit, 0.0, 1.0)

        # Convert to uint8 sRGB (approximate gamma)
        gamma = np.power(lit, 1.0 / 2.2)
        frames_u8 = (gamma * 255.0).astype(np.uint8)

        return RelitResult(
            frames_srgb_u8=frames_u8,
            metadata={"backend": "mock", "mode": "forward"},
        )

    def is_available(self) -> bool:
        """Mock backend is always available."""
        return True


# ---------------------------------------------------------------------------
# Compact wire ndarray codec (mirrors dervgen_serving.schemas without upward import)
# ---------------------------------------------------------------------------

_MAX_WIRE_NDARRAY_BYTES: int = 256 * 1024 * 1024


def _encode_wire_ndarray(arr: np.ndarray) -> dict[str, Any]:
    """Encode a NumPy array as zlib-compressed base64 JSON envelope."""
    contiguous = np.ascontiguousarray(arr)
    compressed = zlib.compress(contiguous.tobytes(), level=3)
    return {
        "__ndarray__": True,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "encoding": "zlib_b64",
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def _decode_wire_ndarray(
    value: Any,
    *,
    dtype: Any = None,
    max_bytes: int = _MAX_WIRE_NDARRAY_BYTES,
) -> np.ndarray:
    """Decode either a compact ``__ndarray__`` envelope or nested list with bomb protection."""
    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False) if dtype is not None else value
    if isinstance(value, dict) and value.get("__ndarray__"):
        raw_shape = value.get("shape")
        if not isinstance(raw_shape, (list, tuple)):
            raise ContractValidationError(
                "ERR_NDARRAY_SHAPE_INVALID: wire ndarray 'shape' must be a list of non-negative ints."
            )
        shape = tuple(int(d) for d in raw_shape)
        if any(d < 0 for d in shape):
            raise ContractValidationError(
                f"ERR_NDARRAY_SHAPE_INVALID: negative dimension in wire ndarray shape {shape}."
            )
        src_dtype = np.dtype(str(value["dtype"]))
        expected_bytes = int(math.prod(shape)) * int(src_dtype.itemsize)
        if expected_bytes > max_bytes:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECOMPRESS_LIMIT: wire ndarray size {expected_bytes} exceeds {max_bytes}."
            )
        compressed = base64.b64decode(str(value["data"]).encode("ascii"))
        decompressor = zlib.decompressobj()
        raw_bytes = decompressor.decompress(compressed, max_bytes + 1)
        if len(raw_bytes) > max_bytes or decompressor.unconsumed_tail:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECOMPRESS_LIMIT: decompressed wire ndarray exceeds {max_bytes}."
            )
        tail = decompressor.flush()
        if len(raw_bytes) + len(tail) > max_bytes:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECOMPRESS_LIMIT: decompressed wire ndarray exceeds {max_bytes}."
            )
        raw_bytes += tail
        if len(raw_bytes) != expected_bytes:
            raise ContractValidationError(
                f"ERR_NDARRAY_SHAPE_INVALID: wire ndarray byte count {len(raw_bytes)} != {expected_bytes}."
            )
        arr = np.frombuffer(raw_bytes, dtype=src_dtype).reshape(shape).copy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(value, dtype=dtype)


# ---------------------------------------------------------------------------
# Foundary-backed transport
# ---------------------------------------------------------------------------


class FoundaryDiffusionRendererBackend(DiffusionRendererTransport):
    """4D DiffusionRenderer / OpenDelight HTTP transport via the foundary sidecar service.

    Submits 4D bidirectional inverse/forward rendering requests to:
    - ``POST /v1/diffusion_renderer`` (default research / non-commercial path), or
    - ``POST /v1/open_delight`` when ``commercial_only=True``.

    All requests pass through :mod:`synapse.bridge.http_security` SSRF guards.
    Connection/503 failures raise :class:`BackendUnavailableError` (ExitCode 30),
    while HTTP 403 commercial firewall rejections raise :class:`ContractValidationError`
    (ExitCode 10).

    Args:
        foundary_url: Base URL of the foundary / ``dervgen_serving`` container
            (e.g., ``http://127.0.0.1:8080``).
        commercial_only: When ``True``, automatically routes to ``/v1/open_delight``
            and forwards ``commercial_only=True``.
        allow_non_commercial: Optional explicit opt-in forwarded in request params.
        allow_loopback: Allow loopback hosts (``127.0.0.1`` / ``localhost``) for
            trusted intra-pod sidecar communication (default: ``True``).
        timeout_s: HTTP inference timeout in seconds.
        health_timeout_s: HTTP ``/health`` probe timeout in seconds.
        service_name: Optional explicit route override (defaults to
            ``"open_delight"`` when ``commercial_only=True``, else ``"diffusion_renderer"``).
        extra_params: Optional extra request ``params`` forwarded on every call.
    """

    def __init__(
        self,
        foundary_url: str = "",
        *,
        commercial_only: bool = False,
        allow_non_commercial: bool | None = None,
        allow_loopback: bool = True,
        timeout_s: float = 60.0,
        health_timeout_s: float = 5.0,
        service_name: str | None = None,
        extra_params: dict[str, Any] | None = None,
    ) -> None:
        self._url = foundary_url.strip().rstrip("/")
        self._commercial_only = bool(commercial_only)
        self._allow_non_commercial = allow_non_commercial
        self._allow_loopback = bool(allow_loopback)
        self._timeout_s = float(timeout_s)
        self._health_timeout_s = float(health_timeout_s)
        self._service_name = service_name.strip() if service_name else None
        self._extra_params = dict(extra_params or {})

    @property
    def target_service(self) -> str:
        """Resolved target serving route name."""
        if self._service_name:
            return self._service_name
        return "open_delight" if self._commercial_only else "diffusion_renderer"

    def _post_infer(
        self,
        inputs: dict[str, Any],
        params: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        """POST a 4D inference payload via SSRF-safe HTTP and return ``(outputs, endpoint)``."""
        if not self._url:
            raise BackendUnavailableError(
                "FoundaryDiffusionRendererBackend requires a non-empty foundary_url.",
                agent_fix_hint=(
                    "Pass foundary_url='http://127.0.0.1:8080' pointing at a running "
                    "dervgen_serving / foundary container, or use MockDiffusionRendererBackend in tests."
                ),
            )
        service = self.target_service
        endpoint = f"{self._url}/v1/{service}"
        validate_safe_url(endpoint, allow_loopback=self._allow_loopback)

        req_params = dict(self._extra_params)
        req_params.update(params)
        if self._commercial_only:
            req_params.setdefault("commercial_only", True)
        elif self._allow_non_commercial is not None:
            req_params.setdefault("allow_non_commercial", self._allow_non_commercial)

        body = json.dumps(
            {
                "service": service,
                "inputs": inputs,
                "params": req_params,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with safe_urlopen(
                req,
                timeout=self._timeout_s,
                allow_loopback=self._allow_loopback,
            ) as resp:
                raw_text = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body: dict[str, Any] = {}
            try:
                raw_err = exc.read().decode("utf-8")
                parsed_err = json.loads(raw_err)
                if isinstance(parsed_err, dict):
                    err_body = parsed_err
            except Exception:
                err_body = {}
            err_msg = str(
                err_body.get("error_message")
                or err_body.get("error")
                or f"HTTP {exc.code} from {endpoint}"
            )
            err_code = str(err_body.get("error_code") or "")
            fix_hint = str(err_body.get("agent_fix_hint") or "")
            if exc.code == 403:
                raise ContractValidationError(
                    f"Commercial licensing firewall rejected request to '{endpoint}' (HTTP 403): {err_msg}",
                    agent_fix_hint=(
                        fix_hint
                        or "Instantiate FoundaryDiffusionRendererBackend(foundary_url=..., "
                        "commercial_only=True) to auto-route to /v1/open_delight, or explicitly "
                        "pass allow_non_commercial=True for internal research runs."
                    ),
                    details={
                        "http_status": 403,
                        "service": service,
                        "error_code": err_code or "ERR_COMMERCIAL_LICENSE_VIOLATION",
                    },
                ) from exc
            if exc.code == 400:
                raise ContractValidationError(
                    f"Invalid request rejected by '{endpoint}' (HTTP 400): {err_msg}",
                    agent_fix_hint=fix_hint or "Verify 4D tensor shapes and finite input values.",
                    details={"http_status": 400, "service": service, "error_code": err_code},
                ) from exc
            raise BackendUnavailableError(
                f"Foundary service '{endpoint}' unavailable (HTTP {exc.code}): {err_msg}",
                agent_fix_hint=(
                    fix_hint
                    or "Ensure real weights/worker are provisioned for DiffusionRenderer or "
                    "OpenDelight and the serving sidecar is healthy."
                ),
                details={"http_status": int(exc.code), "service": service, "error_code": err_code},
            ) from exc
        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            http.client.HTTPException,
        ) as exc:
            raise BackendUnavailableError(
                f"Failed to connect to Foundary endpoint '{endpoint}': {exc}",
                agent_fix_hint=(
                    "Verify the foundary / dervgen_serving container is running and reachable."
                ),
                details={"service": service, "endpoint": endpoint},
            ) from exc

        try:
            resp_data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise BackendUnavailableError(
                f"Foundary endpoint '{endpoint}' returned invalid JSON: {exc}",
                agent_fix_hint="Inspect dervgen_serving logs for malformed responses.",
            ) from exc
        if not isinstance(resp_data, dict):
            raise BackendUnavailableError(
                f"Foundary endpoint '{endpoint}' returned non-object JSON payload.",
                agent_fix_hint="Expected JSON object matching ServingResponse envelope.",
            )
        if resp_data.get("status") == "error":
            err_code = str(resp_data.get("error_code") or "")
            err_msg = str(resp_data.get("error_message") or "unknown serving error")
            if err_code == "ERR_COMMERCIAL_LICENSE_VIOLATION":
                raise ContractValidationError(
                    f"Commercial licensing firewall rejected '{endpoint}': {err_msg}",
                    agent_fix_hint="Set commercial_only=True to route to /v1/open_delight.",
                )
            raise BackendUnavailableError(
                f"Foundary endpoint '{endpoint}' returned error: {err_msg}",
                agent_fix_hint="Check dervgen_serving logs and model weight availability.",
            )
        outputs = resp_data.get("outputs", resp_data)
        if not isinstance(outputs, dict):
            raise ContractValidationError(
                f"Foundary endpoint '{endpoint}' response missing 'outputs' object.",
                agent_fix_hint="Ensure /v1/diffusion_renderer returns a JSON 'outputs' dict.",
            )
        return outputs, endpoint

    def inverse_render(
        self,
        frames_srgb_u8: np.ndarray,
    ) -> GBufferResult:
        """Submit 4D video frames for neural inverse rendering into G-buffers.

        Args:
            frames_srgb_u8: ``[T, H, W, 3]`` uint8 (or float) sRGB input video.

        Returns:
            :class:`GBufferResult` with 4D ``depth``, ``normals``, ``albedo``,
            ``roughness``, and ``metallic`` arrays.
        """
        frames = np.asarray(frames_srgb_u8)
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.size == 0:
            raise ContractValidationError(
                f"inverse_render expects 4D [T, H, W, 3] frames, got shape={frames.shape}",
                agent_fix_hint="Pass a non-empty 4D [T, H, W, 3] video tensor.",
            )
        if np.issubdtype(frames.dtype, np.floating) and not bool(np.all(np.isfinite(frames))):
            raise ContractValidationError(
                "inverse_render frames contain NaN or Inf values.",
                agent_fix_hint="Sanitize frames before calling inverse_render.",
            )
        t_dim, h_dim, w_dim, _ = frames.shape
        outputs, endpoint = self._post_infer(
            inputs={"frames": _encode_wire_ndarray(frames)},
            params={"mode": DiffRendererMode.INVERSE.value},
        )

        raw_normals = outputs.get("normals") if "normals" in outputs else outputs.get("normal")
        required_map: dict[str, Any] = {
            "depth": outputs.get("depth"),
            "normals": raw_normals,
            "albedo": outputs.get("albedo"),
            "roughness": outputs.get("roughness"),
            "metallic": outputs.get("metallic"),
        }
        missing = [k for k, v in required_map.items() if v is None]
        if missing:
            raise ContractValidationError(
                f"Foundary inverse_render response from '{endpoint}' missing required key(s): {missing}",
                agent_fix_hint=(
                    "Ensure the DiffusionRenderer / OpenDelight serving endpoint returns 4D "
                    "depth, normals, albedo, roughness, and metallic arrays."
                ),
            )

        depth = _decode_wire_ndarray(required_map["depth"], dtype=np.float32)
        normals = _decode_wire_ndarray(required_map["normals"], dtype=np.float32)
        albedo = _decode_wire_ndarray(required_map["albedo"], dtype=np.float32)
        roughness = _decode_wire_ndarray(required_map["roughness"], dtype=np.float32)
        metallic = _decode_wire_ndarray(required_map["metallic"], dtype=np.float32)

        if depth.ndim == 4 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if roughness.ndim == 4 and roughness.shape[-1] == 1:
            roughness = roughness[..., 0]
        if metallic.ndim == 4 and metallic.shape[-1] == 1:
            metallic = metallic[..., 0]

        expected_3d = (t_dim, h_dim, w_dim)
        expected_4d = (t_dim, h_dim, w_dim, 3)
        shape_checks = (
            ("depth", depth, expected_3d),
            ("normals", normals, expected_4d),
            ("albedo", albedo, expected_4d),
            ("roughness", roughness, expected_3d),
            ("metallic", metallic, expected_3d),
        )
        for name, arr, expected_shape in shape_checks:
            if arr.shape != expected_shape:
                raise ContractValidationError(
                    f"Foundary inverse_render '{name}' shape {arr.shape} != expected {expected_shape}",
                    agent_fix_hint="Verify server preserves full 4D temporal batch dimension T.",
                )
            if not bool(np.all(np.isfinite(arr))):
                raise ContractValidationError(
                    f"Foundary inverse_render '{name}' contains NaN or Inf values.",
                    agent_fix_hint="Check T4 float16 overflow guards in dervgen_serving.",
                )

        return GBufferResult(
            depth=depth,
            normals=normals,
            albedo=albedo,
            roughness=roughness,
            metallic=metallic,
            metadata={
                "backend": "foundary",
                "service": self.target_service,
                "endpoint": endpoint,
                "mode": DiffRendererMode.INVERSE.value,
                "commercial_only": self._commercial_only,
                "inference_backend": outputs.get("inference_backend", "foundary_http"),
                "is_mock": bool(outputs.get("is_mock", False)),
            },
        )

    def forward_render(
        self,
        gbuffer: GBufferResult,
        environment_map: np.ndarray | None = None,
        *,
        light_dir: np.ndarray | None = None,
    ) -> RelitResult:
        """Submit 4D G-buffers and lighting to foundary for neural forward relighting.

        Args:
            gbuffer: 4D :class:`GBufferResult` decomposition.
            environment_map: Optional HDR environment lighting map ``[H_env, W_env, 3]``.
            light_dir: Optional 3D directional light vector ``[3]``.

        Returns:
            :class:`RelitResult` with 4D ``[T, H, W, 3]`` uint8 sRGB frames.
        """
        albedo = np.asarray(gbuffer.albedo, dtype=np.float32)
        normals = np.asarray(gbuffer.normals, dtype=np.float32)
        if albedo.ndim != 4 or albedo.shape[-1] != 3 or normals.shape != albedo.shape:
            raise ContractValidationError(
                f"forward_render expects matching 4D [T, H, W, 3] albedo/normals, "
                f"got albedo={albedo.shape}, normals={normals.shape}",
                agent_fix_hint="Pass a valid 4D GBufferResult from inverse_render.",
            )
        t_dim, h_dim, w_dim, _ = albedo.shape
        inputs: dict[str, Any] = {
            "albedo": _encode_wire_ndarray(albedo),
            "normals": _encode_wire_ndarray(normals),
            "roughness": _encode_wire_ndarray(np.asarray(gbuffer.roughness, dtype=np.float32)),
            "metallic": _encode_wire_ndarray(np.asarray(gbuffer.metallic, dtype=np.float32)),
            "depth": _encode_wire_ndarray(np.asarray(gbuffer.depth, dtype=np.float32)),
        }
        if environment_map is not None:
            inputs["env_lighting"] = _encode_wire_ndarray(
                np.asarray(environment_map, dtype=np.float32)
            )
        if light_dir is not None:
            inputs["light_dir"] = _encode_wire_ndarray(np.asarray(light_dir, dtype=np.float32))

        outputs, endpoint = self._post_infer(
            inputs=inputs,
            params={"mode": DiffRendererMode.FORWARD.value},
        )
        raw_relit = outputs.get("relit_rgb")
        if raw_relit is None:
            raw_relit = outputs.get("frames_srgb_u8")
        if raw_relit is None:
            raise ContractValidationError(
                f"Foundary forward_render response from '{endpoint}' missing 'relit_rgb'.",
                agent_fix_hint="Ensure forward mode returns encoded 4D 'relit_rgb' [T, H, W, 3].",
            )
        relit = _decode_wire_ndarray(raw_relit)
        expected_4d = (t_dim, h_dim, w_dim, 3)
        if relit.shape != expected_4d:
            raise ContractValidationError(
                f"Foundary forward_render 'relit_rgb' shape {relit.shape} != expected {expected_4d}",
                agent_fix_hint="Verify server preserves full 4D temporal batch dimension T.",
            )
        if np.issubdtype(relit.dtype, np.floating):
            if not bool(np.all(np.isfinite(relit))):
                raise ContractValidationError(
                    "Foundary forward_render 'relit_rgb' contains NaN or Inf values."
                )
            if float(np.max(relit)) <= 1.5:
                frames_u8 = np.round(np.clip(relit, 0.0, 1.0) * 255.0).astype(np.uint8)
            else:
                frames_u8 = np.round(np.clip(relit, 0.0, 255.0)).astype(np.uint8)
        else:
            frames_u8 = np.clip(relit, 0, 255).astype(np.uint8)

        return RelitResult(
            frames_srgb_u8=frames_u8,
            metadata={
                "backend": "foundary",
                "service": self.target_service,
                "endpoint": endpoint,
                "mode": DiffRendererMode.FORWARD.value,
                "commercial_only": self._commercial_only,
                "inference_backend": outputs.get("inference_backend", "foundary_http"),
                "is_mock": bool(outputs.get("is_mock", False)),
            },
        )

    def is_available(self) -> bool:
        """Probe endpoint ``/health`` (and ``/healthz``) via SSRF-safe HTTP."""
        if not self._url:
            return False
        try:
            validate_safe_url(self._url, allow_loopback=self._allow_loopback)
        except ContractValidationError:
            return False
        for probe_path in ("/health", "/healthz"):
            probe_url = f"{self._url}{probe_path}"
            try:
                with safe_urlopen(
                    probe_url,
                    timeout=self._health_timeout_s,
                    allow_loopback=self._allow_loopback,
                ) as resp:
                    if int(getattr(resp, "status", 200)) in (200, 204):
                        return True
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                OSError,
                http.client.HTTPException,
                ContractValidationError,
            ):
                continue
        return False


# ---------------------------------------------------------------------------
# Dual-track inverse rendering comparator
# ---------------------------------------------------------------------------


@dataclass
class DualTrackComparisonResult:
    """Result of comparing classical vs neural inverse rendering paths.

    Attributes:
        albedo_psnr: PSNR between classical delight albedo and
            DiffusionRenderer albedo (dB).
        normal_cosine_sim: Mean cosine similarity of normals
            between both paths.
        depth_rmse: Root mean square error of depth estimates.
        agreement_score: Composite agreement score in [0, 1].
        metadata: Per-channel comparison details.
    """

    albedo_psnr: float = 0.0
    normal_cosine_sim: float = 0.0
    depth_rmse: float = 0.0
    agreement_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def compare_inverse_rendering_tracks(
    classical_albedo: np.ndarray,
    classical_normals: np.ndarray,
    classical_depth: np.ndarray,
    neural_gbuffer: GBufferResult,
) -> DualTrackComparisonResult:
    """Compare classical SH delight path vs DiffusionRenderer neural path.

    Computes per-channel metrics to quantify agreement between the two
    inverse rendering approaches for quality assurance.

    Args:
        classical_albedo: ``[T, H, W, 3]`` float32 from ``synapse.recon.delight``.
        classical_normals: ``[T, H, W, 3]`` float32 classical normals.
        classical_depth: ``[T, H, W]`` float32 classical depth.
        neural_gbuffer: DiffusionRenderer G-buffer result.

    Returns:
        :class:`DualTrackComparisonResult` with per-channel metrics.
    """
    # Albedo PSNR
    mse_albedo = float(
        np.mean(
            (classical_albedo.astype(np.float64) - neural_gbuffer.albedo.astype(np.float64)) ** 2,
        )
    )
    albedo_psnr = 100.0 if mse_albedo < 1e-12 else float(10.0 * np.log10(1.0 / mse_albedo))

    # Normal cosine similarity
    cn = classical_normals.astype(np.float64).reshape(-1, 3)
    nn = neural_gbuffer.normals.astype(np.float64).reshape(-1, 3)
    cn_norm = np.linalg.norm(cn, axis=-1, keepdims=True)
    nn_norm = np.linalg.norm(nn, axis=-1, keepdims=True)
    cn_norm = np.maximum(cn_norm, 1e-8)
    nn_norm = np.maximum(nn_norm, 1e-8)
    cos_sim = np.sum((cn / cn_norm) * (nn / nn_norm), axis=-1)
    normal_cosine_sim = float(np.mean(np.clip(cos_sim, -1.0, 1.0)))

    # Depth RMSE
    depth_diff = classical_depth.astype(np.float64) - neural_gbuffer.depth.astype(np.float64)
    depth_rmse = float(np.sqrt(np.mean(depth_diff**2)))

    # Composite agreement: weighted average
    # Higher PSNR → better, higher cosine → better, lower RMSE → better
    psnr_score = min(albedo_psnr / 40.0, 1.0)  # 40 dB = perfect
    cos_score = max(normal_cosine_sim, 0.0)
    rmse_score = max(1.0 - depth_rmse / 10.0, 0.0)  # 10m RMSE = 0
    agreement = 0.4 * psnr_score + 0.4 * cos_score + 0.2 * rmse_score

    return DualTrackComparisonResult(
        albedo_psnr=albedo_psnr,
        normal_cosine_sim=normal_cosine_sim,
        depth_rmse=depth_rmse,
        agreement_score=float(np.clip(agreement, 0.0, 1.0)),
        metadata={
            "mse_albedo": mse_albedo,
            "psnr_score": psnr_score,
            "cos_score": cos_score,
            "rmse_score": rmse_score,
        },
    )


__all__ = [
    "DiffRendererMode",
    "DiffusionRendererTransport",
    "DualTrackComparisonResult",
    "FoundaryDiffusionRendererBackend",
    "GBufferResult",
    "MockDiffusionRendererBackend",
    "RelitResult",
    "compare_inverse_rendering_tracks",
    "fgpp_channels_to_gbuffer_inputs",
    "gbuffer_to_fgpp_channels",
]
