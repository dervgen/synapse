"""Tier-2 blackbox cloud video adapters with FGPP anchor degradation.

Implements ``degrade_fgpp_for_blackbox()`` which splits an FGPP sequence
at physical anchor boundaries, extracts tonemapped sRGB PNG anchor frames,
fits structured camera motion enums via least-squares velocity
decomposition, and packages the result as ``DegradedSegment`` objects.

Three cloud adapters — ``SeedanceAdapter``, ``KlingAdapter``, and
``VeoAdapter`` — consume these segments through a pluggable
``CloudApiTransport`` abstraction.

All heavy dependencies (PIL/Pillow, scipy) are lazy-imported inside
the functions that need them.  Module-level imports are limited to
``numpy``, ``pydantic``, and standard library.
"""

from __future__ import annotations

import hashlib
import io
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.adapters.base import (
    AdapterTier,
    PreparedConditionPayload,
    VideoGenerationConfig,
    VideoModelAdapter,
    VideoResult,
    register_adapter,
)
from synapse.errors import BackendUnavailableError
from synapse.fgpp.schema import (
    DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES,
)
from synapse.style.aces_color import (
    acescg_to_linear_srgb,
    linear_to_srgb,
    soft_knee_tonemap,
)

# ---------------------------------------------------------------------------
# Valid camera motion enum values
# ---------------------------------------------------------------------------

_VALID_CAMERA_MOTIONS: list[str] = [
    "pan_right",
    "pan_left",
    "dolly_in",
    "dolly_out",
    "orbit_cw",
    "orbit_ccw",
    "static",
]

# ---------------------------------------------------------------------------
# DegradedSegment dataclass
# ---------------------------------------------------------------------------


@dataclass
class DegradedSegment:
    """A single degraded segment for blackbox cloud video generation.

    Attributes:
        start_frame: First frame index of this segment (inclusive).
        end_frame: Last frame index of this segment (inclusive).
        first_anchor_png: PNG-encoded bytes of the first anchor frame.
        last_anchor_png: PNG-encoded bytes of the last anchor frame.
        camera_trajectory: Per-frame 4x4 camera-to-world matrices,
            shape ``[T_seg, 4, 4]``.
        camera_motion_enum: Fitted structured camera motion string.
        motion_intensity: Motion intensity in ``[0, 10]``.
        depth_guide: Optional log-depth guide frames ``[T, H, W]``.
        normal_edge_guide: Optional normal-edge guide ``[T, H, W]``.
    """

    start_frame: int
    end_frame: int
    first_anchor_png: bytes
    last_anchor_png: bytes
    camera_trajectory: np.ndarray  # [T_seg, 4, 4]
    camera_motion_enum: str
    motion_intensity: float
    depth_guide: np.ndarray | None = None
    normal_edge_guide: np.ndarray | None = None
    text_prompt: str = ""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _frame_to_srgb_u8(radiance: np.ndarray) -> np.ndarray:
    """Convert ACEScg HDR radiance ``[H, W, 3]`` to sRGB uint8 with soft-knee rolloff.

    Applies ACEScg -> linear sRGB -> soft-knee tonemap -> sRGB OETF -> clip -> uint8.

    Args:
        radiance: HDR radiance in ACEScg, shape ``[H, W, 3]``.

    Returns:
        ``[H, W, 3]`` uint8 sRGB image.
    """
    linear_srgb = acescg_to_linear_srgb(radiance)
    tonemapped = soft_knee_tonemap(linear_srgb)
    srgb = linear_to_srgb(tonemapped)
    srgb_clipped = np.clip(srgb, 0.0, 1.0)
    return np.asarray(np.clip(np.round(srgb_clipped * 255.0), 0, 255).astype(np.uint8))


def _encode_png_stdlib(image_u8: np.ndarray) -> bytes:
    """RFC-2083 pure-stdlib RGB PNG encoder (zero Pillow/cv2 dependency)."""
    import struct
    import zlib

    arr = np.ascontiguousarray(image_u8, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError(f"Expected [H, W, 3] uint8 image for PNG encoding, got shape {arr.shape}")
    rgb = np.ascontiguousarray(arr[..., :3], dtype=np.uint8)
    h, w = int(rgb.shape[0]), int(rgb.shape[1])

    def _chunk(chunk_type: bytes, data: bytes) -> bytes:
        body = chunk_type + data
        return (
            struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    # Prepend filter byte 0x00 to every scanline.
    raw_rows = b"".join(b"\x00" + rgb[row].tobytes() for row in range(h))
    idat = zlib.compress(raw_rows, level=6)
    return (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )


def _encode_png_bytes(image_u8: np.ndarray) -> bytes:
    """Encode an ``[H, W, 3]`` uint8 image to valid RFC-2083 PNG bytes.

    Uses PIL/Pillow when available, otherwise falls back to the pure-stdlib
    RFC-2083 PNG encoder (never emits non-standard raw byte headers).

    Args:
        image_u8: ``[H, W, 3]`` uint8 sRGB image.

    Returns:
        Valid PNG-encoded bytes starting with ``\\x89PNG\\r\\n\\x1a\\n``.
    """
    try:
        from PIL import Image

        img = Image.fromarray(image_u8, mode="RGB")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        return _encode_png_stdlib(image_u8)


def _fit_camera_motion(
    trajectory: np.ndarray,
) -> tuple[str, float]:
    """Fit a structured camera motion enum from a trajectory.

    Uses least-squares velocity decomposition on the per-frame
    translations and rotations to classify the dominant motion
    pattern.

    Args:
        trajectory: ``[T, 4, 4]`` camera-to-world matrices.

    Returns:
        Tuple of ``(camera_motion_enum, motion_intensity)``.
    """
    n = trajectory.shape[0]
    if n < 2:
        return "static", 0.0

    # Extract translation vectors [T, 3]
    positions = trajectory[:, :3, 3].copy()

    # Compute per-frame velocity vectors [T-1, 3] in world space
    velocities = np.diff(positions, axis=0)  # [T-1, 3]

    # Transform velocities into local camera coordinates via R_cam^T
    local_velocities = np.zeros_like(velocities)
    for t in range(n - 1):
        r_cam = trajectory[t, :3, :3]
        local_velocities[t] = r_cam.T @ velocities[t]
    mean_local_vel = np.mean(local_velocities, axis=0)  # [3]

    # Total displacement magnitude
    total_displacement = np.linalg.norm(positions[-1] - positions[0])

    # Compute angular displacement around Y axis (yaw)
    forward_dirs = -trajectory[:, :3, 2]  # camera forward = -Z
    # Project to XZ plane for yaw analysis
    yaw_angles = np.arctan2(forward_dirs[:, 0], forward_dirs[:, 2])
    yaw_diff = np.diff(yaw_angles)
    # Unwrap angle differences
    yaw_diff = np.arctan2(np.sin(yaw_diff), np.cos(yaw_diff))
    total_yaw = np.sum(yaw_diff)

    # Compute per-frame speed for intensity
    speeds = np.linalg.norm(velocities, axis=1)
    mean_speed = float(np.mean(speeds))

    # Classify dominant motion
    yaw_magnitude = abs(float(total_yaw))
    displacement = float(total_displacement)

    # Heuristic thresholds
    # If significant yaw rotation detected -> orbit.
    # In right-handed Y-up coordinates, forward = -Z and atan2(fx, fz) increases
    # under positive (+theta) rotation around +Y, which is counter-clockwise (CCW)
    # when viewed from +Y looking down onto the XZ plane.
    if yaw_magnitude > 0.1:
        motion = "orbit_ccw" if total_yaw > 0 else "orbit_cw"
        # Intensity from yaw magnitude
        raw_intensity = yaw_magnitude / np.pi * 10.0
    elif displacement > 0.01:
        # Check dominant translation direction in local camera frame
        # In OpenGL/camera convention: -Z is forward (dolly in), +Z is backward (dolly out)
        # +X is right (pan right), -X is left (pan left)
        forward_vel = float(mean_local_vel[2])
        lateral_vel = float(mean_local_vel[0])

        if abs(forward_vel) > abs(lateral_vel):
            # Dolly motion (along camera Z axis)
            motion = "dolly_out" if forward_vel > 0 else "dolly_in"
            raw_intensity = abs(forward_vel) / max(mean_speed, 1e-8)
            raw_intensity *= 10.0
        else:
            # Pan motion (lateral camera X axis)
            motion = "pan_right" if lateral_vel > 0 else "pan_left"
            raw_intensity = abs(lateral_vel) / max(mean_speed, 1e-8)
            raw_intensity *= 10.0
    else:
        motion = "static"
        raw_intensity = 0.0

    # Clamp intensity to [0, 10]
    intensity = float(np.clip(raw_intensity, 0.0, 10.0))
    return motion, intensity


def _compute_anchor_points(
    num_frames: int,
    anchor_interval: int,
) -> list[int]:
    """Compute physical anchor frame indices.

    Returns sorted list of anchor indices within ``[0, num_frames)``.

    Args:
        num_frames: Total frame count.
        anchor_interval: Spacing between anchors.

    Returns:
        Sorted list of anchor frame indices.
    """
    anchors: list[int] = []
    idx = 0
    while idx < num_frames:
        anchors.append(idx)
        idx += anchor_interval
    # Ensure last frame is included if not already
    last = num_frames - 1
    if last > 0 and last not in anchors:
        anchors.append(last)
    return sorted(set(anchors))


# ---------------------------------------------------------------------------
# Public API: degrade_fgpp_for_blackbox
# ---------------------------------------------------------------------------


def degrade_fgpp_for_blackbox(
    fgpp_sequence: Any,
    anchor_interval: int = DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES,
) -> list[DegradedSegment]:
    """Degrade an FGPP sequence for blackbox cloud API consumption.

    Splits the sequence at physical anchor boundaries (0, 48, 96, ...)
    and packages each segment with tonemapped sRGB PNG anchor frames,
    camera trajectory, and fitted motion enum.

    Args:
        fgpp_sequence: An ``FGPPSequence`` with per-frame channels.
        anchor_interval: Spacing between physical anchors (default 48).

    Returns:
        List of ``DegradedSegment`` objects, one per segment.
    """
    frames = fgpp_sequence.frames
    num_frames = len(frames)
    if num_frames == 0:
        return []

    # Compute anchor points
    anchors = _compute_anchor_points(num_frames, anchor_interval)

    # Build segments between consecutive anchors
    segments: list[DegradedSegment] = []
    for i in range(len(anchors) - 1):
        seg_start = anchors[i]
        seg_end = anchors[i + 1]

        # Extract first and last frames for this segment
        first_frame = frames[seg_start]
        last_frame = frames[seg_end]

        # Tonemap anchor frames to sRGB PNG
        if first_frame.direct_radiance is not None:
            first_u8 = _frame_to_srgb_u8(first_frame.direct_radiance.astype(np.float64))
        else:
            h, w = first_frame.height, first_frame.width
            first_u8 = np.zeros((h, w, 3), dtype=np.uint8)

        if last_frame.direct_radiance is not None:
            last_u8 = _frame_to_srgb_u8(last_frame.direct_radiance.astype(np.float64))
        else:
            h, w = last_frame.height, last_frame.width
            last_u8 = np.zeros((h, w, 3), dtype=np.uint8)

        first_png = _encode_png_bytes(first_u8)
        last_png = _encode_png_bytes(last_u8)

        # Extract camera trajectory [T_seg, 4, 4]
        seg_frames = frames[seg_start : seg_end + 1]
        trajectory = np.stack(
            [f.camera.world_matrix for f in seg_frames],
            axis=0,
        ).astype(np.float64)

        # Fit camera motion enum
        camera_motion, intensity = _fit_camera_motion(trajectory)

        # Optional: extract depth guide
        depth_guide: np.ndarray | None = None
        if all(f.depth is not None for f in seg_frames):
            depth_guide = np.stack(
                [f.depth.astype(np.float32) for f in seg_frames],
                axis=0,
            )

        # Optional: extract normal edge guide
        normal_edge: np.ndarray | None = None
        if all(f.world_normal is not None for f in seg_frames):
            normals = np.stack(
                [f.world_normal.astype(np.float32) for f in seg_frames],
                axis=0,
            )
            # Compute edge magnitude from spatial gradient of normals
            # Use simple Sobel-like finite differences
            dx = np.diff(normals, axis=2, prepend=normals[:, :, :1, :])
            dy = np.diff(normals, axis=1, prepend=normals[:, :1, :, :])
            edge_mag = np.sqrt(np.sum(dx**2, axis=-1) + np.sum(dy**2, axis=-1))
            normal_edge = edge_mag

        segments.append(
            DegradedSegment(
                start_frame=seg_start,
                end_frame=seg_end,
                first_anchor_png=first_png,
                last_anchor_png=last_png,
                camera_trajectory=trajectory,
                camera_motion_enum=camera_motion,
                motion_intensity=intensity,
                depth_guide=depth_guide,
                normal_edge_guide=normal_edge,
            )
        )

    return segments


# ---------------------------------------------------------------------------
# Idempotency key helper
# ---------------------------------------------------------------------------


def _compute_idempotency_key(
    scene_id: str,
    start_frame: int,
    end_frame: int,
    seed: int,
) -> str:
    """Compute a deterministic SHA-256 idempotency key.

    Args:
        scene_id: Scene identifier.
        start_frame: Segment start frame.
        end_frame: Segment end frame.
        seed: RNG seed.

    Returns:
        Hex-encoded SHA-256 hash string.
    """
    payload = f"{scene_id}:{start_frame}:{end_frame}:{seed}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# CloudApiTransport ABC
# ---------------------------------------------------------------------------


class CloudApiTransport(ABC):
    """Abstract transport for submitting segments to cloud APIs.

    Subclasses implement the actual HTTP/gRPC call to the cloud
    provider's video generation endpoint.
    """

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Unique provider name (e.g. ``"seedance"``)."""
        ...

    @abstractmethod
    def submit_segment(
        self,
        segment: DegradedSegment,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """Submit a segment and return generated frames.

        Args:
            segment: Degraded FGPP segment with anchor images.
            config: Generation configuration.

        Returns:
            ``[T_seg, H, W, 3]`` uint8 sRGB frames for this segment.
        """
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """Return ``True`` if the transport can reach its backend."""
        ...


# ---------------------------------------------------------------------------
# MockCloudTransport — deterministic CPU-only stub
# ---------------------------------------------------------------------------


class MockCloudTransport(CloudApiTransport):
    """Deterministic CPU-only mock transport for testing.

    Returns reproducible random frames seeded by the config seed and
    segment range.  Never makes network calls.
    """

    @property
    def provider_name(self) -> str:
        return "mock_cloud"

    def submit_segment(
        self,
        segment: DegradedSegment,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        """Return deterministic random frames for the segment.

        Validates segment structure, then generates ``[T, H, W, 3]``
        uint8 random frames using a seed derived from the config seed
        and segment boundaries.

        Args:
            segment: Degraded FGPP segment.
            config: Generation configuration.

        Returns:
            ``[T, H, W, 3]`` uint8 sRGB frames.
        """
        # Validate segment structure
        assert segment.first_anchor_png, "first_anchor_png is empty"
        assert segment.last_anchor_png, "last_anchor_png is empty"
        assert segment.start_frame <= segment.end_frame
        assert segment.camera_motion_enum in _VALID_CAMERA_MOTIONS
        assert 0.0 <= segment.motion_intensity <= 10.0

        # Deterministic seed from config + segment range
        combined_seed = config.seed ^ (segment.start_frame * 31) ^ (segment.end_frame * 97)
        rng = np.random.Generator(np.random.PCG64(combined_seed))

        num_frames = segment.end_frame - segment.start_frame + 1
        return rng.integers(
            0,
            256,
            size=(num_frames, config.height, config.width, 3),
            dtype=np.uint8,
        )

    def is_available(self) -> bool:
        return True


class HttpCloudTransport(CloudApiTransport):
    """HTTP transport for live cloud video generation services.

    Makes authenticated HTTP calls to the cloud provider's API.
    Raises BackendUnavailableError when endpoint is unreachable.
    """

    def __init__(
        self,
        provider: str,
        api_token: str,
        endpoint_url: str = "",
        timeout_s: float = 180.0,
    ) -> None:
        self._provider = provider
        self._api_token = api_token
        # Sanitize provider name for env var lookup: dots are illegal in
        # env var names (e.g. "seedance2.5" → "SEEDANCE25")
        env_provider = provider.upper().replace(".", "")
        raw_url = endpoint_url or os.environ.get(f"{env_provider}_API_URL", "")
        if raw_url:
            from synapse.bridge.http_security import validate_safe_url

            validate_safe_url(raw_url)
        self._endpoint_url = raw_url
        self._timeout = timeout_s

    @property
    def provider_name(self) -> str:
        return self._provider

    def is_available(self) -> bool:
        return bool(self._api_token and self._endpoint_url)

    def submit_segment(
        self,
        segment: DegradedSegment,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        if not self._endpoint_url:
            raise BackendUnavailableError(
                f"No endpoint URL configured for cloud provider '{self._provider}'.",
                agent_fix_hint=f"Set {self._provider.upper()}_API_URL to the service endpoint.",
            )
        import base64
        import io
        import json
        import urllib.error
        import urllib.request

        from synapse.bridge.http_security import safe_urlopen, validate_safe_url
        from synapse.telemetry import TraceContext

        validate_safe_url(self._endpoint_url)

        first_anchor_b64 = (
            base64.b64encode(segment.first_anchor_png).decode("ascii")
            if segment.first_anchor_png
            else ""
        )
        last_anchor_b64 = (
            base64.b64encode(segment.last_anchor_png).decode("ascii")
            if segment.last_anchor_png
            else ""
        )
        text_prompt = (
            config.extra.get("text_prompt", "")
            or getattr(config, "prompt", "")
            or getattr(segment, "text_prompt", "")
            or ""
        )

        depth_guide_b64: str | None = None
        if segment.depth_guide is not None:
            buf = io.BytesIO()
            np.save(buf, segment.depth_guide)
            depth_guide_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        normal_edge_guide_b64: str | None = None
        if segment.normal_edge_guide is not None:
            buf = io.BytesIO()
            np.save(buf, segment.normal_edge_guide)
            normal_edge_guide_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        trajectory_list: list[list[list[float]]] | None = None
        if segment.camera_trajectory is not None:
            trajectory_list = segment.camera_trajectory.tolist()

        req_payload = {
            "camera_motion": segment.camera_motion_enum,
            "motion_intensity": segment.motion_intensity,
            "start_frame": segment.start_frame,
            "end_frame": segment.end_frame,
            "seed": config.seed,
            "fps": config.fps,
            "width": config.width,
            "height": config.height,
            "first_anchor_png": first_anchor_b64,
            "last_anchor_png": last_anchor_b64,
            "text_prompt": text_prompt,
            "camera_trajectory": trajectory_list,
            "depth_guide": depth_guide_b64,
            "normal_edge_guide": normal_edge_guide_b64,
        }
        body_bytes = json.dumps(req_payload).encode("utf-8")
        idempotency_key = hashlib.sha256(body_bytes).hexdigest()
        trace_headers = TraceContext.current().to_headers()
        req = urllib.request.Request(
            self._endpoint_url,
            data=body_bytes,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self._api_token}",
                "Idempotency-Key": idempotency_key,
                **trace_headers,
            },
            method="POST",
        )
        try:
            with safe_urlopen(req, timeout=self._timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return np.array(data["frames"], dtype=np.uint8)
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to submit to {self._provider} at {self._endpoint_url}: {exc}",
                agent_fix_hint="Check API endpoint health and network connectivity.",
            ) from exc


# ---------------------------------------------------------------------------
# _BaseCloudAdapter — shared logic for all cloud adapters
# ---------------------------------------------------------------------------


class _BaseCloudAdapter(VideoModelAdapter, ABC):
    """Abstract base for Tier-2 blackbox cloud adapters.

    Provides common FGPP degradation, segment iteration, result
    concatenation (with duplicate anchor frame removal), and
    idempotency key computation.

    Subclasses must set ``_transport`` and implement adapter-specific
    properties.
    """

    def __init__(
        self,
        transport: CloudApiTransport | None = None,
        api_token: str | None = None,
    ) -> None:
        self._transport = transport
        self._api_token = api_token or os.environ.get(self._env_var_name, "")

    @property
    @abstractmethod
    def _env_var_name(self) -> str:
        """Environment variable name for the API token."""
        ...

    @property
    @abstractmethod
    def _anchor_interval(self) -> int:
        """Physical anchor interval for segment splitting."""
        ...

    @property
    @abstractmethod
    def _supports_depth_guide(self) -> bool:
        """Whether this adapter supports depth guide frames."""
        ...

    @property
    @abstractmethod
    def _supports_normal_guide(self) -> bool:
        """Whether this adapter supports normal edge guide frames."""
        ...

    @property
    def tier(self) -> AdapterTier:
        return "blackbox"

    def _ensure_transport(self) -> CloudApiTransport:
        """Return the transport, raising if unavailable.

        Raises:
            BackendUnavailableError: If no transport or API token.
        """
        if self._transport is not None:
            if not self._transport.is_available():
                raise BackendUnavailableError(
                    f"{self.adapter_id} transport is not available.",
                    agent_fix_hint=(
                        f"Check network connectivity to {self._transport.provider_name}."
                    ),
                )
            return self._transport

        # No transport provided — check for API token
        if not self._api_token:
            raise BackendUnavailableError(
                f"{self.adapter_id} requires an API token. "
                f"Set the {self._env_var_name} environment variable.",
                agent_fix_hint=(f"export {self._env_var_name}=<your-token>"),
            )

        # Sanitize adapter_id for env var: dots not allowed (e.g. seedance2.5 → SEEDANCE25)
        env_adapter_id = self.adapter_id.upper().replace(".", "")
        endpoint_url = os.environ.get(f"{env_adapter_id}_API_URL", "")
        if endpoint_url:
            live_transport = HttpCloudTransport(
                self.adapter_id, self._api_token, endpoint_url=endpoint_url
            )
            if live_transport.is_available():
                return live_transport

        raise BackendUnavailableError(
            f"No transport configured for {self.adapter_id}.",
            agent_fix_hint=(f"Provide a CloudApiTransport instance or set {self._env_var_name}."),
        )

    def prepare_conditions(
        self,
        fgpp_sequence: Any,
        config: VideoGenerationConfig,
    ) -> PreparedConditionPayload:
        """Degrade FGPP sequence into blackbox-ready segments.

        Calls ``degrade_fgpp_for_blackbox`` and stores segments in
        the ``extra`` dict of the payload.

        Args:
            fgpp_sequence: Source ``FGPPSequence``.
            config: Generation configuration.

        Returns:
            ``PreparedConditionPayload`` with segments in ``extra``.
        """
        segments = degrade_fgpp_for_blackbox(
            fgpp_sequence,
            anchor_interval=self._anchor_interval,
        )

        # Strip unsupported guides per adapter
        for seg in segments:
            if not self._supports_depth_guide:
                seg.depth_guide = None
            if not self._supports_normal_guide:
                seg.normal_edge_guide = None

        return PreparedConditionPayload(
            extra={
                "degraded_segments": segments,
                "scene_id": getattr(fgpp_sequence, "scene_id", ""),
            },
        )

    def generate(
        self,
        conditions: PreparedConditionPayload,
        config: VideoGenerationConfig,
    ) -> VideoResult:
        """Generate video by iterating segments and concatenating.

        Removes duplicate anchor frames at segment boundaries so the
        final frame count matches the original sequence length.

        Args:
            conditions: Payload from ``prepare_conditions()``.
            config: Generation configuration.

        Returns:
            ``VideoResult`` with concatenated sRGB uint8 frames.
        """
        transport = self._ensure_transport()
        segments: list[DegradedSegment] = conditions.extra.get("degraded_segments", [])
        scene_id: str = conditions.extra.get("scene_id", "")

        if not segments:
            return VideoResult(
                frames_srgb_u8=np.empty(
                    (0, config.height, config.width, 3),
                    dtype=np.uint8,
                ),
                fps=config.fps,
                seed=config.seed,
                adapter_id=self.adapter_id,
            )

        all_frames: list[np.ndarray] = []
        idempotency_keys: list[str] = []

        for i, seg in enumerate(segments):
            if conditions.text_prompt and not seg.text_prompt:
                seg.text_prompt = conditions.text_prompt
            key = _compute_idempotency_key(
                scene_id,
                seg.start_frame,
                seg.end_frame,
                config.seed,
            )
            idempotency_keys.append(key)

            frames = transport.submit_segment(seg, config)

            if i == 0:
                # First segment: include all frames
                all_frames.append(frames)
            else:
                # Subsequent segments: drop the first frame
                # (it's the shared anchor from previous segment)
                all_frames.append(frames[1:])

        result_frames = np.concatenate(all_frames, axis=0)

        # Validate generated frames are non-degenerate
        from synapse.metrics.image_quality import validate_output_non_degenerate

        validate_output_non_degenerate(result_frames)

        return VideoResult(
            frames_srgb_u8=result_frames,
            fps=config.fps,
            seed=config.seed,
            adapter_id=self.adapter_id,
            metadata={
                "idempotency_keys": idempotency_keys,
                "num_segments": len(segments),
            },
        )


# ---------------------------------------------------------------------------
# SeedanceAdapter — Seedance 2.5
# ---------------------------------------------------------------------------


@register_adapter
class SeedanceAdapter(_BaseCloudAdapter):
    """Blackbox adapter for Seedance 2.5 cloud API.

    Supports camera trajectory matrix, depth guide, and normal edge
    guide.
    """

    @property
    def adapter_id(self) -> str:
        return "seedance2.5"

    @property
    def _env_var_name(self) -> str:
        return "SEEDANCE_API_TOKEN"

    @property
    def _anchor_interval(self) -> int:
        return DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES

    @property
    def _supports_depth_guide(self) -> bool:
        return True

    @property
    def _supports_normal_guide(self) -> bool:
        return True


# ---------------------------------------------------------------------------
# KlingAdapter — Kling 1.5
# ---------------------------------------------------------------------------


@register_adapter
class KlingAdapter(_BaseCloudAdapter):
    """Blackbox adapter for Kling 1.5 cloud API.

    Uses ``camera_motion_enum`` + ``motion_intensity`` instead of raw
    trajectory matrix.  Does not support depth or normal guides.
    """

    @property
    def adapter_id(self) -> str:
        return "kling1.5"

    @property
    def _env_var_name(self) -> str:
        return "KLING_API_TOKEN"

    @property
    def _anchor_interval(self) -> int:
        return DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES

    @property
    def _supports_depth_guide(self) -> bool:
        return False

    @property
    def _supports_normal_guide(self) -> bool:
        return False


class CommercialPolicyRefusalError(BackendUnavailableError):
    """Raised when a closed commercial API refuses a benign PG-13 prompt (triggers Wan+VACE fallback)."""

    def __init__(self, message: str, *, provider: str = "veo") -> None:
        super().__init__(
            message,
            agent_fix_hint="Route segment automatically to local Wan 2.1 + VACE fallback.",
            details={"provider": provider, "fallback_route": "wan_vace"},
        )


class GoogleGenAITransport(CloudApiTransport):
    """Cloud transport backed by ``google-genai`` SDK (lazy-imported)."""

    def __init__(
        self,
        *,
        api_key: str = "",
        model: str = "veo-2.0-generate-001",
        poll_interval_seconds: float = 2.0,
        max_poll_attempts: int = 60,
        mp4_decoder: Any | None = None,
    ) -> None:
        self._api_key = (
            api_key or os.environ.get("GEMINI_API_KEY", "") or os.environ.get("GOOGLE_API_KEY", "")
        )
        self._model = model
        self._poll_interval_seconds = max(0.0, float(poll_interval_seconds))
        self._max_poll_attempts = max(1, int(max_poll_attempts))
        self._mp4_decoder = mp4_decoder

    @property
    def provider_name(self) -> str:
        return "google_genai"

    def is_available(self) -> bool:
        return bool(self._api_key)

    def _decode_mp4_bytes(self, video_bytes: bytes) -> np.ndarray:
        """Decode downloaded MP4 video bytes into ``[T, H, W, 3]`` uint8 RGB frames."""
        if callable(self._mp4_decoder):
            return np.asarray(self._mp4_decoder(video_bytes), dtype=np.uint8)
        import tempfile

        try:
            import cv2

            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=True) as tmp:
                tmp.write(video_bytes)
                tmp.flush()
                cap = cv2.VideoCapture(tmp.name)
                frames_list: list[np.ndarray] = []
                try:
                    while True:
                        ok, bgr = cap.read()
                        if not ok:
                            break
                        frames_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                finally:
                    cap.release()
            if frames_list:
                return np.stack(frames_list, axis=0).astype(np.uint8)
        except ImportError:
            pass
        raise BackendUnavailableError(
            "Cannot decode MP4 video bytes from google-genai (opencv-python-headless not installed).",
            agent_fix_hint="Install opencv-python-headless (`synapse[image]`) or provide mp4_decoder.",
        )

    def submit_segment(
        self,
        segment: DegradedSegment,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        if not self._api_key:
            raise BackendUnavailableError(
                "GEMINI_API_KEY / GOOGLE_API_KEY is required for GoogleGenAITransport.",
                agent_fix_hint="Export GEMINI_API_KEY or route through Wan+VACE fallback.",
            )
        import importlib
        import time

        try:
            genai = importlib.import_module("google.genai")
        except ImportError as exc:
            raise BackendUnavailableError(
                "google-genai package is not installed in this environment.",
                agent_fix_hint="Install google-genai>=1.0.0 or use Wan+VACE fallback.",
            ) from exc

        genai_types = getattr(genai, "types", None)
        if genai_types is None:
            try:
                genai_types = importlib.import_module("google.genai.types")
            except ImportError:
                genai_types = None

        client = genai.Client(api_key=self._api_key)
        prompt = (
            config.extra.get("text_prompt", "")
            or getattr(config, "prompt", "")
            or segment.text_prompt
            or "Cinematic character staging shot"
        )

        # Build first/last anchor image payloads when non-empty PNG bytes exist
        gen_kwargs: dict[str, Any] = {"model": self._model, "prompt": prompt}
        if segment.first_anchor_png:
            if genai_types is not None and hasattr(genai_types, "Image"):
                gen_kwargs["image"] = genai_types.Image(
                    image_bytes=segment.first_anchor_png, mime_type="image/png"
                )
            else:
                gen_kwargs["image"] = {
                    "image_bytes": segment.first_anchor_png,
                    "mime_type": "image/png",
                }
        cfg_dict: dict[str, Any] = {"number_of_videos": 1}
        if segment.last_anchor_png:
            if genai_types is not None and hasattr(genai_types, "Image"):
                cfg_dict["last_frame"] = genai_types.Image(
                    image_bytes=segment.last_anchor_png, mime_type="image/png"
                )
            else:
                cfg_dict["last_frame"] = {
                    "image_bytes": segment.last_anchor_png,
                    "mime_type": "image/png",
                }
        if genai_types is not None and hasattr(genai_types, "GenerateVideosConfig"):
            gen_kwargs["config"] = genai_types.GenerateVideosConfig(**cfg_dict)
        else:
            gen_kwargs["config"] = cfg_dict

        try:
            op = client.models.generate_videos(**gen_kwargs)
        except Exception as exc:
            msg = str(exc).lower()
            if any(tok in msg for tok in ("safety", "policy", "blocked", "rai", "prohibited")):
                raise CommercialPolicyRefusalError(
                    f"Commercial google-genai safety refusal: {exc}",
                    provider=self.provider_name,
                ) from exc
            raise BackendUnavailableError(
                f"google-genai video generation error: {exc}",
                agent_fix_hint="Retry request or fall back to Wan+VACE.",
            ) from exc

        # Async GenerateVideosOperation polling loop
        attempts = 0
        while getattr(op, "done", True) is False:
            attempts += 1
            if attempts > self._max_poll_attempts:
                raise BackendUnavailableError(
                    f"google-genai GenerateVideosOperation timed out after {self._max_poll_attempts} polls.",
                    agent_fix_hint="Increase max_poll_attempts or fall back to Wan+VACE.",
                )
            if self._poll_interval_seconds > 0.0:
                time.sleep(self._poll_interval_seconds)
            op = client.operations.get(op)

        op_error = getattr(op, "error", None)
        if op_error:
            err_msg = str(op_error).lower()
            if any(tok in err_msg for tok in ("safety", "policy", "blocked", "rai", "prohibited")):
                raise CommercialPolicyRefusalError(
                    f"Commercial google-genai safety refusal: {op_error}",
                    provider=self.provider_name,
                )
            raise BackendUnavailableError(
                f"google-genai GenerateVideosOperation failed: {op_error}",
                agent_fix_hint="Retry request or fall back to Wan+VACE.",
            )

        # Direct frames fast-path (simple test doubles)
        frames = getattr(op, "frames", None)
        if frames is not None:
            return np.asarray(frames, dtype=np.uint8)

        # Standard google-genai GenerateVideosOperation response -> download MP4
        response = getattr(op, "response", None) or getattr(op, "result", None)
        gen_videos = getattr(response, "generated_videos", None) if response is not None else None
        if gen_videos:
            video_obj = getattr(gen_videos[0], "video", None)
            if video_obj is not None:
                raw_bytes = getattr(video_obj, "video_bytes", None)
                if not raw_bytes and hasattr(client, "files") and hasattr(client.files, "download"):
                    downloaded = client.files.download(file=video_obj)
                    raw_bytes = (
                        downloaded
                        if isinstance(downloaded, (bytes, bytearray))
                        else getattr(video_obj, "video_bytes", None)
                    )
                if isinstance(raw_bytes, (bytes, bytearray)) and len(raw_bytes) > 0:
                    return self._decode_mp4_bytes(bytes(raw_bytes))

        raise CommercialPolicyRefusalError(
            "Commercial google-genai returned empty video payload.",
            provider=self.provider_name,
        )


# ---------------------------------------------------------------------------
# VeoAdapter — Veo (with optional GoogleGenAITransport)
# ---------------------------------------------------------------------------


@register_adapter
class VeoAdapter(_BaseCloudAdapter):
    """Blackbox adapter for Veo cloud API (supports HTTP endpoint or google-genai SDK)."""

    def __init__(
        self,
        transport: CloudApiTransport | None = None,
        api_token: str | None = None,
        *,
        use_google_genai: bool = False,
    ) -> None:
        resolved_token = (
            api_token or os.environ.get("VEO_API_TOKEN", "") or os.environ.get("GEMINI_API_KEY", "")
        )
        if transport is None and use_google_genai:
            transport = GoogleGenAITransport(api_key=resolved_token)
        super().__init__(transport=transport, api_token=resolved_token)

    @property
    def adapter_id(self) -> str:
        return "veo"

    @property
    def _env_var_name(self) -> str:
        return "VEO_API_TOKEN"

    @property
    def _anchor_interval(self) -> int:
        return DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES

    @property
    def _supports_depth_guide(self) -> bool:
        return True

    @property
    def _supports_normal_guide(self) -> bool:
        return False


@register_adapter
class GeminiOmniAdapter(_BaseCloudAdapter):
    """Gemini Omni multimodal video/reasoning adapter via google-genai SDK (RFC 0094 PR-131-04)."""

    def __init__(
        self,
        transport: CloudApiTransport | None = None,
        api_token: str | None = None,
    ) -> None:
        resolved = (
            api_token
            or os.environ.get("GEMINI_API_KEY", "")
            or os.environ.get("GOOGLE_API_KEY", "")
        )
        super().__init__(
            transport=transport
            if transport is not None
            else GoogleGenAITransport(api_key=resolved),
            api_token=resolved,
        )

    @property
    def adapter_id(self) -> str:
        return "gemini_omni"

    @property
    def _env_var_name(self) -> str:
        return "GEMINI_API_KEY"

    @property
    def _anchor_interval(self) -> int:
        return DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES

    @property
    def _supports_depth_guide(self) -> bool:
        return True

    @property
    def _supports_normal_guide(self) -> bool:
        return True


# Alias for backward and cross-subsystem compatibility
HttpSegmentTransport = HttpCloudTransport
