# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""HTTP, mock, and Google GenAI transports for blackbox cloud video adapters."""

from __future__ import annotations

import hashlib
import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

from synapse.adapters.base import VideoGenerationConfig
from synapse.errors import BackendUnavailableError

if TYPE_CHECKING:
    from synapse.adapters.cloud import DegradedSegment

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
        if not self._endpoint_url.startswith(("http://", "https://")):
            raise BackendUnavailableError(
                f"Unsupported endpoint URL scheme: {self._endpoint_url!r}"
            )
        req = urllib.request.Request(  # noqa: S310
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


class CommercialPolicyRefusalError(BackendUnavailableError):
    """Raised when a closed commercial API refuses a benign PG-13 prompt (triggers Wan+VACE fallback)."""

    def __init__(self, message: str, *, provider: str = "veo") -> None:
        super().__init__(
            message,
            agent_fix_hint="Route segment automatically to local Wan 2.1 + VACE fallback.",
            details={"provider": provider, "fallback_route": "wan_vace"},
        )


class GoogleGenAITransport(CloudApiTransport):
    """Cloud transport backed by L1 AI Egress Gateway (preferred) or ``google-genai`` SDK fallback."""

    def __init__(
        self,
        *,
        api_key: str = "",
        gateway_url: str = "",
        bearer_token: str = "",
        model: str = "veo-2.0-generate-001",
        poll_interval_seconds: float = 2.0,
        max_poll_attempts: int = 60,
        mp4_decoder: Any | None = None,
    ) -> None:
        from synapse.bridge.http_json import (
            resolve_ai_gateway_token,
            resolve_ai_gateway_url,
            resolve_gemini_api_key,
        )

        self._api_key = resolve_gemini_api_key(api_key).api_key
        resolved_gw, _ = resolve_ai_gateway_url("/gemini/generate", explicit_url=gateway_url)
        self._gateway_url = resolved_gw
        self._gateway_token = resolve_ai_gateway_token(bearer_token)
        self._model = model
        self._poll_interval_seconds = max(0.0, float(poll_interval_seconds))
        self._max_poll_attempts = max(1, int(max_poll_attempts))
        self._mp4_decoder = mp4_decoder

    @property
    def provider_name(self) -> str:
        return "google_genai"

    def is_available(self) -> bool:
        return bool(self._gateway_url or self._api_key)

    def _submit_via_gateway(
        self,
        segment: DegradedSegment,
        config: VideoGenerationConfig,
    ) -> np.ndarray:
        import base64

        from synapse.bridge.http_json import http_json_request

        prompt = (
            config.extra.get("text_prompt", "")
            or getattr(config, "prompt", "")
            or segment.text_prompt
            or "Cinematic character staging shot"
        )
        req_body: dict[str, Any] = {
            "model": self._model,
            "prompt": prompt,
            "width": config.width,
            "height": config.height,
            "fps": config.fps,
            "seed": config.seed,
            "start_frame": segment.start_frame,
            "end_frame": segment.end_frame,
            "camera_motion": segment.camera_motion_enum,
            "motion_intensity": segment.motion_intensity,
            "first_anchor_png": (
                base64.b64encode(segment.first_anchor_png).decode("ascii")
                if segment.first_anchor_png
                else ""
            ),
            "last_anchor_png": (
                base64.b64encode(segment.last_anchor_png).decode("ascii")
                if segment.last_anchor_png
                else ""
            ),
        }
        data = http_json_request(
            self._gateway_url,
            payload={
                "model": self._model,
                "api_version": "v1beta",
                "request_body": req_body,
            },
            bearer_token=self._gateway_token or None,
            timeout_sec=180.0,
            allow_loopback=True,
        )
        if isinstance(data.get("frames"), list):
            return np.asarray(data["frames"], dtype=np.uint8)
        video_b64 = data.get("video_base64")
        if isinstance(video_b64, str) and video_b64:
            return self._decode_mp4_bytes(base64.b64decode(video_b64))
        outputs = data.get("outputs")
        if isinstance(outputs, list):
            for out in outputs:
                if isinstance(out, dict) and isinstance(out.get("data"), str) and out["data"]:
                    raw = base64.b64decode(out["data"])
                    if str(out.get("mime_type", "")).startswith("video/"):
                        return self._decode_mp4_bytes(raw)
        raise CommercialPolicyRefusalError(
            "Commercial gateway returned empty video payload.",
            provider=self.provider_name,
        )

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
        if self._gateway_url:
            return self._submit_via_gateway(segment, config)
        if not self._api_key:
            raise BackendUnavailableError(
                "DERVGEN_AI_GATEWAY_URL or GEMINI_API_KEY / GOOGLE_API_KEY is required for GoogleGenAITransport.",
                agent_fix_hint="Export DERVGEN_AI_GATEWAY_URL (preferred) or GEMINI_API_KEY, or route through Wan+VACE fallback.",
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
