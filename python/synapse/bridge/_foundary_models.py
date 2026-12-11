# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Foundary service catalog, request/response envelopes, and abstract/mock transports.

Split from ``synapse.bridge.foundary_client`` (PR-M97-01) so each module stays
cohesive and well below the 800-LOC entropy cap.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

# Canonical 43 services aligned 1:1 with dervgen_serving.schemas.SERVING_SERVICES
CANONICAL_FOUNDARY_SERVICE_NAMES: tuple[str, ...] = (
    # Legacy RFC 0060 / 0093 / 0094 services (12)
    "sam2",
    "human_parsing",
    "trellis",
    "wham",
    "unirig",
    "gvhmr",
    "hamer",
    "smirk",
    "multi_hmr",
    "buddi",
    "mv_adapter",
    "decloth",
    # RFC 0099 Web 3D Studio multi-model superset (8)
    "flux",
    "instantmesh",
    "triposg",
    "trellis2",
    "hunyuan3d",
    "dust3r_sam2",
    "composable_human",
    "mv_adapter_iclight",
    # SYN-RFC-0072 Facial PBR Texture Reconstruction services (6)
    "face_parsing",
    "face_flame_fit",
    "face_gnm_fit",
    "face_delight_iclight",
    "face_uv_inpaint",
    "face_pbr_decompose",
    # RFC 0116 / PLAN-0196 Video-to-Asset & commercial-safe alternatives (7)
    "wan4_open",
    "vdm_upscaler_8k",
    "diffusion_renderer",
    "gvhmr_motion",
    "delight_open",
    "open_delight",
    "wham_comm",
    # SYN-RFC-0073 / RFC 0120 Couture & Video Motion Extraction (2)
    "couture_synth",
    "motion_extract",
    # RFC 0124 / RFC 0128 OmniMorph & Catalog embedding services (4)
    "face_landmark_ba",
    "clip_embed",
    "dinov2_embed",
    "arcface_r100",
    # SYN-RFC-0075 Tencent HY-Motion 1.0 Text-to-Motion services (2)
    "hy_motion_1_0",
    "hy_motion_1_0_lite",
    # RFC 0129 Split-Plane photo-guided face morph edit (1)
    "face_morph_edit",
    # SYN-RFC-0083 Paralinguistic nonverbal audio synthesis (1)
    "nonverbal_audio_synth",
)

# Deprecated / legacy aliases retained only for backward-compatible contract parsing
DEPRECATED_FOUNDARY_SERVICE_NAMES: tuple[str, ...] = (
    "cotracker",
    "megasam",
    "depth_anything",
    "visual_jev",
    "delight",
    "wan",
    "sdxl",
    "dust3r",
    "metric3d",
    "intrinsic_image",
)

FOUNDARY_SERVICE_NAMES: tuple[str, ...] = (
    CANONICAL_FOUNDARY_SERVICE_NAMES + DEPRECATED_FOUNDARY_SERVICE_NAMES
)

FoundaryServiceName = Literal[
    # Canonical 43 dervgen_serving services
    "sam2",
    "human_parsing",
    "trellis",
    "wham",
    "unirig",
    "gvhmr",
    "hamer",
    "smirk",
    "multi_hmr",
    "buddi",
    "mv_adapter",
    "decloth",
    "flux",
    "instantmesh",
    "triposg",
    "trellis2",
    "hunyuan3d",
    "dust3r_sam2",
    "composable_human",
    "mv_adapter_iclight",
    "face_parsing",
    "face_flame_fit",
    "face_gnm_fit",
    "face_delight_iclight",
    "face_uv_inpaint",
    "face_pbr_decompose",
    "wan4_open",
    "vdm_upscaler_8k",
    "diffusion_renderer",
    "gvhmr_motion",
    "delight_open",
    "open_delight",
    "wham_comm",
    "couture_synth",
    "motion_extract",
    "face_landmark_ba",
    "clip_embed",
    "dinov2_embed",
    "arcface_r100",
    "hy_motion_1_0",
    "hy_motion_1_0_lite",
    "face_morph_edit",
    "nonverbal_audio_synth",
    "cotracker",
    "megasam",
    "depth_anything",
    "visual_jev",
    "delight",
    "wan",
    "sdxl",
    "dust3r",
    "metric3d",
    "intrinsic_image",
]


class FoundaryRequest(BaseModel):
    """Base request model for foundary services."""

    service: FoundaryServiceName
    job_id: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)


class FoundaryResponse(BaseModel):
    """Base response model from foundary services."""

    status: Literal["ok", "error"] = "ok"
    service: str = ""
    outputs: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""
    elapsed_seconds: float = 0.0


class FoundaryJobStatus(BaseModel):
    """Async job status descriptor for foundary container inference."""

    job_id: str
    service: str
    state: Literal["queued", "running", "succeeded", "failed"] = "queued"
    progress: float = 0.0
    outputs: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""


class FoundaryTransport(ABC):
    """Abstract transport for communicating with foundary services."""

    @abstractmethod
    def submit(self, request: FoundaryRequest) -> FoundaryResponse:
        """Submit a request and return the response."""

    def submit_job(self, request: FoundaryRequest) -> FoundaryJobStatus:
        """Submit an asynchronous inference job (default wraps synchronous :meth:`submit`)."""
        resp = self.submit(request)
        jid = request.job_id or f"job_{request.service}"
        if resp.status == "error":
            return FoundaryJobStatus(
                job_id=jid,
                service=request.service,
                state="failed",
                progress=1.0,
                outputs=resp.outputs,
                error_message=resp.error_message,
            )
        return FoundaryJobStatus(
            job_id=jid,
            service=request.service,
            state="succeeded",
            progress=1.0,
            outputs=resp.outputs,
        )

    def poll_job(self, job_id: str, service: str = "") -> FoundaryJobStatus:
        """Query current state of an asynchronous inference job."""
        raise NotImplementedError(
            f"{type(self).__name__}.poll_job(job_id={job_id!r}, service={service!r}) "
            "is not implemented."
        )

    def wait_for_job(
        self,
        job_id: str,
        service: str = "",
        *,
        timeout_seconds: float = 300.0,
        poll_interval_seconds: float = 0.5,
    ) -> FoundaryResponse:
        """Poll an async job until completion or raise ``BackendUnavailableError`` (exit 30)."""
        from synapse.errors import BackendUnavailableError

        deadline = time.monotonic() + max(0.0, timeout_seconds)
        delay = max(0.01, poll_interval_seconds)
        while True:
            status = self.poll_job(job_id, service=service)
            if status.state == "succeeded":
                return FoundaryResponse(
                    status="ok",
                    service=status.service or service,
                    outputs=status.outputs,
                )
            if status.state == "failed":
                raise BackendUnavailableError(
                    f"Foundary async job '{job_id}' ({service}) failed: "
                    f"{status.error_message or 'unknown error'}",
                    agent_fix_hint="Inspect foundary container job logs and GPU VRAM.",
                )
            if time.monotonic() >= deadline:
                raise BackendUnavailableError(
                    f"Timed out waiting for foundary job '{job_id}' ({service}) "
                    f"after {timeout_seconds:.1f}s.",
                    agent_fix_hint="Increase timeout_seconds or inspect foundary worker queue.",
                )
            time.sleep(min(delay, max(0.01, deadline - time.monotonic())))
            delay = min(delay * 1.5, 5.0)

    def list_serving_recipes(
        self,
        rfc: str = "RFC-0060",
        role: str = "",
    ) -> list[dict[str, Any]]:
        """Query registered serving recipes filtered by optional RFC anchor and role."""
        _ = (rfc, role)
        return []

    def resolve_service_endpoint(self, service: str) -> str:
        """Resolve data-plane base URL for *service*."""
        _ = service
        return ""


class MockFoundaryTransport(FoundaryTransport):
    """Mock transport that returns dummy successful responses for offline tests."""

    def __init__(self, latency_seconds: float = 0.0) -> None:
        self._latency = latency_seconds
        self._jobs: dict[str, FoundaryJobStatus] = {}

    def submit(self, request: FoundaryRequest) -> FoundaryResponse:
        """Return a synthetic ``ok`` response with ``{"mock": True}``."""
        return FoundaryResponse(
            status="ok",
            service=request.service,
            outputs={"mock": True},
            elapsed_seconds=self._latency,
        )

    def submit_job(self, request: FoundaryRequest) -> FoundaryJobStatus:
        """Simulate async job submission and cache completion payload."""
        resp = self.submit(request)
        jid = request.job_id or f"mock_{request.service}_{len(self._jobs) + 1}"
        st = FoundaryJobStatus(
            job_id=jid,
            service=request.service,
            state="succeeded" if resp.status == "ok" else "failed",
            progress=1.0,
            outputs=resp.outputs,
            error_message=resp.error_message,
        )
        self._jobs[jid] = st
        return st

    def poll_job(self, job_id: str, service: str = "") -> FoundaryJobStatus:
        """Return cached mock job status."""
        if job_id in self._jobs:
            return self._jobs[job_id]
        return FoundaryJobStatus(
            job_id=job_id,
            service=service,
            state="succeeded",
            progress=1.0,
            outputs={"mock": True},
        )

    def list_serving_recipes(
        self,
        rfc: str = "RFC-0060",
        role: str = "",
    ) -> list[dict[str, Any]]:
        """Return built-in Foundary serving recipe metadata for offline tests."""
        catalog: list[dict[str, Any]] = [
            {"id": "sam2", "role": "segmentation", "rfc_anchor": "RFC-0060", "engine": "container"},
            {"id": "dust3r", "role": "sfm", "rfc_anchor": "RFC-0060", "engine": "container"},
            {"id": "metric3d-v2", "role": "depth", "rfc_anchor": "RFC-0060", "engine": "container"},
            {
                "id": "cotracker3",
                "role": "tracking",
                "rfc_anchor": "RFC-0060",
                "engine": "container",
            },
            {"id": "wham", "role": "mocap", "rfc_anchor": "RFC-0060", "engine": "container"},
            {"id": "trellis", "role": "gen3d", "rfc_anchor": "RFC-0060", "engine": "container"},
            {
                "id": "intrinsic-image",
                "role": "intrinsic",
                "rfc_anchor": "RFC-0060",
                "engine": "container",
            },
            {"id": "deepseek-r1", "role": "planner", "rfc_anchor": "RFC-0053", "engine": "vllm"},
            {"id": "deepseek-v3", "role": "actor", "rfc_anchor": "RFC-0053", "engine": "vllm"},
            {"id": "qwen2.5-vl-72b", "role": "critic", "rfc_anchor": "RFC-0053", "engine": "vllm"},
            {
                "id": "qwen2.5-vl-7b",
                "role": "critic_lite",
                "rfc_anchor": "RFC-0053",
                "engine": "vllm",
            },
        ]
        rfc_norm = rfc.strip().upper()
        role_norm = role.strip().lower()
        return [
            item
            for item in catalog
            if (not rfc_norm or item["rfc_anchor"].upper() == rfc_norm)
            and (not role_norm or item["role"].lower() == role_norm)
        ]

    def resolve_service_endpoint(self, service: str) -> str:
        """Return synthetic mock endpoint URL for tests."""
        return f"mock://foundary/{service}"
