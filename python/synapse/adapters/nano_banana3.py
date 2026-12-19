# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Controlled commercial inference adapter for Google Nano Banana 3 (``gemini-nano-banana-3``).

Implements Wave P2A from ``docs/review-nano-banana3-practices-and-adoption.md``:
- Targets the Interactions API (``google-genai >= 3.8.0``) with automatic ``v1beta`` opt-in
  whenever any of the 5 ``v1beta``-only NB3 surfaces are requested (``response_format.background``,
  ``mime_type="image/png"``, ``image_size="8K"``, ``generation_config.image_config.task``, or
  hard-mask ``ImageContent.annotations`` ``image_metadata``).
- Enforces every verified official NB3 guardrail deterministically before transmission:
  * Strips banned parameters (``temperature``, ``top_p``, ``top_k``, ``seed``, ``max_output_tokens``).
  * Rejects ``thinking_level="low"`` and unsupported ``"512"`` resolution (ExitCode 10).
  * Locks ``layer_decomposition`` to ``background="auto"`` + ``mime_type="image/png"`` +
    ``thinking_level="high"`` + explicit ``"do not re-center or crop"`` registration clause.
  * Enforces ``upscale`` image-only inputs (1-14 images, no text prompt, no ``aspect_ratio``,
    no tools; ``"8K"`` requires ``>= 2K`` input).
  * Enforces ``svg_layering`` single-turn no-tools constraint (``thinking_level`` in
    ``{"medium", "high"}``) and extracts both ``image/svg+xml`` and flattened PNG preview.
  * Enforces ``hard_mask`` lossless PNG EXIF/pixel dimension parity, defensive ``<= 2K`` bound,
    and post-edit programmatic visible-pixel hard lock (``np.where``) + ``unmasked_drift_delta_e00``.
  * Enforces ``timeout_ms >= 300_000`` (300s) for heavy modes, ``Retry-After`` exponential backoff,
    deterministic ``client_business_id`` idempotency keys, and unconditional anti-distillation
    provenance tagging (``training_allowed=False`` / ``NEG-EV03`` / ``NEG-BP03``).
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import struct
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from synapse.bridge.http_security import read_bounded_response, safe_urlopen
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.io.png import PNG_MAGIC, decode_png_strict, encode_png_stdlib
from synapse.style.aces_color import ciede2000_delta_e, rgb_to_lab

NB3_MODEL_ID = "gemini-nano-banana-3"
NB3_GATEWAY_URL_ENV = "DERVGEN_AI_GATEWAY_URL"
NB3_GEMINI_ENDPOINT_ENV = "DERVGEN_GEMINI_ENDPOINT"
NB3_GATEWAY_TOKEN_ENV = "DERVGEN_AI_GATEWAY_TOKEN"
NB3_MIN_TIMEOUT_MS = 300_000
NB3_DEFAULT_TIMEOUT_MS = 120_000
NB3_MAX_REFERENCE_IMAGES = 14
NB3_MIN_2K_PX = 1536
NB3_DEFENSIVE_HARD_MASK_MAX_PX = 2048
NB3_HARD_MASK_THRESHOLD = 127

NB3_BANNED_PARAMS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "seed",
        "max_output_tokens",
    }
)

NB3_VALID_RESOLUTIONS: frozenset[str] = frozenset({"1K", "2K", "4K", "8K"})
NB3_VALID_THINKING_LEVELS: frozenset[str] = frozenset({"minimal", "medium", "high"})

NB3Resolution = Literal["1K", "2K", "4K", "8K"]
NB3ThinkingLevel = Literal["minimal", "medium", "high"]
NB3BackgroundMode = Literal["auto", "transparent", "opaque"]
NB3ReferenceRole = Literal["reference", "base_image", "mask"]
NB3TaskMode = Literal[
    "generate",
    "edit",
    "hard_mask",
    "layer_decomposition",
    "upscale",
    "svg_layering",
    "dense_perception",
]

_LAYER_NO_CROP_CLAUSE = (
    "Do not re-center, zoom, or crop; return full-canvas pixel-registered PNG layers."
)


class NB3RateLimitError(BackendUnavailableError):
    """Transient 429/503 error carrying an optional ``Retry-After`` delay hint."""

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(
            message,
            agent_fix_hint="Wait for Retry-After backoff or reduce concurrent 4K/8K NB3 requests.",
            details={"retry_after_s": retry_after_s},
        )
        self.retry_after_s = retry_after_s


@dataclass(frozen=True)
class NB3ReferenceImage:
    """Single reference, base_image, or binary PNG hard-mask image input."""

    png_bytes: bytes
    mime_type: str = "image/png"
    reference_type: NB3ReferenceRole = "reference"


@dataclass(frozen=True)
class NB3RequestSpec:
    """Declarative request contract for controlled ``gemini-nano-banana-3`` inference."""

    task_mode: NB3TaskMode = "generate"
    prompt: str = ""
    references: tuple[NB3ReferenceImage, ...] = ()
    image_size: str = "2K"
    aspect_ratio: str | None = "1:1"
    mime_type: str | None = "image/png"
    background: NB3BackgroundMode | None = None
    thinking_level: str | None = None
    previous_interaction_id: str | None = None
    tools: tuple[dict[str, Any], ...] = ()
    extra_params: Mapping[str, Any] = field(default_factory=dict)
    client_business_id: str | None = None
    timeout_ms: int | None = None
    defensive_hard_mask_max_px: int | None = NB3_DEFENSIVE_HARD_MASK_MAX_PX
    enforce_visible_pixel_lock: bool = True


@dataclass(frozen=True)
class NB3SanitizedPayload:
    """Validated Interactions API request ready for SDK/HTTP transport."""

    model: str
    api_version: Literal["v1", "v1beta"]
    timeout_ms: int
    client_business_id: str
    stripped_banned_params: tuple[str, ...]
    request_body: dict[str, Any]


@dataclass(frozen=True)
class NB3ResponseArtifact:
    """Structured inference output stamped with mandatory anti-distillation provenance."""

    images_png: list[bytes]
    svg_xml: str | None
    interaction_id: str | None
    api_version: Literal["v1", "v1beta"]
    client_business_id: str
    provenance: dict[str, Any]
    unmasked_drift_delta_e00: float | None = None
    pre_lock_unmasked_drift_delta_e00: float | None = None
    visible_locked_applied: bool = False
    attempts: int = 1
    stripped_banned_params: tuple[str, ...] = ()


class NanoBanana3Transport(Protocol):
    """Transport abstraction enabling deterministic unit testing or live ``google-genai`` calls."""

    def send(self, payload: NB3SanitizedPayload) -> dict[str, Any]:
        """Transmit a sanitized Interactions API payload and return raw response dict."""


def _inspect_png_ihdr_bytes(data: bytes, label: str) -> tuple[int, int, int, int]:
    """Verify PNG magic & IHDR header in-memory and return ``(width, height, bit_depth, color_type)``."""
    if len(data) < 33 or data[:8] != PNG_MAGIC or data[12:16] != b"IHDR":
        raise ContractValidationError(
            f"NB3 input '{label}' must be a valid lossless PNG (invalid PNG magic/IHDR).",
            agent_fix_hint="Encode reference/mask inputs as lossless image/png before calling NB3.",
        )
    width, height, bit_depth, color_type, _comp, _filt, _interlace = struct.unpack(
        ">IIBBBBB", data[16:29]
    )
    if width <= 0 or height <= 0:
        raise ContractValidationError(
            f"NB3 PNG input '{label}' has invalid dimensions {width}x{height}.",
            agent_fix_hint="Provide non-empty PNG dimensions.",
        )
    return int(width), int(height), int(bit_depth), int(color_type)


def _compute_idempotency_key(
    task_mode: str,
    prompt: str,
    image_size: str,
    aspect_ratio: str | None,
    references: Sequence[NB3ReferenceImage],
) -> str:
    h = hashlib.sha256()
    h.update(f"{NB3_MODEL_ID}|{task_mode}|{image_size}|{aspect_ratio or ''}|{prompt}".encode())
    for ref in references:
        h.update(ref.reference_type.encode())
        h.update(hashlib.sha256(ref.png_bytes).digest())
    return f"nb3-{h.hexdigest()[:24]}"


def build_nb3_interactions_payload(spec: NB3RequestSpec) -> NB3SanitizedPayload:
    """Validate and compile an :class:`NB3RequestSpec` into an Interactions API payload."""
    if spec.image_size not in NB3_VALID_RESOLUTIONS:
        raise ContractValidationError(
            f"Unsupported NB3 image_size={spec.image_size!r} (expected one of {sorted(NB3_VALID_RESOLUTIONS)}; '512' is unsupported).",
            agent_fix_hint="Set image_size to '1K', '2K', '4K', or '8K'.",
        )

    if len(spec.references) > NB3_MAX_REFERENCE_IMAGES:
        raise ContractValidationError(
            f"NB3 accepts at most {NB3_MAX_REFERENCE_IMAGES} reference images, got {len(spec.references)}.",
            agent_fix_hint="Limit references to <= 14 PNG images.",
        )

    # Strip banned sampling parameters & max_output_tokens cleanly (NB3-FIX-04)
    stripped: list[str] = []
    sanitized_extra: dict[str, Any] = {}
    for k, v in sorted(spec.extra_params.items()):
        if k.lower() in NB3_BANNED_PARAMS:
            stripped.append(k)
        else:
            sanitized_extra[k] = v

    # Validate thinking_level ('low' returns HTTP 400 INVALID_ARGUMENT)
    thinking = spec.thinking_level
    if thinking is not None and thinking not in NB3_VALID_THINKING_LEVELS:
        raise ContractValidationError(
            f"Invalid NB3 thinking_level={thinking!r}: 'low' returns HTTP 400 INVALID_ARGUMENT "
            "(supported: 'minimal', 'medium', 'high').",
            agent_fix_hint="Use thinking_level='medium' (default) or 'high' (or 'minimal').",
        )

    mime_type = spec.mime_type
    background = spec.background
    aspect_ratio = spec.aspect_ratio
    prompt_text = spec.prompt.strip()
    image_config: dict[str, Any] = {}
    needs_v1beta = False

    if spec.task_mode == "layer_decomposition":
        if background == "transparent":
            raise ContractValidationError(
                "NB3-FIX-02 violation: layer_decomposition forbids background='transparent' "
                "(it strips Layer 0 background). Leave background unset or 'auto'.",
                agent_fix_hint="Set background='auto' (or None) for Layer Decomposition.",
            )
        background = "auto"
        mime_type = "image/png"
        if thinking is None:
            thinking = "high"
        if not aspect_ratio:
            raise ContractValidationError(
                "NB3 layer_decomposition requires matching source aspect_ratio.",
                agent_fix_hint="Pass the source image aspect_ratio (e.g. '1:1' or '3:4').",
            )
        if "re-center" not in prompt_text.lower() and "do not crop" not in prompt_text.lower():
            prompt_text = f"{prompt_text} {_LAYER_NO_CROP_CLAUSE}".strip()
        needs_v1beta = True

    elif spec.task_mode == "upscale":
        if prompt_text:
            raise ContractValidationError(
                "NB3-FIX-04 violation: task='upscale' forbids text prompts.",
                agent_fix_hint="Pass image-only inputs with prompt='' for task_mode='upscale'.",
            )
        if aspect_ratio is not None:
            raise ContractValidationError(
                "NB3-FIX-04 violation: task='upscale' requires omitting aspect_ratio (aspect_ratio=None).",
                agent_fix_hint="Set aspect_ratio=None when calling task_mode='upscale'.",
            )
        if spec.tools:
            raise ContractValidationError(
                "NB3 task='upscale' forbids tools.",
                agent_fix_hint="Pass tools=() for task_mode='upscale'.",
            )
        if not spec.references:
            raise ContractValidationError(
                "NB3 task='upscale' requires 1..14 input images.",
                agent_fix_hint="Provide at least one NB3ReferenceImage to upscale.",
            )
        if spec.image_size == "1K":
            raise ContractValidationError(
                "NB3 task='upscale' target image_size must be '2K', '4K', or '8K'.",
                agent_fix_hint="Choose '2K', '4K', or '8K' for upscale output.",
            )
        if spec.image_size == "8K":
            for idx, ref in enumerate(spec.references):
                rw, rh, _, _ = _inspect_png_ihdr_bytes(ref.png_bytes, f"upscale_ref_{idx}")
                if max(rw, rh) < NB3_MIN_2K_PX:
                    raise ContractValidationError(
                        f"NB3-FIX-04 violation: 8K upscale requires >= 2K input, "
                        f"got {rw}x{rh} on ref #{idx} (1K -> 8K jump forbidden).",
                        agent_fix_hint="Upscale to 2K/4K first or provide a >= 2K source PNG.",
                    )
        image_config["task"] = "upscale"
        needs_v1beta = True

    elif spec.task_mode == "svg_layering":
        if spec.previous_interaction_id is not None:
            raise ContractValidationError(
                "NB3 task='svg_layering' is single-turn only (previous_interaction_id forbidden).",
                agent_fix_hint="Set previous_interaction_id=None for svg_layering.",
            )
        if spec.tools:
            raise ContractValidationError(
                "NB3 task='svg_layering' forbids tools.",
                agent_fix_hint="Set tools=() for svg_layering.",
            )
        if thinking is None:
            thinking = "medium"
        if thinking not in ("medium", "high"):
            raise ContractValidationError(
                f"NB3 task='svg_layering' only supports thinking_level 'medium' or 'high', got {thinking!r}.",
                agent_fix_hint="Set thinking_level='medium' or 'high' for svg_layering.",
            )
        image_config["task"] = "svg_layering"
        needs_v1beta = True

    elif spec.task_mode == "hard_mask":
        bases = [r for r in spec.references if r.reference_type == "base_image"]
        masks = [r for r in spec.references if r.reference_type == "mask"]
        if len(bases) != 1 or len(masks) != 1:
            raise ContractValidationError(
                f"NB3 hard_mask requires exactly 1 base_image and 1 mask "
                f"(got {len(bases)} base_image, {len(masks)} mask).",
                agent_fix_hint="Tag inputs with reference_type='base_image' and reference_type='mask'.",
            )
        bw, bh, _, _ = _inspect_png_ihdr_bytes(bases[0].png_bytes, "base_image")
        mw, mh, _, _ = _inspect_png_ihdr_bytes(masks[0].png_bytes, "mask")
        if (bw, bh) != (mw, mh):
            raise ContractValidationError(
                f"NB3-FIX-01 hard_mask dimension mismatch: base_image {bw}x{bh} != mask {mw}x{mh}.",
                agent_fix_hint="Match lossless PNG mask dimensions to EXIF-oriented base_image.",
            )
        if (
            spec.defensive_hard_mask_max_px is not None
            and max(bw, bh) > spec.defensive_hard_mask_max_px
        ):
            raise ContractValidationError(
                f"NB3-FIX-01 defensive hard_mask cap exceeded: {bw}x{bh} > "
                f"{spec.defensive_hard_mask_max_px}px. Run <= 2K Hard-Mask + visible lock -> upscale 4K.",
                agent_fix_hint="Downsample to <= 2K for Hard-Mask editing, then apply task='upscale'.",
            )
        mime_type = "image/png"
        needs_v1beta = True

    elif spec.task_mode == "dense_perception":
        mime_type = "image/png"
        if thinking is None:
            thinking = "high"
        needs_v1beta = True

    if background == "transparent" and mime_type == "image/jpeg":
        raise ContractValidationError(
            "NB3-FIX-02 violation: background='transparent' cannot be paired with mime_type='image/jpeg' (HTTP 400).",
            agent_fix_hint="Set mime_type='image/png' or leave mime_type unset when background='transparent'.",
        )

    if (
        background is not None
        or mime_type == "image/png"
        or spec.image_size == "8K"
        or bool(image_config)
    ):
        needs_v1beta = True

    # Build Interactions API input blocks
    input_blocks: list[dict[str, Any]] = []
    for ref in spec.references:
        block: dict[str, Any] = {
            "type": "image",
            "mime_type": ref.mime_type,
            "data": base64.b64encode(ref.png_bytes).decode("ascii"),
        }
        if ref.reference_type in ("base_image", "mask"):
            block["annotations"] = [
                {"type": "image_metadata", "reference_type": ref.reference_type}
            ]
            needs_v1beta = True
        input_blocks.append(block)
    if prompt_text:
        input_blocks.append({"type": "text", "text": prompt_text})

    response_format: dict[str, Any] = {
        "type": "image",
        "image_size": spec.image_size,
    }
    if mime_type is not None:
        response_format["mime_type"] = mime_type
    if aspect_ratio is not None:
        response_format["aspect_ratio"] = aspect_ratio
    if background is not None:
        response_format["background"] = background

    generation_config: dict[str, Any] = dict(sanitized_extra)
    if thinking is not None:
        generation_config["thinking_level"] = thinking
    if image_config:
        generation_config["image_config"] = image_config

    body: dict[str, Any] = {
        "model": NB3_MODEL_ID,
        "input": input_blocks,
        "response_modalities": ["image"] if spec.task_mode == "upscale" else ["text", "image"],
        "response_format": response_format,
    }
    if generation_config:
        body["generation_config"] = generation_config
    if spec.previous_interaction_id is not None:
        body["previous_interaction_id"] = spec.previous_interaction_id
    if spec.tools:
        body["tools"] = list(spec.tools)

    heavy_mode = spec.image_size in ("4K", "8K") or spec.task_mode in (
        "svg_layering",
        "layer_decomposition",
        "upscale",
    )
    min_timeout = NB3_MIN_TIMEOUT_MS if heavy_mode else NB3_DEFAULT_TIMEOUT_MS
    timeout_ms = max(min_timeout, spec.timeout_ms or min_timeout)

    biz_id = spec.client_business_id or _compute_idempotency_key(
        spec.task_mode,
        prompt_text,
        spec.image_size,
        aspect_ratio,
        spec.references,
    )
    api_version: Literal["v1", "v1beta"] = "v1beta" if needs_v1beta else "v1"
    return NB3SanitizedPayload(
        model=NB3_MODEL_ID,
        api_version=api_version,
        timeout_ms=timeout_ms,
        client_business_id=biz_id,
        stripped_banned_params=tuple(stripped),
        request_body=body,
    )


def _resolve_gateway_gemini_url(base_url: str) -> str:
    """Normalize an L1 AI Egress gateway URL to its ``/gemini/generate`` endpoint."""
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.endswith("/gemini/generate"):
        return cleaned
    if cleaned.endswith("/api/v1/ai"):
        return f"{cleaned}/gemini/generate"
    return f"{cleaned}/api/v1/ai/gemini/generate"


def _parse_retry_after_header(value: str | None) -> float | None:
    if not value:
        return None
    try:
        parsed = float(value.strip())
    except ValueError:
        return None
    return parsed if parsed >= 0.0 else None


class GatewayNB3Provider:
    """RFC 0155 default NB3 provider routing through Foundary L1 AI Egress (``/api/v1/ai/gemini/generate``).

    Authenticates with Passport M2M Bearer tokens (never reads static ``GEMINI_API_KEY``).
    """

    def __init__(
        self,
        *,
        gateway_url: str | None = None,
        bearer_token: str | None = None,
        token_provider: Callable[[], str] | None = None,
        url_env: str = NB3_GATEWAY_URL_ENV,
        fallback_url_env: str = NB3_GEMINI_ENDPOINT_ENV,
        token_env: str = NB3_GATEWAY_TOKEN_ENV,
    ) -> None:
        self._gateway_url = gateway_url
        self._bearer_token = bearer_token
        self._token_provider = token_provider
        self._url_env = url_env
        self._fallback_url_env = fallback_url_env
        self._token_env = token_env

    def _target_url(self) -> str:
        raw = (
            self._gateway_url
            or os.environ.get(self._url_env, "")
            or os.environ.get(self._fallback_url_env, "")
        )
        resolved = _resolve_gateway_gemini_url(raw)
        if not resolved:
            raise BackendUnavailableError(
                f"Missing L1 AI Egress gateway URL ({self._url_env} or {self._fallback_url_env}).",
                agent_fix_hint=(
                    f"Set {self._url_env}=http://127.0.0.1:8082/api/v1/ai (Foundary L1 AI Egress) "
                    "or explicitly select OfficialAPINB3Provider for standalone deployments."
                ),
            )
        return resolved

    def _resolve_bearer_token(self) -> str:
        if self._token_provider is not None:
            return self._token_provider().strip()
        if self._bearer_token is not None:
            return self._bearer_token.strip()
        return (
            os.environ.get(self._token_env, "").strip()
            or os.environ.get("DERVGEN_PASSPORT_TOKEN", "").strip()
        )

    def send(self, payload: NB3SanitizedPayload) -> dict[str, Any]:
        target_url = self._target_url()
        envelope = {
            "api_version": payload.api_version,
            "model": payload.model,
            "client_business_id": payload.client_business_id,
            "request_body": payload.request_body,
        }
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Client-Business-Id": payload.client_business_id,
        }
        token = self._resolve_bearer_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"

        if not target_url.startswith(("http://", "https://")):
            raise ContractValidationError(
                f"Unsafe L1 AI Egress gateway URL scheme: {target_url!r} (only http/https permitted).",
                agent_fix_hint="Configure DERVGEN_AI_GATEWAY_URL with an http:// or https:// URL.",
            )
        req = urllib.request.Request(  # noqa: S310 -- scheme explicitly restricted to http/https above
            target_url,
            data=json.dumps(envelope).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        timeout_s = max(5.0, float(payload.timeout_ms) / 1000.0)
        try:
            with safe_urlopen(req, timeout=timeout_s, allow_loopback=True) as resp:
                raw_bytes = read_bounded_response(resp, max_bytes=64 * 1024 * 1024)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")[:512]
            except Exception:
                err_body = ""
            if exc.code in (429, 503):
                retry_after = _parse_retry_after_header(
                    exc.headers.get("Retry-After") if exc.headers else None
                )
                raise NB3RateLimitError(
                    f"L1 AI Egress returned HTTP {exc.code}: {err_body}",
                    retry_after_s=retry_after,
                ) from exc
            if exc.code in (400, 422):
                raise ContractValidationError(
                    f"L1 AI Egress rejected NB3 request with HTTP {exc.code}: {err_body}",
                    agent_fix_hint="Inspect NB3 request contract and anti-distillation compliance.",
                ) from exc
            raise BackendUnavailableError(
                f"L1 AI Egress request failed with HTTP {exc.code}: {err_body}",
                agent_fix_hint="Verify Foundary L1 AI Egress health and M2M token permissions.",
            ) from exc
        except urllib.error.URLError as exc:
            raise BackendUnavailableError(
                f"L1 AI Egress unreachable at {target_url}: {exc.reason}",
                agent_fix_hint="Verify Foundary (:8082) or forge-dev AI Gateway emulator is running.",
            ) from exc

        try:
            decoded: dict[str, Any] = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise BackendUnavailableError(
                "L1 AI Egress returned non-JSON response body.",
                agent_fix_hint="Verify /api/v1/ai/gemini/generate upstream JSON response.",
            ) from exc

        # Normalize flat emulator/gateway `outputs` shape into Interactions API `steps` shape.
        if "steps" not in decoded and isinstance(decoded.get("outputs"), list):
            decoded = {
                "id": decoded.get("id") or f"gw_{payload.client_business_id}",
                "steps": [{"type": "model_output", "content": decoded["outputs"]}],
            }
        return decoded


class GoogleGenAINanoBanana3Transport:
    """Lazy live transport backed by ``google-genai >= 3.8.0`` Interactions API."""

    def __init__(self, *, api_key_env: str = "GEMINI_API_KEY") -> None:
        self._api_key_env = api_key_env

    def send(self, payload: NB3SanitizedPayload) -> dict[str, Any]:
        api_key = os.environ.get(self._api_key_env, "").strip()
        if not api_key:
            raise BackendUnavailableError(
                f"Missing Paid-tier Gemini API key in environment variable '{self._api_key_env}'.",
                agent_fix_hint=f"Export {self._api_key_env} with a Paid-tier Gemini API key.",
            )
        try:
            from google import genai  # type: ignore[import-not-found,unused-ignore]
        except ImportError as exc:
            raise BackendUnavailableError(
                "google-genai SDK (>= 3.8.0) is not installed.",
                agent_fix_hint="Install with: pip install -U 'google-genai>=3.8.0'",
            ) from exc

        client = genai.Client(
            api_key=api_key,
            http_options={"api_version": payload.api_version, "timeout": payload.timeout_ms},
        )
        interaction = client.interactions.create(**payload.request_body)
        if hasattr(interaction, "model_dump"):
            dumped: dict[str, Any] = interaction.model_dump()
            return dumped
        return {"id": getattr(interaction, "id", None), "steps": getattr(interaction, "steps", [])}


class MockNanoBanana3Transport:
    """Deterministic offline transport for unit & negative-guard testing."""

    def __init__(
        self,
        *,
        response_images: Sequence[bytes] = (),
        svg_xml: str | None = None,
        transient_failures: Sequence[float | None] = (),
    ) -> None:
        self._images = list(response_images)
        self._svg_xml = svg_xml
        self._failures = list(transient_failures)
        self.received_payloads: list[NB3SanitizedPayload] = []

    def send(self, payload: NB3SanitizedPayload) -> dict[str, Any]:
        self.received_payloads.append(payload)
        if self._failures:
            retry_after = self._failures.pop(0)
            raise NB3RateLimitError("HTTP 429 Too Many Requests", retry_after_s=retry_after)
        content: list[dict[str, Any]] = []
        if self._svg_xml is not None:
            content.append(
                {
                    "type": "image",
                    "mime_type": "image/svg+xml",
                    "data": base64.b64encode(self._svg_xml.encode("utf-8")).decode("ascii"),
                }
            )
        for img_b in self._images:
            content.append(
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": base64.b64encode(img_b).decode("ascii"),
                }
            )
        return {
            "id": f"inter_{payload.client_business_id}",
            "steps": [{"type": "model_output", "content": content}],
        }


OfficialAPINB3Provider = GoogleGenAINanoBanana3Transport
MockNB3Provider = MockNanoBanana3Transport


def create_nb3_provider(
    mode: Literal["auto", "gateway", "official", "mock"] = "auto",
    *,
    gateway_url: str | None = None,
    bearer_token: str | None = None,
    token_provider: Callable[[], str] | None = None,
    api_key_env: str = "GEMINI_API_KEY",
    response_images: Sequence[bytes] = (),
    svg_xml: str | None = None,
    transient_failures: Sequence[float | None] = (),
) -> NanoBanana3Transport:
    """Construct the RFC 0155 dual-provider NB3 transport.

    - ``"gateway"``: routes through Foundary L1 AI Egress (``GatewayNB3Provider``).
    - ``"official"``: standalone official ``google-genai`` SDK (``OfficialAPINB3Provider``).
    - ``"mock"``: deterministic offline transport (``MockNB3Provider``).
    - ``"auto"`` (default): selects ``GatewayNB3Provider`` when ``DERVGEN_AI_GATEWAY_URL``
      or ``DERVGEN_GEMINI_ENDPOINT`` (or explicit ``gateway_url``) is configured; otherwise
      falls back to ``OfficialAPINB3Provider`` for standalone deployments.
    """
    if mode == "mock":
        return MockNB3Provider(
            response_images=response_images,
            svg_xml=svg_xml,
            transient_failures=transient_failures,
        )
    if mode == "gateway":
        return GatewayNB3Provider(
            gateway_url=gateway_url,
            bearer_token=bearer_token,
            token_provider=token_provider,
        )
    if mode == "official":
        return OfficialAPINB3Provider(api_key_env=api_key_env)
    if mode != "auto":
        raise ContractValidationError(
            f"Unsupported NB3 provider mode={mode!r} (expected 'auto', 'gateway', 'official', or 'mock').",
            agent_fix_hint="Pass mode in {'auto', 'gateway', 'official', 'mock'}.",
        )
    has_gateway = bool(
        (gateway_url and gateway_url.strip())
        or os.environ.get(NB3_GATEWAY_URL_ENV, "").strip()
        or os.environ.get(NB3_GEMINI_ENDPOINT_ENV, "").strip()
    )
    if has_gateway:
        return GatewayNB3Provider(
            gateway_url=gateway_url,
            bearer_token=bearer_token,
            token_provider=token_provider,
        )
    return OfficialAPINB3Provider(api_key_env=api_key_env)


def _extract_outputs_from_response(raw: Mapping[str, Any]) -> tuple[list[bytes], str | None]:
    images: list[bytes] = []
    svg_xml: str | None = None
    for step in raw.get("steps", ()):
        if not isinstance(step, Mapping) or step.get("type") != "model_output":
            continue
        for item in step.get("content", ()):
            if not isinstance(item, Mapping) or item.get("type") != "image":
                continue
            b64_data = item.get("data")
            if not isinstance(b64_data, str) or not b64_data:
                continue
            raw_bytes = base64.b64decode(b64_data)
            mime = str(item.get("mime_type") or "")
            if "svg" in mime.lower():
                svg_xml = raw_bytes.decode("utf-8", errors="replace")
            else:
                images.append(raw_bytes)
    return images, svg_xml


def _ensure_rgba_u8(pixels: np.ndarray) -> np.ndarray:
    """Promote an ``[H, W, 3]`` uint8 array to ``[H, W, 4]`` opaque RGBA, or pass through RGBA."""
    if pixels.shape[-1] == 4:
        return pixels.astype(np.uint8, copy=False)
    alpha = np.full((*pixels.shape[:2], 1), 255, dtype=np.uint8)
    return np.concatenate([pixels[..., :3].astype(np.uint8, copy=False), alpha], axis=-1)


def _compute_unmasked_drift_de00(
    base_pixels: np.ndarray,
    cand_pixels: np.ndarray,
    unmasked: np.ndarray,
) -> float:
    """Compute mean CIE LAB ΔE00 color drift over unmasked pixels."""
    if not np.any(unmasked):
        return 0.0
    base_rgb = base_pixels[..., :3].astype(np.float64) / 255.0
    cand_rgb = cand_pixels[..., :3].astype(np.float64) / 255.0
    de_map = ciede2000_delta_e(
        rgb_to_lab(base_rgb, is_linear=False),
        rgb_to_lab(cand_rgb, is_linear=False),
    )
    return round(float(np.mean(de_map[unmasked])), 6)


def _apply_hard_mask_visible_lock(
    base_png: bytes,
    mask_png: bytes,
    edited_png: bytes,
    *,
    enforce_lock: bool,
) -> tuple[bytes, float, float]:
    """Lock unmasked pixels to ``base_image`` (preserving RGBA) and report post-lock & pre-lock ΔE00."""
    with tempfile.TemporaryDirectory(prefix="synapse_nb3_lock_") as tmpdir:
        root = Path(tmpdir)
        base_p = root / "base.png"
        mask_p = root / "mask.png"
        edit_p = root / "edited.png"
        base_p.write_bytes(base_png)
        mask_p.write_bytes(mask_png)
        edit_p.write_bytes(edited_png)

        base_dec = decode_png_strict(base_p, enforce_min_resolution=False)
        mask_dec = decode_png_strict(mask_p, enforce_min_resolution=False, allow_grayscale=True)
        edit_dec = decode_png_strict(edit_p, enforce_min_resolution=False)

    if (edit_dec.width, edit_dec.height) != (base_dec.width, base_dec.height):
        raise ContractValidationError(
            f"NB3 hard_mask response {edit_dec.width}x{edit_dec.height} != "
            f"base_image {base_dec.width}x{base_dec.height}.",
            agent_fix_hint="Ensure hard_mask output resolution matches base_image dimensions.",
        )

    edit_bool = mask_dec.pixels[..., 0] > NB3_HARD_MASK_THRESHOLD
    unmasked = ~edit_bool

    pre_lock_drift_de00 = _compute_unmasked_drift_de00(base_dec.pixels, edit_dec.pixels, unmasked)

    if not enforce_lock:
        return edited_png, pre_lock_drift_de00, pre_lock_drift_de00

    if base_dec.pixels.shape[-1] == 4 or edit_dec.pixels.shape[-1] == 4:
        base_work = _ensure_rgba_u8(base_dec.pixels)
        edit_work = _ensure_rgba_u8(edit_dec.pixels)
    else:
        base_work = base_dec.pixels[..., :3].astype(np.uint8, copy=False)
        edit_work = edit_dec.pixels[..., :3].astype(np.uint8, copy=False)

    locked_pixels = np.where(edit_bool[..., None], edit_work, base_work).astype(np.uint8)
    post_lock_drift_de00 = _compute_unmasked_drift_de00(base_work, locked_pixels, unmasked)
    return encode_png_stdlib(locked_pixels), post_lock_drift_de00, pre_lock_drift_de00


class NanoBanana3Adapter:
    """Stateless, guardrailed commercial inference adapter for ``gemini-nano-banana-3``."""

    def __init__(
        self,
        *,
        transport: NanoBanana3Transport | None = None,
        max_retries: int = 3,
        base_backoff_s: float = 1.0,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._transport: NanoBanana3Transport = transport or create_nb3_provider("auto")
        self._max_retries = max(0, max_retries)
        self._base_backoff_s = max(0.0, base_backoff_s)
        self._sleep = sleep_fn
        self.backoff_delays_recorded: list[float] = []

    def invoke(self, spec: NB3RequestSpec) -> NB3ResponseArtifact:
        """Validate spec, invoke transport with Retry-After backoff, and stamp anti-distillation lock."""
        payload = build_nb3_interactions_payload(spec)
        raw_resp: dict[str, Any] | None = None
        attempts = 0

        for attempt in range(self._max_retries + 1):
            attempts = attempt + 1
            try:
                raw_resp = self._transport.send(payload)
                break
            except NB3RateLimitError as exc:
                if attempt >= self._max_retries:
                    raise
                delay = (
                    exc.retry_after_s
                    if exc.retry_after_s is not None and exc.retry_after_s >= 0.0
                    else self._base_backoff_s * (2.0**attempt)
                )
                self.backoff_delays_recorded.append(delay)
                self._sleep(delay)

        assert raw_resp is not None
        images, svg_xml = _extract_outputs_from_response(raw_resp)
        unmasked_drift: float | None = None
        pre_lock_drift: float | None = None
        locked_applied = False

        if spec.task_mode == "hard_mask" and images:
            base_ref = next(r for r in spec.references if r.reference_type == "base_image")
            mask_ref = next(r for r in spec.references if r.reference_type == "mask")
            locked_png, unmasked_drift, pre_lock_drift = _apply_hard_mask_visible_lock(
                base_ref.png_bytes,
                mask_ref.png_bytes,
                images[0],
                enforce_lock=spec.enforce_visible_pixel_lock,
            )
            images[0] = locked_png
            locked_applied = spec.enforce_visible_pixel_lock

        return NB3ResponseArtifact(
            images_png=images,
            svg_xml=svg_xml,
            interaction_id=str(raw_resp["id"]) if raw_resp.get("id") else None,
            api_version=payload.api_version,
            client_business_id=payload.client_business_id,
            provenance={
                "source": NB3_MODEL_ID,
                "execution_plane": "cloud_http",
                "gpu_slots_allocated": 0,
                "commercial_inference_allowed": True,
                "eval_allowed": True,
                "training_allowed": False,
                "anti_distillation_rule": "NEG-EV03/NEG-BP03",
            },
            unmasked_drift_delta_e00=unmasked_drift,
            pre_lock_unmasked_drift_delta_e00=pre_lock_drift,
            visible_locked_applied=locked_applied,
            attempts=attempts,
            stripped_banned_params=payload.stripped_banned_params,
        )


__all__ = [
    "NB3_BANNED_PARAMS",
    "NB3_DEFENSIVE_HARD_MASK_MAX_PX",
    "NB3_GATEWAY_TOKEN_ENV",
    "NB3_GATEWAY_URL_ENV",
    "NB3_GEMINI_ENDPOINT_ENV",
    "NB3_HARD_MASK_THRESHOLD",
    "NB3_MAX_REFERENCE_IMAGES",
    "NB3_MIN_2K_PX",
    "NB3_MIN_TIMEOUT_MS",
    "NB3_MODEL_ID",
    "NB3_VALID_RESOLUTIONS",
    "NB3_VALID_THINKING_LEVELS",
    "GatewayNB3Provider",
    "GoogleGenAINanoBanana3Transport",
    "MockNB3Provider",
    "MockNanoBanana3Transport",
    "NB3BackgroundMode",
    "NB3RateLimitError",
    "NB3ReferenceImage",
    "NB3ReferenceRole",
    "NB3RequestSpec",
    "NB3Resolution",
    "NB3ResponseArtifact",
    "NB3SanitizedPayload",
    "NB3TaskMode",
    "NB3ThinkingLevel",
    "NanoBanana3Adapter",
    "NanoBanana3Transport",
    "OfficialAPINB3Provider",
    "build_nb3_interactions_payload",
    "create_nb3_provider",
]
