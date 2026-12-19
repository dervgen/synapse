# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Contract types and transport providers for Google Nano Banana 3 (``gemini-nano-banana-3``)."""

from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from synapse.bridge.http_security import read_bounded_response, safe_urlopen
from synapse.errors import BackendUnavailableError, ContractValidationError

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
