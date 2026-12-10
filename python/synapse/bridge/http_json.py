# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical SSRF-safe JSON HTTP client & unified Google GenAI credential layer (Tier-0/1 SSOT)."""

from __future__ import annotations

import json
import os
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from synapse.bridge import http_security
from synapse.errors import BackendUnavailableError, ContractValidationError

__all__ = [
    "DEFAULT_GEMINI_API_KEY_ENV_ORDER",
    "GeminiCredential",
    "http_json_request",
    "resolve_gemini_api_key",
]

DEFAULT_GEMINI_API_KEY_ENV_ORDER: tuple[str, ...] = (
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "DERVGEN_GEMINI_API_KEY",
)


@dataclass(frozen=True)
class GeminiCredential:
    """Resolved Gemini / Google GenAI API key with secret-masked ``repr()``."""

    api_key: str = field(repr=False)
    source_env: str = ""

    @property
    def is_present(self) -> bool:
        return bool(self.api_key)

    def masked(self) -> str:
        if not self.api_key:
            return "<unset>"
        if len(self.api_key) <= 8:
            return "***"
        return f"{self.api_key[:4]}...{self.api_key[-4:]}"


def resolve_gemini_api_key(
    explicit_key: str | None = None,
    *,
    env_order: Sequence[str] = DEFAULT_GEMINI_API_KEY_ENV_ORDER,
    environ: Mapping[str, str] | None = None,
) -> GeminiCredential:
    """Resolve a Gemini API key from *explicit_key* or ordered environment variables."""
    if explicit_key is not None and explicit_key.strip():
        return GeminiCredential(api_key=explicit_key.strip(), source_env="explicit")
    env_map = os.environ if environ is None else environ
    for name in env_order:
        val = env_map.get(name, "").strip()
        if val:
            return GeminiCredential(api_key=val, source_env=name)
    return GeminiCredential(api_key="", source_env="")


def http_json_request(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    method: str | None = None,
    headers: Mapping[str, str] | None = None,
    bearer_token: str | None = None,
    timeout_sec: float = 30.0,
    max_response_bytes: int = 16 * 1024 * 1024,
    allow_loopback: bool = True,
) -> dict[str, Any]:
    """Perform a pinned-IP SSRF-safe JSON HTTP request with bounded response reading."""
    req_headers: dict[str, str] = {"Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    if bearer_token:
        req_headers["Authorization"] = f"Bearer {bearer_token}"

    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")

    req_method = method or ("POST" if body_bytes is not None else "GET")
    req = urllib.request.Request(  # noqa: S310
        url,
        data=body_bytes,
        headers=req_headers,
        method=req_method,
    )
    try:
        with http_security.safe_urlopen(
            req,
            timeout=timeout_sec,
            allow_loopback=allow_loopback,
        ) as resp:
            try:
                raw = resp.read(max_response_bytes + 1)
            except TypeError:
                raw = resp.read()
    except ContractValidationError:
        raise
    except Exception as exc:
        raise BackendUnavailableError(
            f"HTTP JSON request failed for {url}: {exc}",
            agent_fix_hint="Verify service connectivity, credentials, and timeout settings.",
        ) from exc

    if len(raw) > max_response_bytes:
        raise ContractValidationError(
            f"HTTP JSON response from {url} exceeded {max_response_bytes} bytes.",
            agent_fix_hint="Reduce response payload size or increase max_response_bytes.",
        )
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        raise ContractValidationError(
            f"Invalid JSON response from {url}: {exc}",
            agent_fix_hint="Check that the remote endpoint returns valid UTF-8 JSON.",
        ) from exc
    if not isinstance(parsed, dict):
        raise ContractValidationError(
            f"Expected JSON object response from {url}, got {type(parsed).__name__}.",
            agent_fix_hint="Verify the remote API contract returns a JSON object.",
        )
    return parsed
