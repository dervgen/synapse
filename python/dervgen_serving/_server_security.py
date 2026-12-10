# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Server-side security, commercial-policy registry, CORS, and bind-auth guards for dervgen_serving."""

from __future__ import annotations

import os
import urllib.parse
from typing import Any

from dervgen_serving._adapters.base import BaseServingAdapter

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "::1", "localhost"})
_DEFAULT_CORS_LOOPBACK_PORTS: frozenset[int] = frozenset(
    {80, 443, 3000, 4173, 5173, 5174, 8000, 8080, 8081, 8888}
)
_DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://127.0.0.1",
    "http://localhost",
    "app://dervgen",
)


def _validate_adapter_commercial_policy(service_name: str, adapter: Any) -> None:
    """Enforce that a serving adapter declares ``commercial_allowed: bool`` and a policy hook."""
    if not hasattr(adapter, "commercial_allowed"):
        raise RuntimeError(
            f"ERR_ADAPTER_COMMERCIAL_POLICY_MISSING: serving adapter '{service_name}' "
            f"({type(adapter).__name__}) must explicitly declare 'commercial_allowed: bool'."
        )
    declared = adapter.commercial_allowed
    if not isinstance(declared, bool):
        raise TypeError(
            f"ERR_ADAPTER_COMMERCIAL_POLICY_INVALID: serving adapter '{service_name}' "
            f"({type(adapter).__name__}) must declare 'commercial_allowed' as bool, "
            f"got {type(declared).__name__} ({declared!r})."
        )
    effective_commercial = declared
    prof = getattr(adapter, "profile", None)
    if prof is not None:
        if not hasattr(prof, "commercial_allowed") or not isinstance(prof.commercial_allowed, bool):
            raise TypeError(
                f"ERR_ADAPTER_COMMERCIAL_POLICY_INVALID: serving adapter '{service_name}' "
                f"profile ({type(prof).__name__}) must declare 'commercial_allowed: bool'."
            )
        effective_commercial = bool(declared and prof.commercial_allowed)
        if declared != effective_commercial:
            adapter.commercial_allowed = effective_commercial
    if not effective_commercial and not bool(
        getattr(adapter, "enforce_commercial_firewall", False)
    ):
        raise RuntimeError(
            f"ERR_ADAPTER_COMMERCIAL_FIREWALL_DISABLED: non-commercial serving adapter "
            f"'{service_name}' ({type(adapter).__name__}) MUST set enforce_commercial_firewall=True."
        )
    policy_fn = getattr(adapter, "assert_commercial_policy", None)
    if not callable(policy_fn):
        raise RuntimeError(
            f"ERR_ADAPTER_COMMERCIAL_POLICY_MISSING: serving adapter '{service_name}' "
            f"({type(adapter).__name__}) must provide a callable 'assert_commercial_policy(params)'."
        )


class _ValidatedAdapterRegistry(dict[str, BaseServingAdapter]):
    """Dictionary of serving adapters enforcing commercial-policy invariants on all mutations."""

    def __init__(self, initial: dict[str, BaseServingAdapter] | None = None) -> None:
        super().__init__()
        if initial is not None:
            for key, value in initial.items():
                self[key] = value

    def __setitem__(self, key: str, value: BaseServingAdapter) -> None:
        _validate_adapter_commercial_policy(key, value)
        super().__setitem__(key, value)

    def update(self, *args: Any, **kwargs: Any) -> None:
        incoming: dict[str, BaseServingAdapter] = dict(*args, **kwargs)
        for key, value in incoming.items():
            self[key] = value

    def setdefault(self, key: str, default: Any = None) -> Any:
        if key in self:
            return self[key]
        if default is None:
            raise RuntimeError(
                f"ERR_ADAPTER_COMMERCIAL_POLICY_MISSING: serving adapter '{key}' cannot be None."
            )
        self[key] = default
        return default

    def __ior__(self, other: Any) -> _ValidatedAdapterRegistry:  # type: ignore[override,misc]
        self.update(other)
        return self


def _resolve_cors_allowed_origins(
    explicit: tuple[str, ...] | None = None,
) -> tuple[str, ...]:
    if explicit is not None:
        return tuple(o.strip() for o in explicit if o.strip() and o.strip() != "*")
    raw = os.environ.get("DERVGEN_SERVING_CORS_ORIGINS", "").strip()
    if not raw:
        return _DEFAULT_CORS_ORIGINS
    return tuple(item.strip() for item in raw.split(",") if item.strip() and item.strip() != "*")


def _allowed_loopback_cors_ports() -> frozenset[int]:
    raw = os.environ.get("DERVGEN_SERVING_CORS_LOOPBACK_PORTS", "").strip()
    if not raw:
        return _DEFAULT_CORS_LOOPBACK_PORTS
    ports: set[int] = set(_DEFAULT_CORS_LOOPBACK_PORTS)
    for tok in raw.split(","):
        tok = tok.strip()
        if tok.isdigit():
            ports.add(int(tok))
    return frozenset(ports)


def _is_cors_origin_allowed(origin: str, allowed_origins: tuple[str, ...]) -> bool:
    cleaned = origin.strip()
    if not cleaned or cleaned == "*" or cleaned == "null":
        return False
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https", "app") or not parsed.hostname:
        return False
    if parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
        return False
    if cleaned in allowed_origins:
        return True
    host = parsed.hostname.lower()
    if host not in ("127.0.0.1", "localhost"):
        return False
    base_origin = f"{scheme}://{host}"
    if base_origin not in allowed_origins:
        return False
    if parsed.port is None:
        return True
    return parsed.port in _allowed_loopback_cors_ports()


def _assert_non_loopback_auth(
    host: str,
    auth_token: str,
    *,
    allow_unauthenticated_non_loopback: bool = False,
) -> None:
    bind_host = str(host).strip().lower()
    allow_unauth_env = os.environ.get("DERVGEN_SERVING_ALLOW_UNAUTHENTICATED", "").strip() == "1"
    if (
        bind_host not in _LOOPBACK_HOSTS
        and not auth_token
        and not (allow_unauthenticated_non_loopback or allow_unauth_env)
    ):
        raise RuntimeError(
            f"ERR_UNAUTHENTICATED_NON_LOOPBACK_BIND: Refusing to bind dervgen_serving to "
            f"non-loopback host '{host}' without DERVGEN_SERVING_AUTH_TOKEN. "
            "Set DERVGEN_SERVING_AUTH_TOKEN or pass auth_token=..., or bind to 127.0.0.1."
        )
