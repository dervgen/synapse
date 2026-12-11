# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Shared HTTP mock, local-request, WGP blueprint, and verifier helpers for Synapse tests."""

from __future__ import annotations

import importlib.util
import io
import sys
import urllib.error
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Any

from synapse.recon.wgp_geo import WgpGeoBlueprint

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


class FakeHttpResponse:
    """In-memory context-managed HTTP response stub for transport unit tests."""

    def __init__(self, body: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def __enter__(self) -> FakeHttpResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 5.0,
) -> tuple[int, dict[str, str], bytes]:
    """Send an HTTP request to a local test server and return ``(status, headers, body)``."""
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), {k.lower(): v for k, v in exc.headers.items()}, exc.read()


def make_minimal_wgp_blueprint(
    blueprint_id: str = "safe_cube_01",
    *,
    provenance: dict[str, object] | None = None,
) -> WgpGeoBlueprint:
    """Construct a minimal valid :class:`WgpGeoBlueprint` for regression & negative tests."""
    payload: dict[str, object] = {
        "wgp_version": "2.0.0",
        "schema_version": "wgp_geo_blueprint.v1",
        "blueprint_id": blueprint_id,
        "category": "test.prim",
        "metric_bbox_m": [0.2, 0.2, 0.2],
        "params": [
            {"name": "s", "default_value": 1.0, "min_value": 0.5, "max_value": 1.5},
        ],
        "parts": [
            {
                "part_id": "body",
                "operator": {
                    "op": "prim",
                    "kind": "box",
                    "size_m": [0.1, 0.1, 0.1],
                },
            }
        ],
    }
    if provenance is not None:
        payload["provenance"] = provenance
    return WgpGeoBlueprint.model_validate(payload)


def load_cross_repo_verifier(module_name: str = "_synapse_verify_cross_repo") -> ModuleType:
    """Load ``scripts/verify_cross_repo_contracts.py`` dynamically for contract tests."""
    script_path = REPO_ROOT / "scripts" / "verify_cross_repo_contracts.py"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod
