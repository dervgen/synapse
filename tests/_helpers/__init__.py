# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Shared Synapse test helpers (PR-M99-05 / PLAN-0226 PR-226-07)."""

from __future__ import annotations

from tests._helpers.cli_and_mesh import (
    capture_synapse_cli,
    make_minimal_png_bytes,
    make_test_camera,
    make_test_fgpp_sequence,
    make_unit_cube_mesh,
)
from tests._helpers.serving_and_contracts import (
    REPO_ROOT,
    FakeHttpResponse,
    http_request,
    load_cross_repo_verifier,
    make_minimal_wgp_blueprint,
)

__all__ = [
    "REPO_ROOT",
    "FakeHttpResponse",
    "capture_synapse_cli",
    "http_request",
    "load_cross_repo_verifier",
    "make_minimal_png_bytes",
    "make_minimal_wgp_blueprint",
    "make_test_camera",
    "make_test_fgpp_sequence",
    "make_unit_cube_mesh",
]
