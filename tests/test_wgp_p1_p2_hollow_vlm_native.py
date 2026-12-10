# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""P1/P2 tests: hollow vessel cavity, C-handle loop, Gemini VLM backend & native worker routing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bridge.aether_geo_worker_client import FMeshData
from synapse.errors import BackendUnavailableError, NotImplementedStageError
from synapse.recon.wgp_geo import (
    BooleanOp,
    GeoPart,
    HollowCavitySpec,
    ModifierOp,
    PrimOp,
    QuadLoftOp,
    RevolveOp,
    WgpGeoBlueprint,
    WgpGeoCompiler,
    decompose_views_to_wgp_geo,
    format_wgp_geo_dsl,
)
from synapse.recon.wgp_geo.vlm_backend import GeminiVlmWgpBackend


def _make_mug_ortho_masks(res: int = 128) -> dict[str, np.ndarray]:
    """Synthetic mug silhouette: symmetric body + C-handle on right."""
    yy, xx = np.mgrid[0:res, 0:res]
    front = np.zeros((res, res), dtype=bool)
    front[20:108, 22:78] = True
    # Protruding ear handle on right (x in 76..106, y in 34..92)
    cy, cx = 63.0, 76.0
    dist = np.sqrt(((yy - cy) / 26.0) ** 2 + ((xx - cx) / 26.0) ** 2)
    front[(dist <= 1.0) & (xx >= 76)] = True

    top = np.zeros((res, res), dtype=bool)
    td = np.sqrt((yy - 64.0) ** 2 + (xx - 50.0) ** 2)
    top[td <= 28.0] = True
    top[58:70, 76:104] = True

    right = np.zeros((res, res), dtype=bool)
    right[20:108, 36:92] = True
    return {"front": front, "top": top, "right": right}


def test_hollow_cavity_and_hollow_c_handle_decomposition() -> None:
    masks = _make_mug_ortho_masks(128)
    cavity = HollowCavitySpec(floor_y_frac=0.14, wall_thickness_m=0.006, cavity_slice_count=12)
    res = decompose_views_to_wgp_geo(
        blueprint_id="mug_hollow_c_test",
        category="prop.vessel",
        metric_bbox_m=(0.12, 0.10, 0.09),
        ortho_masks=masks,
        max_rounds=1,
        hollow_cavity=cavity,
    )
    assert len(res.blueprint.parts) == 2
    body_op = res.blueprint.parts[0].operator
    handle_op = res.blueprint.parts[1].operator
    assert isinstance(body_op, RevolveOp)
    assert body_op.min_wall_mm >= 3.0
    # Hollow revolve profile starts at bottom pole (0, 0) and ends at inner floor pole (0, y_floor > 0)
    assert body_op.profile_rz[0][0] == 0.0
    assert body_op.profile_rz[-1][0] == 0.0
    assert body_op.profile_rz[-1][1] > 0.005

    assert isinstance(handle_op, QuadLoftOp)
    # C-handle spine bows outward in middle and embeds inward at both ends
    xs = [pt[0] for pt in handle_op.spine_3d]
    assert max(xs) > xs[0] + 0.015
    assert max(xs) > xs[-1] + 0.015
    # Tube cross-section is slim (~5-9 mm radius), NOT a solid slab
    assert all(r[0] <= 0.010 for r in handle_op.radii_profile_m)
    assert res.compiled.all_manifold


def test_gemini_vlm_backend_multimodal_interactions_and_strict_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_calls: list[dict[str, Any]] = []

    class _FakeResp:
        def __init__(self, text: str) -> None:
            self.output_text = text

    class _FakeInteractions:
        def create(self, **kwargs: Any) -> _FakeResp:
            captured_calls.append(kwargs)
            bp = WgpGeoBlueprint(
                blueprint_id="vlm_box",
                category="prop.test",
                metric_bbox_m=(0.10, 0.10, 0.10),
                parts=[
                    GeoPart(
                        part_id="box_core",
                        operator=PrimOp(kind="box", size_m=(0.08, 0.08, 0.08)),
                    )
                ],
            )
            return _FakeResp("```wgp\n" + format_wgp_geo_dsl(bp) + "\n```")

    class _FakeClient:
        interactions = _FakeInteractions()

    masks = {"front": np.ones((32, 32), dtype=bool)}
    vlm = GeminiVlmWgpBackend(model="gemini-4-hydrogen", client=_FakeClient())
    bp = vlm.propose_blueprint(
        blueprint_id="vlm_box",
        category="prop.test",
        metric_bbox_m=(0.10, 0.10, 0.10),
        ortho_masks=masks,
    )
    assert bp.blueprint_id == "vlm_box"
    assert not vlm.fallback_used
    assert len(captured_calls) == 1
    assert captured_calls[0]["model"] == "gemini-4-hydrogen"
    assert captured_calls[0]["store"] is False
    img_blocks = [b for b in captured_calls[0]["input"] if b.get("type") == "image"]
    assert len(img_blocks) == 1 and img_blocks[0]["mime_type"] == "image/png"

    # Strict mode fails closed (exit 30) when GEMINI_API_KEY is absent
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    strict_vlm = GeminiVlmWgpBackend(strict=True)
    with pytest.raises(BackendUnavailableError):
        strict_vlm.propose_blueprint(
            blueprint_id="vlm_box",
            category="prop.test",
            metric_bbox_m=(0.10, 0.10, 0.10),
            ortho_masks=masks,
        )

    # Non-strict mode gracefully falls back and records telemetry
    soft_vlm = GeminiVlmWgpBackend(strict=False)
    fallback_bp = soft_vlm.propose_blueprint(
        blueprint_id="vlm_box",
        category="prop.test",
        metric_bbox_m=(0.10, 0.10, 0.10),
        ortho_masks=masks,
    )
    assert fallback_bp.blueprint_id == "vlm_box"
    assert soft_vlm.fallback_used is True


def test_wgp_compiler_native_worker_routing_and_strict_native_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    bp = WgpGeoBlueprint(
        blueprint_id="native_route_test",
        category="prop.mechanical",
        metric_bbox_m=(0.12, 0.12, 0.12),
        parts=[
            GeoPart(
                part_id="rev_part",
                operator=RevolveOp(
                    profile_rz=[(0.0, 0.0), (0.04, 0.0), (0.04, 0.08), (0.0, 0.08)],
                    radial_segments=16,
                ),
            ),
            GeoPart(
                part_id="bevel_part",
                operator=ModifierOp(
                    kind="bevel",
                    bevel_width_mm=1.5,
                    bevel_angle_deg=35.0,
                    child=PrimOp(kind="box", size_m=(0.04, 0.04, 0.04)),
                ),
            ),
            GeoPart(
                part_id="bool_part",
                operator=BooleanOp(
                    mode="union",
                    left=PrimOp(kind="box", size_m=(0.04, 0.04, 0.04)),
                    right=PrimOp(kind="box", size_m=(0.03, 0.06, 0.03)),
                ),
            ),
        ],
    )

    # 1. strict_native=True fails closed (exit 50) when worker binary does not exist
    missing_bin = tmp_path / "nonexistent_worker"
    monkeypatch.delenv("AETHER_GEO_WORKER_BIN", raising=False)
    monkeypatch.delenv("AETHER_ROOT", raising=False)
    with pytest.raises(NotImplementedStageError):
        WgpGeoCompiler(
            prefer_native_worker=True,
            strict_native=True,
            worker_bin=missing_bin,
        ).compile(bp)

    # 2. When worker client is available, profile_sweep / bevel_creases / boolean route natively
    cube_v = np.array(
        [
            [-0.02, -0.02, -0.02],
            [0.02, -0.02, -0.02],
            [0.02, 0.02, -0.02],
            [-0.02, 0.02, -0.02],
            [-0.02, -0.02, 0.02],
            [0.02, -0.02, 0.02],
            [0.02, 0.02, 0.02],
            [-0.02, 0.02, 0.02],
        ],
        dtype=np.float32,
    )
    cube_f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )

    class _FakeWorkerClient:
        def resolve_binary(self) -> Path:
            return Path("/fake/aether_geo_worker")

        def profile_sweep(self, **_kwargs: Any) -> FMeshData:
            return FMeshData(vertices=cube_v, faces=cube_f)

        def bevel_creases(self, *_args: Any, **_kwargs: Any) -> FMeshData:
            return FMeshData(vertices=cube_v * 0.98, faces=cube_f)

        def boolean(self, *_args: Any, **_kwargs: Any) -> FMeshData:
            return FMeshData(vertices=cube_v, faces=cube_f)

    compiler = WgpGeoCompiler(prefer_native_worker=True, strict_native=True)
    monkeypatch.setattr(compiler, "_resolve_worker_client", lambda: _FakeWorkerClient())
    compiled = compiler.compile(bp)
    assert compiled.execution_backend == "aether_geo_worker"
    assert "revolve:aether_geo_worker" in compiled.native_ops_used
    assert "bevel:aether_geo_worker" in compiled.native_ops_used
    assert "boolean_union:aether_geo_worker" in compiled.native_ops_used
