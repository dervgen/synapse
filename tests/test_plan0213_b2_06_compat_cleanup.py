"""PLAN-0213 B2-06 regression & Fail-Closed tests for pre-release compat elimination.

Verifies:
1. Canonical ``aether_geo.kd_tree_closest_points`` fast-path in metrics/recon/icp/topology
   and zero remaining ``bvh_closest_points`` usages in production code.
2. Removal of ``LEGACY_EXTERNAL_ASSET_ALIASES`` and Fail-Closed rejection of legacy IDs.
3. Removal of ``DEPRECATED_FOUNDARY_SERVICE_NAMES`` and Fail-Closed rejection of retired services.
4. Convergence of ``InspectionReport`` / ``VisualJevCritic`` to canonical ``2.1.0`` with
   Fail-Closed rejection of legacy ``2.0.0``.
5. Removal of backward-compat re-exports/aliases (``HttpSegmentTransport``,
   ``synapse.bridge.hitl.evaluate_hitl_circuit_breaker``, M69 legacy corpus IDs).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import synapse.adapters as adapters_pkg
import synapse.adapters.cloud as adapters_cloud
import synapse.bench.registry as bench_registry
import synapse.bridge as bridge_pkg
import synapse.bridge.foundary_client as foundary_client_mod
import synapse.bridge.hitl as bridge_hitl
from pydantic import ValidationError
from synapse.bench.registry import AssetRegistry
from synapse.bridge.foundary_client import (
    CANONICAL_FOUNDARY_SERVICE_NAMES,
    FOUNDARY_SERVICE_NAMES,
    FoundaryRequest,
)
from synapse.errors import AssetNotFoundError
from synapse.inspect.jev_critic import MockJevTransport, QuadJevCritic, VisualJevCritic
from synapse.inspect.schemas import InspectionReport
from synapse.metrics import recon_fidelity, roundtrip
from synapse.recon.geometry import icp
from synapse.training.dataset_ingestion import (
    SCENARIO_EXTERNAL_ID_ALIASES,
    resolve_canonical_external_asset_id,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


class _MockKdTreeGeo:
    """Minimal aether_geo double exposing only canonical ``kd_tree_closest_points``."""

    def __init__(self) -> None:
        self.calls: int = 0

    def kd_tree_closest_points(
        self, target: np.ndarray, queries: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        self.calls += 1
        t = np.asarray(target, dtype=np.float64)
        q = np.asarray(queries, dtype=np.float64)
        diff = q[:, None, :] - t[None, :, :]
        d2 = np.sum(diff * diff, axis=-1)
        idx = np.argmin(d2, axis=1).astype(np.int64)
        dists = np.sqrt(d2[np.arange(len(q)), idx]).astype(np.float64)
        return idx, dists


def test_zero_bvh_closest_points_references_in_python_source() -> None:
    """No production module under python/ may reference removed aether_geo.bvh_closest_points."""
    offenders: list[str] = []
    for py_file in sorted((_REPO_ROOT / "python").rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        if "bvh_closest_points" in text:
            offenders.append(str(py_file.relative_to(_REPO_ROOT)))
    assert offenders == [], f"Stale bvh_closest_points references found: {offenders}"


def test_kd_tree_closest_points_canonical_fast_path_in_metrics_and_icp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """recon_fidelity, roundtrip, and icp exercise canonical aether_geo.kd_tree_closest_points."""
    mock_geo = _MockKdTreeGeo()
    src = np.array([[0.1, 0.0, 0.0], [1.9, 0.0, 0.0]], dtype=np.float64)
    tgt = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)

    monkeypatch.setattr(recon_fidelity, "get_aether_geo", lambda: mock_geo)
    idx, dists = recon_fidelity._nearest_indices_and_distances(src, tgt)
    assert list(idx) == [0, 1]
    assert np.allclose(dists, [0.1, 0.1], atol=1e-9)
    assert mock_geo.calls == 1

    import synapse.bridge.aether_bridge as aether_bridge

    monkeypatch.setattr(aether_bridge, "get_aether_geo", lambda: mock_geo)
    rt_dists = roundtrip._nearest_neighbor_distances(src, tgt)
    assert np.allclose(rt_dists, [0.1, 0.1], atol=1e-9)
    assert mock_geo.calls == 2

    # ICP uses kd_tree_closest_points when point counts differ
    src_cloud = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tgt_cloud = np.vstack([src_cloud + np.array([0.05, 0.0, 0.0]), np.array([[5.0, 5.0, 5.0]])])
    calls_before = mock_geo.calls
    mat = icp.refine_pose_6dof(src_cloud, tgt_cloud, max_iterations=2)
    assert mat.shape == (4, 4)
    assert mock_geo.calls > calls_before


def test_legacy_external_asset_aliases_removed_and_fail_closed() -> None:
    """LEGACY_EXTERNAL_ASSET_ALIASES is deleted and legacy IDs are rejected Fail-Closed."""
    assert not hasattr(bench_registry, "LEGACY_EXTERNAL_ASSET_ALIASES")
    reg = AssetRegistry()
    for legacy_id in ("gso_shoe", "gso_camera", "objaverse_chair"):
        with pytest.raises(KeyError):
            reg.get(legacy_id)
        with pytest.raises(AssetNotFoundError):
            reg.resolve(legacy_id, strict_external=True)


def test_deprecated_foundary_service_names_removed_and_fail_closed() -> None:
    """DEPRECATED_FOUNDARY_SERVICE_NAMES is deleted and retired services fail Pydantic validation."""
    assert not hasattr(foundary_client_mod, "DEPRECATED_FOUNDARY_SERVICE_NAMES")
    assert FOUNDARY_SERVICE_NAMES == CANONICAL_FOUNDARY_SERVICE_NAMES
    for retired in (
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
    ):
        assert retired not in FOUNDARY_SERVICE_NAMES
        with pytest.raises(ValidationError):
            FoundaryRequest(service=retired)  # type: ignore[arg-type]


def test_inspection_report_rejects_legacy_v200_and_emits_v210() -> None:
    """InspectionReport and critics enforce canonical schema_version='2.1.0' (reject '2.0.0')."""
    base_payload: dict[str, Any] = {
        "schema_version": "2.0.0",
        "asset_id": "asset-legacy",
        "asset_name": "Legacy",
        "inspection_timestamp": "2026-12-12T00:00:00Z",
        "overall_quality_score": 0.9,
    }
    with pytest.raises(ValidationError):
        InspectionReport.model_validate(base_payload)

    base_rep = VisualJevCritic(MockJevTransport()).evaluate("a1", "Mesh1", ["v0.png"])
    quad_rep = QuadJevCritic(MockJevTransport()).evaluate("a2", "Mesh2", ["v0.png"])
    assert base_rep.schema_version == "2.1.0"
    assert quad_rep.schema_version == "2.1.0"


def test_removed_compat_aliases_and_reexports_are_absent() -> None:
    """Removed compat aliases (HttpSegmentTransport, bridge.hitl re-export, M69 IDs) stay gone."""
    assert not hasattr(adapters_cloud, "HttpSegmentTransport")
    assert not hasattr(adapters_pkg, "HttpSegmentTransport")
    assert "evaluate_hitl_circuit_breaker" not in bridge_hitl.__all__
    assert not hasattr(bridge_pkg, "evaluate_hitl_circuit_breaker")
    for legacy_m69_id in (
        "abo_armchair_frame",
        "abo_table_lamp",
        "omni_sculpted_vase",
        "omni_apple_scan",
        "thingi_mechanical_gear",
        "thingi_bracket_mount",
    ):
        assert legacy_m69_id not in SCENARIO_EXTERNAL_ID_ALIASES
        assert resolve_canonical_external_asset_id(legacy_m69_id) == legacy_m69_id
