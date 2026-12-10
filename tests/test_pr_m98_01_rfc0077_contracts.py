# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""NEG-M98-01 regression tests: SYN-RFC-0077 3-repo wire alignment (synapse <-> aether <-> forgekit)."""

from __future__ import annotations

from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError
from synapse.recon.blueprint.schema import (
    AssemblyBlueprintV1,
    AssemblyConnectionSpec,
    AssemblyPartRef,
    BlueprintGrowthEngine,
    BlueprintPartManifestV1,
    InterfaceSocketSpec,
    TopologyGuideBundleV1,
    TopologyGuideCurve3D,
)


def test_neg_m98_01_guides_schema_version_locked_to_blueprint_guides_v1() -> None:
    """Reject legacy 'topology_guide_bundle.v1' and enforce canonical 'blueprint_guides.v1'."""
    bundle = TopologyGuideBundleV1(part_id="torso")
    assert bundle.schema_version == "blueprint_guides.v1"

    with pytest.raises(ValidationError):
        TopologyGuideBundleV1.model_validate(
            {"schema_version": "topology_guide_bundle.v1", "part_id": "torso", "curves": []}
        )


def test_neg_m98_01_growth_engine_5_enum_and_defaults_match_aether_forgekit() -> None:
    """Align BlueprintGrowthEngine (5 members), ring_vertex_count=24, domain_category='generic_rigid'."""
    assert get_args(BlueprintGrowthEngine) == (
        "slice_sdf_512",
        "slice_triplanar_512",
        "quad_loft",
        "hair_groom_pack",
        "mirror_clone",
    )
    with pytest.raises(ValidationError):
        BlueprintPartManifestV1.model_validate(
            {"part_id": "p", "growth_engine": "multi_part_assembly"}
        )

    sock = InterfaceSocketSpec(socket_name="socket_wrist")
    assert sock.ring_vertex_count == 24
    conn = AssemblyConnectionSpec(
        connector_id="c1",
        parent_part_id="torso",
        parent_socket="socket_shoulder_l",
        child_part_id="arm_l",
        child_socket="socket_arm_top_l",
    )
    assert conn.ring_vertex_count == 24
    part_ref = AssemblyPartRef(part_id="p1", manifest_relpath="p1/part_manifest.v1.json")
    assert part_ref.domain_category == "generic_rigid"


def test_neg_m98_01_duplicate_connector_id_and_flat_training_allowed_rejected() -> None:
    """Reject duplicate connector_id and flat training_allowed=True (NEG-BP03)."""
    p1 = AssemblyPartRef(part_id="torso", manifest_relpath="torso/part_manifest.v1.json")
    p2 = AssemblyPartRef(part_id="arm_l", manifest_relpath="arm_l/part_manifest.v1.json")
    c1 = AssemblyConnectionSpec(
        connector_id="dup_conn",
        parent_part_id="torso",
        parent_socket="socket_shoulder_l",
        child_part_id="arm_l",
        child_socket="socket_arm_top_l",
    )
    c2 = AssemblyConnectionSpec(
        connector_id="dup_conn",
        parent_part_id="torso",
        parent_socket="socket_neck",
        child_part_id="arm_l",
        child_socket="socket_wrist_l",
    )
    with pytest.raises(ValidationError, match="Duplicate connector_id"):
        AssemblyBlueprintV1(assembly_id="a1", parts=[p1, p2], connections=[c1, c2])

    with pytest.raises(ValidationError, match="NEG-BP03"):
        AssemblyBlueprintV1(assembly_id="a2", training_allowed=True, parts=[p1])

    with pytest.raises(ValidationError, match="NEG-BP03"):
        BlueprintPartManifestV1(part_id="p_bad", training_allowed=True)


def test_neg_m98_01_curve_closed_and_is_closed_parity() -> None:
    """Accept both 'closed' and 'is_closed' on TopologyGuideCurve3D."""
    c_from_is_closed = TopologyGuideCurve3D.model_validate(
        {
            "curve_id": "c1",
            "channel": "sharp_crease",
            "source_view_id": "front",
            "points_xyz": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            "is_closed": True,
        }
    )
    assert c_from_is_closed.closed is True
    assert c_from_is_closed.is_closed is True


def test_neg_m98_01_cross_repo_contract_verifier_passes_when_siblings_present() -> None:
    """Run scripts/verify_cross_repo_contracts.py live against sibling aether & forgekit if present."""
    import importlib.util
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "verify_cross_repo_contracts.py"
    spec = importlib.util.spec_from_file_location("_verify_cross_repo_m98_01", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_verify_cross_repo_m98_01"] = mod
    spec.loader.exec_module(mod)

    siblings = mod._default_siblings_root()
    has_siblings = (siblings / "aether").is_dir() and (siblings / "forgekit").is_dir()
    code, report = mod.run_verification(siblings_root=siblings, require_siblings=has_siblings)
    assert code == 0, f"Cross-repo contract verification failed: {report}"
    chk = next(c for c in report["checks"] if c["check_id"] == "rfc0077_blueprint_3repo")
    if has_siblings:
        assert chk["status"] == "passed"
