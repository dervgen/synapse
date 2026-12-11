# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0215 PR-215-05 wire_guard contract alignment tests against aether@0.18.3 (RFC 0131 & 0132)."""

from __future__ import annotations

from typing import get_args

from synapse.recon.domains.micro_groom import GroomAnatomicalType
from synapse.recon.domains.micro_groom_compliance import (
    DEFAULT_COMPLIANCE_SCOPE,
    VALID_COMPLIANCE_SCOPES,
    ModestyBaseLayerGuard,
    is_valid_compliance_scope,
)
from synapse.recon.skin_detail.extremity_contracts import (
    DEFAULT_COMPRESS_STRAIN_SCALE,
    EXTREMITY_SKIN_BANK_IR_VERSION,
    FOOT_ANKLE_EXTREMITY_REGIONS,
    FULL_HAND_FINGER_JOINT_REGIONS,
    MAX_HIGH_ELASTIC_COMPRESS_STRAIN_SCALE,
    SPECIALIZED_THIN_FOLD_REGIONS,
    ExtremitySkinRegion,
)


def test_aether_0183_skin_wrinkle_region_wire_alignment() -> None:
    """All RFC 0131 SkinWrinkleRegion v2 wire tokens must exist in ExtremitySkinRegion."""
    regions = set(get_args(ExtremitySkinRegion))
    expected_subset = {
        # Facial 12-zone additions (4..8)
        "face_glabella",
        "face_bunny_lines",
        "face_marionette",
        "face_perioral_radial",
        "face_tear_trough",
        # Five-finger joints + nail cuticle (30..42)
        "hand_thumb_cmc",
        "hand_thumb_mcp",
        "hand_thumb_ip",
        "hand_middle_mcp",
        "hand_middle_pip",
        "hand_middle_dip",
        "hand_ring_mcp",
        "hand_ring_pip",
        "hand_ring_dip",
        "hand_pinky_mcp",
        "hand_pinky_pip",
        "hand_pinky_dip",
        "hand_nail_cuticle",
        # Foot/toe/sole/ankle (50..57)
        "ankle_anterior_crease",
        "ankle_achilles_fold",
        "ankle_malleolus_stretch",
        "foot_dorsum_tendon",
        "foot_toe_mtp",
        "foot_toe_ip",
        "foot_plantar_arch",
        "foot_heel_callus",
        # Specialized thin-fold & mucocutaneous junction (60..62)
        "areolar_nodular",
        "high_elastic_thin_fold",
        "mucosal_cutaneous_junction",
    }
    assert expected_subset.issubset(regions)
    expected_specialized = {
        "areolar_nodular",
        "high_elastic_thin_fold",
        "mucosal_cutaneous_junction",
    }
    assert expected_specialized == SPECIALIZED_THIN_FOLD_REGIONS
    assert EXTREMITY_SKIN_BANK_IR_VERSION == 2
    assert DEFAULT_COMPRESS_STRAIN_SCALE == 0.18
    assert MAX_HIGH_ELASTIC_COMPRESS_STRAIN_SCALE == 0.60
    assert len(FULL_HAND_FINGER_JOINT_REGIONS) >= 15
    assert len(FOOT_ANKLE_EXTREMITY_REGIONS) == 8


def test_aether_0183_groom_anatomical_type_and_compliance_scope_alignment() -> None:
    """GroomAnatomicalType & compliance_scope must match aether@0.18.3 wire contract."""
    groom_values = {int(member.value) for member in GroomAnatomicalType}
    assert {0, 1, 2, 3, 4, 5}.issubset(groom_values)

    assert DEFAULT_COMPLIANCE_SCOPE == "commercial_general"
    expected_scopes = {
        "commercial_general",
        "rated_mature_controlled",
        "medical_anatomy",
    }
    assert expected_scopes == VALID_COMPLIANCE_SCOPES
    assert is_valid_compliance_scope("commercial_general")
    assert is_valid_compliance_scope("rated_mature_controlled")
    assert is_valid_compliance_scope("medical_anatomy")
    assert not is_valid_compliance_scope("invalid_scope")

    guard = ModestyBaseLayerGuard(compliance_scope="commercial_general")
    assert guard.is_enforced()
