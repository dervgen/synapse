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


def test_modesty_guard_runtime_fail_closed_on_invalid_scope_and_commercial_bypass() -> None:
    import numpy as np
    import pytest
    from synapse.errors import ContentPolicyViolationError
    from synapse.recon.domains.micro_groom_compliance import ModestyBaseLayerGuard

    # Spoofed/unknown compliance_scope must fail closed even if required_for_adult_humanoid=False
    for bad_scope in ("", "bypass_scope", "unapproved_custom"):
        with pytest.raises(ContentPolicyViolationError):
            ModestyBaseLayerGuard(compliance_scope=bad_scope, required_for_adult_humanoid=False)

    # NEG-215-04: commercial_general cannot disable required_for_adult_humanoid
    with pytest.raises(ContentPolicyViolationError):
        ModestyBaseLayerGuard(
            compliance_scope="commercial_general",
            required_for_adult_humanoid=False,
        )

    # Valid medical_anatomy controlled scope is accepted
    med_guard = ModestyBaseLayerGuard(
        compliance_scope="medical_anatomy",
        required_for_adult_humanoid=False,
    )
    assert not med_guard.is_enforced()

    # Valid commercial_general guard enforces disallowed region rejection at Stage 0
    comm_guard = ModestyBaseLayerGuard(compliance_scope="commercial_general")
    with pytest.raises(ContentPolicyViolationError):
        comm_guard.enforce_stage0_mask_guard(
            np.zeros((16, 16), dtype=np.float32), region_name="pubic"
        )


def test_extremity_binding_high_elastic_strain_scale_and_thin_fold_ceiling_runtime() -> None:
    import pytest
    from pydantic import ValidationError
    from synapse.recon.skin_detail.extremity_contracts import (
        MAX_HIGH_ELASTIC_COMPRESS_STRAIN_SCALE,
        MAX_THIN_FOLD_DISPLACEMENT_MM,
        ExtremityWrinkleBankSpec,
        ExtremityWrinkleBindingSpec,
    )

    # Valid high-elastic thin-fold binding roundtrips compressStrainScale through aether wire dict
    binding = ExtremityWrinkleBindingSpec(
        region="high_elastic_thin_fold",
        bone_name="pelvis_fold_l",
        compress_strain_scale=MAX_HIGH_ELASTIC_COMPRESS_STRAIN_SCALE,
    )
    wire = binding.to_aether_wire_dict()
    assert wire["compressStrainScale"] == MAX_HIGH_ELASTIC_COMPRESS_STRAIN_SCALE
    restored = ExtremityWrinkleBindingSpec.from_aether_wire_dict(wire)
    assert restored.compress_strain_scale == MAX_HIGH_ELASTIC_COMPRESS_STRAIN_SCALE

    # Out-of-range compress_strain_scale fails closed
    for bad_scale in (0.0, -0.1, 0.95, float("nan")):
        with pytest.raises((ValidationError, ValueError)):
            ExtremityWrinkleBindingSpec(
                region="high_elastic_thin_fold",
                bone_name="pelvis_fold_l",
                compress_strain_scale=bad_scale,
            )

    # Specialized thin-fold region enforces MAX_THIN_FOLD_DISPLACEMENT_MM (2.5 mm) even on elbow_knee (3.5 mm)
    with pytest.raises(ValidationError):
        ExtremityWrinkleBankSpec(
            anatomical_domain="elbow_knee",
            displacement_max_mm=3.2,
            bindings=[binding],
        )

    ok_bank = ExtremityWrinkleBankSpec(
        anatomical_domain="elbow_knee",
        displacement_max_mm=MAX_THIN_FOLD_DISPLACEMENT_MM,
        bindings=[binding],
    )
    assert ok_bank.displacement_max_mm == MAX_THIN_FOLD_DISPLACEMENT_MM
