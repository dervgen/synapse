# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0080 PR-EX01: extremity contracts (v2), 103-bone checks & NEG-EX01/06/07."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError
from synapse.errors import ContractValidationError
from synapse.mocap.rig_spec import CINEMA_FULL_BODY_SKELETON_SPEC
from synapse.recon.skin_detail.extremity_contracts import (
    CINEMA_SKELETON_BONE_NAMES,
    EXTREMITY_SKIN_BANK_IR_VERSION,
    FOOT_ANKLE_EXTREMITY_REGIONS,
    FULL_HAND_FINGER_JOINT_REGIONS,
    ExtremityReferenceProvenance,
    ExtremityWrinkleBankSpec,
    ExtremityWrinkleBindingSpec,
    NailPBRSubPackSpec,
    default_foot_ankle_wrinkle_bindings,
    default_full_hand_wrinkle_bindings,
    validate_bones_in_cinema_skeleton,
)
from synapse.recon.skin_detail.topology_guard import (
    JointLoopSpec,
    audit_extremity_joint_topology,
    default_foot_toe_joint_specs,
    default_full_hand_joint_specs,
)


def _make_joint_tube_mesh(
    joints: list[JointLoopSpec],
    *,
    loops_per_joint: dict[str, int] | None = None,
    n_sides: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a clean multi-component manifold quad mesh with controlled rings per joint."""
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    vert_offset = 0

    for joint in joints:
        count = (loops_per_joint or {}).get(joint.joint_name, 3)
        axis = np.asarray(joint.bone_axis, dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        ref = np.array([1.0, 0.0, 0.0]) if abs(axis[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u_vec = np.cross(axis, ref)
        u_vec /= np.linalg.norm(u_vec)
        v_vec = np.cross(axis, u_vec)
        center = np.asarray(joint.center_m, dtype=np.float64)
        rad = float(joint.radius_m)

        # Place `count` rings within +-2.5 mm (< +-4.0 mm) plus 2 outer boundary caps at +-8 mm.
        if count == 0:
            axial_offsets = [-0.008, 0.008]
        elif count == 1:
            axial_offsets = [-0.008, 0.0, 0.008]
        else:
            inner = np.linspace(-0.0025, 0.0025, count).tolist()
            axial_offsets = [-0.008, *inner, 0.008]

        for off in axial_offsets:
            ring_center = center + axis * off
            for k in range(n_sides):
                theta = (2.0 * math.pi * k) / n_sides
                pt = ring_center + rad * (math.cos(theta) * u_vec + math.sin(theta) * v_vec)
                verts.append([float(pt[0]), float(pt[1]), float(pt[2])])

        for r in range(len(axial_offsets) - 1):
            base0 = vert_offset + r * n_sides
            base1 = vert_offset + (r + 1) * n_sides
            for k in range(n_sides):
                kn = (k + 1) % n_sides
                faces.append([base0 + k, base0 + kn, base1 + kn, base1 + k])

        vert_offset += len(axial_offsets) * n_sides

    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def test_default_bindings_match_103_bone_cinema_skeleton_and_reject_unknown_bone() -> None:
    assert len(CINEMA_FULL_BODY_SKELETON_SPEC) == 103
    assert len(CINEMA_SKELETON_BONE_NAMES) == 103

    for side in ("l", "r"):
        hand_bindings = default_full_hand_wrinkle_bindings(side)
        foot_bindings = default_foot_ankle_wrinkle_bindings(side)
        assert len(hand_bindings) == 19
        assert len(foot_bindings) == 16
        assert FULL_HAND_FINGER_JOINT_REGIONS.issubset({b.region for b in hand_bindings})
        assert FOOT_ANKLE_EXTREMITY_REGIONS.issubset({b.region for b in foot_bindings})
        validate_bones_in_cinema_skeleton(hand_bindings)
        validate_bones_in_cinema_skeleton(foot_bindings)

    bad_binding = ExtremityWrinkleBindingSpec(
        region="foot_toe_mtp",
        bone_name="toe_1_l",  # legacy shorthand, NOT in 103-bone rig_spec.py
    )
    with pytest.raises(ContractValidationError) as exc_info:
        validate_bones_in_cinema_skeleton([bad_binding])
    assert int(exc_info.value.exit_code) == 10


def test_extremity_bank_wire_roundtrip_and_v1_v2_compatibility() -> None:
    hand_bindings = default_full_hand_wrinkle_bindings("l")
    atlases = [f"region_mask_{i}.png" for i in range(5)]
    bank = ExtremityWrinkleBankSpec(
        schema_version=EXTREMITY_SKIN_BANK_IR_VERSION,
        anatomical_domain="hand_full",
        side="l",
        compress_normal_map="wrinkle_compress_normal.png",
        stretch_normal_map="wrinkle_stretch_normal.png",
        compress_cavity_map="wrinkle_compress_cavity.png",
        micro_pore_normal_map="micro_pore_normal.png",
        base_normal_map="base_normal.png",
        displacement_map="displacement_mm.npy",
        delit_albedo_map="delit_albedo.png",
        roughness_map="roughness.png",
        fuzz_mask_map="fuzz_mask.png",
        displacement_max_mm=1.8,
        region_mask_maps=atlases,
        bindings=hand_bindings,
        nail_subpack=NailPBRSubPackSpec(
            nail_albedo_map="nail_albedo.png",
            nail_free_edge_thickness_map="nail_free_edge_thickness.png",
            nail_micro_normal_map="nail_micro_normal.png",
            cuticle_ao_cavity_map="cuticle_ao_cavity.png",
            ridge_max_mm=0.20,
        ),
        provenance=ExtremityReferenceProvenance(
            source_kind="external_generative_plate",
            is_external_generative=True,
            training_allowed=False,
        ),
    )
    wire = bank.to_aether_wire_dict()
    assert wire["schemaVersion"] == 2
    assert wire["nailSubPack"]["materialCategory"] == "kNailKeratin"
    assert wire["provenance"]["trainingAllowed"] is False
    restored = ExtremityWrinkleBankSpec.from_aether_wire_dict(wire)
    assert restored == bank

    # Schema v1 backward compatibility
    v1_bank = ExtremityWrinkleBankSpec(
        schema_version=1,
        anatomical_domain="hand_full",
        displacement_max_mm=1.5,
        region_mask_maps=["mask0.png"],
        bindings=hand_bindings[:4],
    )
    assert v1_bank.schema_version == 1


def test_neg_ex06_displacement_and_nail_ridge_ceilings() -> None:
    # Hand displacement > 2.0 mm rejected
    with pytest.raises(ValidationError, match="NEG-EX06"):
        ExtremityWrinkleBankSpec(
            anatomical_domain="hand_full",
            displacement_max_mm=2.2,
            region_mask_maps=[f"m{i}.png" for i in range(5)],
            bindings=default_full_hand_wrinkle_bindings("l"),
        )

    # Foot/ankle displacement > 3.0 mm rejected (2.8 mm passes)
    foot_ok = ExtremityWrinkleBankSpec(
        anatomical_domain="foot_ankle",
        displacement_max_mm=2.8,
        region_mask_maps=[f"m{i}.png" for i in range(4)],
        bindings=default_foot_ankle_wrinkle_bindings("l"),
    )
    assert foot_ok.displacement_max_mm == 2.8
    with pytest.raises(ValidationError, match="NEG-EX06"):
        ExtremityWrinkleBankSpec(
            anatomical_domain="foot_ankle",
            displacement_max_mm=3.2,
            region_mask_maps=[f"m{i}.png" for i in range(4)],
            bindings=default_foot_ankle_wrinkle_bindings("l"),
        )

    # Elbow/knee > 3.5 mm rejected
    with pytest.raises(ValidationError, match="NEG-EX06"):
        ExtremityWrinkleBankSpec(
            anatomical_domain="elbow_knee",
            displacement_max_mm=3.8,
        )

    # Nail ridge > 0.25 mm rejected
    with pytest.raises(ValidationError, match="NEG-EX06"):
        NailPBRSubPackSpec(ridge_max_mm=0.30)


def test_neg_ex07_external_generative_training_lock() -> None:
    with pytest.raises(ValidationError, match="NEG-EX07"):
        ExtremityReferenceProvenance(
            source_kind="studio_plate",
            is_external_generative=True,
            training_allowed=True,
        )
    with pytest.raises(ValidationError, match="NEG-EX07"):
        ExtremityReferenceProvenance(
            source_kind="nano_banana_3_detail_sheet",
            is_external_generative=False,
            training_allowed=True,
        )


def test_neg_ex01_full_hand_and_foot_toe_3_loop_topology_guard() -> None:
    hand_joints = default_full_hand_joint_specs("l")
    assert len(hand_joints) == 15
    verts_h, faces_h = _make_joint_tube_mesh(hand_joints)
    report_h = audit_extremity_joint_topology(vertices=verts_h, faces=faces_h, joints=hand_joints)
    assert report_h.passed is True
    assert report_h.exit_code == 0
    assert report_h.non_manifold_edge_count == 0
    assert all(cnt == 3 for cnt in report_h.joint_loop_counts.values())

    # Fault injection: drop pinky PIP down to 2 concentric loops -> MUST exit 10 (NEG-EX01)
    verts_bad_h, faces_bad_h = _make_joint_tube_mesh(hand_joints, loops_per_joint={"pinky_02_l": 2})
    bad_h = audit_extremity_joint_topology(
        vertices=verts_bad_h, faces=faces_bad_h, joints=hand_joints
    )
    assert bad_h.passed is False
    assert bad_h.exit_code == 10
    assert bad_h.joint_loop_counts["pinky_02_l"] == 2
    assert any("NEG-EX01" in v and "pinky_02_l" in v for v in bad_h.violations)

    # Foot + 5 toes positive check
    foot_joints = default_foot_toe_joint_specs("r")
    assert len(foot_joints) == 11
    verts_f, faces_f = _make_joint_tube_mesh(foot_joints)
    report_f = audit_extremity_joint_topology(vertices=verts_f, faces=faces_f, joints=foot_joints)
    assert report_f.passed is True
    assert report_f.exit_code == 0

    # Fault injection: drop hallux MTP to 1 loop + add non-manifold fin face
    verts_bad_f, faces_bad_f = _make_joint_tube_mesh(
        foot_joints, loops_per_joint={"toe_hallux_01_r": 1}
    )
    # Add an extra quad sharing edge (0, 1) with two existing quads -> non-manifold!
    extra_v = np.array([[0.5, 0.5, 0.5], [0.51, 0.5, 0.5]], dtype=np.float64)
    nv = verts_bad_f.shape[0]
    verts_nm = np.vstack([verts_bad_f, extra_v])
    # Edge (faces_bad_f[0][0], faces_bad_f[0][1]) is already shared by ring 0 and ring 1 if interior;
    # use ring 1->2 edge (8, 9) which is shared by two quads.
    nm_face = np.array([[8, 9, nv, nv + 1]], dtype=np.int64)
    faces_nm = np.vstack([faces_bad_f, nm_face])
    bad_f = audit_extremity_joint_topology(vertices=verts_nm, faces=faces_nm, joints=foot_joints)
    assert bad_f.passed is False
    assert bad_f.exit_code == 10
    assert bad_f.non_manifold_edge_count >= 1
    assert any("non-manifold" in v for v in bad_f.violations)
    assert any("toe_hallux_01_r" in v for v in bad_f.violations)
