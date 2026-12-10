# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for PR-M95-02: Tier-2 synapse.mocap extraction and recon deprecation shims."""

from __future__ import annotations

import importlib

import synapse.mocap as mocap


def test_mocap_package_exports_core_symbols() -> None:
    assert callable(mocap.solve_zero_slip_ik)
    assert callable(mocap.detect_foot_contacts)
    assert callable(mocap.extract_video_motion)
    assert callable(mocap.retarget_motion_to_rig)
    assert callable(mocap.load_bvh_as_kinematics)
    assert callable(mocap.decode_o6dp_to_kinematics)
    assert callable(mocap.export_body_with_gnm_head_glb)
    assert callable(mocap.inject_motion_into_glb)
    assert mocap.MocapKinematics is not None
    assert len(mocap.HUMANOID_SKELETON_SPEC) == 65


def test_deprecated_recon_mocap_shims_sunset() -> None:
    """PR-M99-03: deprecated synapse.recon.* mocap shims are sunset in favor of synapse.mocap.*."""
    from pathlib import Path

    recon_dir = Path(__file__).resolve().parent.parent / "python" / "synapse" / "recon"
    for mod in (
        "aquatic_mocap_distill",
        "bvh_loader",
        "combat_tracking",
        "flow_ingest",
        "glb_anim_injector",
        "human_motion_fusion",
        "hymotion_client",
        "hymotion_codec",
        "kinematics",
        "mocap_library",
        "motion_extract",
        "multi_person",
        "open_motion_datasets",
        "retargeting",
        "tactile_solver",
    ):
        assert not (recon_dir / f"{mod}.py").exists(), f"Deprecated shim still present: {mod}.py"
        loaded = importlib.import_module(f"synapse.mocap.{mod}")
        assert loaded is not None


def test_recon_and_mocap_types_are_identical_classes() -> None:
    from synapse.mocap.types import MocapKinematics as MocapKin
    from synapse.recon.types import MocapKinematics as ReconKin

    assert MocapKin is ReconKin
