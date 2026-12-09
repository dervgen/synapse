# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for PR-M95-02: Tier-2 synapse.mocap extraction and recon deprecation shims."""

from __future__ import annotations

import importlib
import sys
import warnings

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


def test_recon_shim_emits_deprecation_warning_and_preserves_identity() -> None:
    mod_name = "synapse.recon.kinematics"
    sys.modules.pop(mod_name, None)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        shim = importlib.import_module(mod_name)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)
    assert shim.solve_zero_slip_ik is mocap.solve_zero_slip_ik
    assert shim.detect_foot_contacts is mocap.detect_foot_contacts


def test_recon_and_mocap_types_are_identical_classes() -> None:
    from synapse.mocap.types import MocapKinematics as MocapKin
    from synapse.recon.types import MocapKinematics as ReconKin

    assert MocapKin is ReconKin
