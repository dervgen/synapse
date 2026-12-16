"""PLAN-0253 PR-253-04 (G253-04 / NEG-253-03): fulgur::ProfileIKRetargeter C++ binding,
CMU locomotion regression corpus, and canonical FMDB v3 ("FMD3") exporter tests.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from synapse.bridge.fulgur_anim_bridge import (
    has_fulgur_anim_capi,
    reset_fulgur_anim_cache,
    retarget_clip_via_fulgur_profile,
    validate_fmdb_v3_via_fulgur,
)
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.mocap.fmdb_exporter import (
    RETARGET_CHAIN_MODE_TWO_BONE_IK_CONTACT_LOCK,
    animation_ir_to_mocap_kinematics,
    build_retarget_profile_ir,
    export_mocap_corpus_to_fmdb_v3,
    export_mocap_to_fmdb_v3,
    mocap_kinematics_to_animation_ir,
    skeleton_rig_to_ir,
    validate_fmdb_v3_file,
)
from synapse.mocap.motion_extract import forward_kinematics_positions
from synapse.mocap.retargeting import (
    SkeletonRigSpec,
    build_humanoid65_rig_spec,
    retarget_motion_to_rig,
    retarget_motion_with_fulgur_profile,
)
from synapse.mocap.types import MocapKinematics

_SMPL22_NAMES: tuple[str, ...] = (
    "pelvis",
    "left_hip",
    "right_hip",
    "spine1",
    "left_knee",
    "right_knee",
    "spine2",
    "left_ankle",
    "right_ankle",
    "spine3",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)

_SMPL22_PARENTS: tuple[int, ...] = (
    -1,
    0,
    0,
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    9,
    9,
    12,
    13,
    14,
    16,
    17,
    18,
    19,
)

_SMPL22_REST_POS = np.array(
    [
        [0.0, 0.92, 0.0],
        [-0.09, -0.05, 0.0],
        [0.09, -0.05, 0.0],
        [0.0, 0.11, 0.0],
        [0.0, -0.39, 0.0],
        [0.0, -0.39, 0.0],
        [0.0, 0.13, 0.0],
        [0.0, -0.40, 0.0],
        [0.0, -0.40, 0.0],
        [0.0, 0.14, 0.0],
        [0.0, -0.08, 0.12],
        [0.0, -0.08, 0.12],
        [0.0, 0.15, 0.0],
        [-0.07, 0.10, 0.0],
        [0.07, 0.10, 0.0],
        [0.0, 0.12, 0.0],
        [-0.12, 0.0, 0.0],
        [0.12, 0.0, 0.0],
        [-0.26, 0.0, 0.0],
        [0.26, 0.0, 0.0],
        [-0.24, 0.0, 0.0],
        [0.24, 0.0, 0.0],
    ],
    dtype=np.float32,
)


def _quat_from_axis_angle(axis: tuple[float, float, float], angle_rad: float) -> np.ndarray:
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / max(float(np.linalg.norm(ax)), 1e-8)
    half = 0.5 * angle_rad
    s = math.sin(half)
    return np.array([ax[0] * s, ax[1] * s, ax[2] * s, math.cos(half)], dtype=np.float32)


def _make_cmu_locomotion_clip(
    clip_id: str,
    *,
    frames: int = 60,
    fps: float = 30.0,
    speed_z: float = 1.25,
    yaw_rate: float = 0.0,
    stride_rad: float = 0.42,
) -> MocapKinematics:
    """Synthesize deterministic CMU-style locomotion corpus clip on SMPL-22."""
    n_j = len(_SMPL22_NAMES)
    rots = np.zeros((frames, n_j, 4), dtype=np.float32)
    rots[:, :, 3] = 1.0
    root_t = np.zeros((frames, 3), dtype=np.float32)
    contacts = np.zeros((frames, 2), dtype=np.float32)

    for f in range(frames):
        t = float(f) / fps
        phase = 2.0 * math.pi * (t * (1.2 if speed_z < 2.0 else 2.1))
        yaw = yaw_rate * t
        root_t[f] = [
            0.03 * math.sin(phase),
            0.92 + 0.025 * abs(math.sin(phase)),
            speed_z * t,
        ]
        rots[f, 0] = _quat_from_axis_angle((0.0, 1.0, 0.0), yaw)
        rots[f, 1] = _quat_from_axis_angle((1.0, 0.0, 0.0), stride_rad * math.sin(phase))
        rots[f, 2] = _quat_from_axis_angle((1.0, 0.0, 0.0), -stride_rad * math.sin(phase))
        rots[f, 4] = _quat_from_axis_angle((1.0, 0.0, 0.0), max(0.0, -0.55 * math.sin(phase)))
        rots[f, 5] = _quat_from_axis_angle((1.0, 0.0, 0.0), max(0.0, 0.55 * math.sin(phase)))
        rots[f, 16] = _quat_from_axis_angle((1.0, 0.0, 0.0), -0.35 * math.sin(phase))
        rots[f, 17] = _quat_from_axis_angle((1.0, 0.0, 0.0), 0.35 * math.sin(phase))
        contacts[f, 0] = 1.0 if math.sin(phase) >= 0.0 else 0.0
        contacts[f, 1] = 1.0 if math.sin(phase) < 0.0 else 0.0

    world_pos = forward_kinematics_positions(
        root_t,
        rots,
        list(_SMPL22_PARENTS),
        _SMPL22_REST_POS,
    )
    return MocapKinematics(
        frame_count=frames,
        joint_names=list(_SMPL22_NAMES),
        joint_positions=world_pos,
        foot_contacts=contacts,
        joint_rotations_xyzw=rots,
        root_translations=root_t,
        parent_indices=list(_SMPL22_PARENTS),
        rest_local_positions=_SMPL22_REST_POS.copy(),
        fps=fps,
        skeleton_convention=f"smpl22_cmu_{clip_id}",
    )


def _scale_rig(rig: SkeletonRigSpec, height_scale: float, convention: str) -> SkeletonRigSpec:
    return SkeletonRigSpec(
        convention=convention,
        joint_names=rig.joint_names,
        parent_indices=rig.parent_indices,
        rest_local_positions=(rig.rest_local_positions * float(height_scale)).astype(np.float32),
        rest_local_rotations_xyzw=rig.rest_local_rotations_xyzw.copy(),
    )


def test_neg_253_03_fail_closed_when_native_fulgur_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """NEG-253-03: missing native libfulgur_anim_c MUST fail closed (no Python approximation)."""
    monkeypatch.delenv("FULGUR_ANIM_CAPI_LIB", raising=False)
    monkeypatch.delenv("FULGUR_ROOT", raising=False)
    reset_fulgur_anim_cache()
    try:
        src = _make_cmu_locomotion_clip("07_01_walk", frames=12)
        tgt_rig = build_humanoid65_rig_spec()
        with pytest.raises(BackendUnavailableError):
            retarget_motion_with_fulgur_profile(src, tgt_rig)
    finally:
        reset_fulgur_anim_cache()


@pytest.mark.skipif(
    not has_fulgur_anim_capi(),
    reason="Requires compiled libfulgur_anim_c (set FULGUR_ANIM_CAPI_LIB or FULGUR_ROOT)",
)
def test_g253_04_python_cpp_exact_parity_under_1e5() -> None:
    """G253-04: synapse Python wrapper matches direct C++ fulgur::ProfileIKRetargeter < 1e-5."""
    cmu_walk = _make_cmu_locomotion_clip("07_01_walk", frames=45, speed_z=1.3)
    target_rig = _scale_rig(build_humanoid65_rig_spec(), 1.26, "dervgen65_tall_195cm")

    res = retarget_motion_with_fulgur_profile(cmu_walk, target_rig, clip_name="cmu_07_01_walk")
    assert res.telemetry["solver_backend"] == "fulgur_cpp_ik_retargeter"
    assert res.kinematics.frame_count == cmu_walk.frame_count
    assert res.max_bone_length_drift_m < 1e-4

    # Direct C++ reference call with identical canonical IR inputs.
    src_rig = SkeletonRigSpec(
        convention=cmu_walk.skeleton_convention,
        joint_names=tuple(cmu_walk.joint_names),
        parent_indices=tuple(cmu_walk.parent_indices),
        rest_local_positions=cmu_walk.rest_local_positions.copy(),
        rest_local_rotations_xyzw=np.tile(
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(cmu_walk.joint_names), 1)
        ),
    )
    prof = build_retarget_profile_ir(src_rig, target_rig, mapped_pairs=res.mapped_joint_pairs)
    ref_ir = retarget_clip_via_fulgur_profile(
        skeleton_rig_to_ir(src_rig),
        skeleton_rig_to_ir(target_rig),
        mocap_kinematics_to_animation_ir(cmu_walk, clip_name="cmu_07_01_walk"),
        prof,
    )
    ref_kin = animation_ir_to_mocap_kinematics(
        ref_ir,
        target_rig,
        fps=cmu_walk.fps,
        foot_contacts=cmu_walk.foot_contacts,
    )

    max_pos_err = float(np.max(np.abs(res.kinematics.joint_positions - ref_kin.joint_positions)))
    max_rot_err = float(
        np.max(np.abs(res.kinematics.joint_rotations_xyzw - ref_kin.joint_rotations_xyzw))
    )
    assert max_pos_err < 1e-5, f"Position parity drift {max_pos_err} >= 1e-5"
    assert max_rot_err < 1e-5, f"Rotation parity drift {max_rot_err} >= 1e-5"


@pytest.mark.skipif(
    not has_fulgur_anim_capi(),
    reason="Requires compiled libfulgur_anim_c (set FULGUR_ANIM_CAPI_LIB or FULGUR_ROOT)",
)
def test_g253_04_cmu_corpus_fmdb_v3_export_and_neg_253_03(tmp_path: Path) -> None:
    """G253-04 + NEG-253-03: CMU locomotion corpus -> FMDB v3 validated by fulgur + Fail-Closed."""
    corpus = [
        ("cmu_07_01_walk", _make_cmu_locomotion_clip("07_01_walk", frames=45, speed_z=1.25)),
        ("cmu_09_01_run", _make_cmu_locomotion_clip("09_01_run", frames=45, speed_z=3.10)),
        (
            "cmu_16_15_turn",
            _make_cmu_locomotion_clip("16_15_turn", frames=45, speed_z=1.10, yaw_rate=0.9),
        ),
    ]
    target_rig = build_humanoid65_rig_spec()

    for name, clip in corpus:
        retargeted = retarget_motion_with_fulgur_profile(clip, target_rig, clip_name=name)
        out_a = tmp_path / f"{name}_a.fmdb"
        out_b = tmp_path / f"{name}_b.fmdb"
        meta_a = export_mocap_to_fmdb_v3(
            retargeted.kinematics,
            target_rig,
            out_a,
            database_name=name,
            sample_rate_hz=30.0,
            clip_name=name,
        )
        meta_b = export_mocap_to_fmdb_v3(
            retargeted.kinematics,
            target_rig,
            out_b,
            database_name=name,
            sample_rate_hz=30.0,
            clip_name=name,
        )
        assert meta_a["magic"] == "FMD3"
        assert meta_a["sha256"] == meta_b["sha256"]
        assert meta_a["database_count"] == 1
        assert meta_a["entry_count"] >= 40
        db_cnt, entry_cnt = validate_fmdb_v3_file(out_a)
        assert (db_cnt, entry_cnt) == (meta_a["database_count"], meta_a["entry_count"])

    # NEG-253-03: truncated and corrupted .fmdb v3 must fail fulgur validation.
    valid_bytes = (tmp_path / "cmu_07_01_walk_a.fmdb").read_bytes()
    with pytest.raises(ContractValidationError):
        validate_fmdb_v3_via_fulgur(valid_bytes[: len(valid_bytes) // 2])
    flipped = bytearray(valid_bytes)
    flipped[-1] ^= 0xFF
    with pytest.raises(ContractValidationError):
        validate_fmdb_v3_via_fulgur(bytes(flipped))

    # NEG-253-03: invalid / missing-pelvis RetargetProfileIR must fail closed.
    bad_profile = {
        "schema_version": 1,
        "name": "bad_profile",
        "source_pelvis_bone": "nonexistent_pelvis",
        "target_pelvis_bone": target_rig.joint_names[0],
        "lock_foot_contacts": True,
        "chains": [
            {
                "chain_id": "dup_chain",
                "source_bones": ["left_hip", "left_hip"],
                "target_bones": ["thigh_l", "thigh_l"],
                "mode": 0,
                "rotation_alpha": 1.0,
                "translation_scale_override": 0.0,
                "ik_contact_weight": 0.0,
            }
        ],
    }
    with pytest.raises(ContractValidationError):
        retarget_motion_with_fulgur_profile(corpus[0][1], target_rig, profile_ir=bad_profile)


@pytest.mark.skipif(
    not has_fulgur_anim_capi(),
    reason="Requires compiled libfulgur_anim_c (set FULGUR_ANIM_CAPI_LIB or FULGUR_ROOT)",
)
def test_r253r_01_leg_mode_2_and_contact_lock_slip_under_1_5mm() -> None:
    """R253R-01 / R253R-05 / R253R-08: leg chains MUST use mode=2, forward foot_contacts,
    and route cleanly via retarget_motion_to_rig(..., backend='fulgur') with P95 slip < 1.5 mm."""
    cmu_walk = _make_cmu_locomotion_clip("07_01_walk", frames=45, speed_z=1.15)
    target_rig = _scale_rig(build_humanoid65_rig_spec(), 1.26, "dervgen65_tall_195cm")

    res = retarget_motion_to_rig(cmu_walk, target_rig, backend="fulgur")
    assert res.telemetry["solver_backend"] == "fulgur_cpp_ik_retargeter"

    src_rig = SkeletonRigSpec(
        convention=cmu_walk.skeleton_convention,
        joint_names=tuple(cmu_walk.joint_names),
        parent_indices=tuple(cmu_walk.parent_indices),
        rest_local_positions=cmu_walk.rest_local_positions.copy(),
        rest_local_rotations_xyzw=np.tile(
            np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (len(cmu_walk.joint_names), 1)
        ),
    )
    prof = build_retarget_profile_ir(src_rig, target_rig, mapped_pairs=res.mapped_joint_pairs)
    leg_chains = [c for c in prof["chains"] if c["chain_id"] in ("left_leg", "right_leg")]
    assert len(leg_chains) == 2
    for lc in leg_chains:
        assert lc["mode"] == RETARGET_CHAIN_MODE_TWO_BONE_IK_CONTACT_LOCK == 2

    # Verify AnimationIR carries foot_contacts -> contactTrack intervals.
    clip_ir = mocap_kinematics_to_animation_ir(cmu_walk, clip_name="walk_with_contacts")
    assert "contactTrack" in clip_ir
    assert len(clip_ir["contactTrack"]["limbs"]) == 2
    assert len(clip_ir["contactTrack"]["limbs"][0]) >= 1

    # Measure planted ankle slip across contiguous planted intervals (< 1.5 mm P95).
    l_ankle_idx = target_rig.joint_names.index(res.mapped_joint_pairs["left_ankle"])
    slips_mm: list[float] = []
    wp = res.kinematics.joint_positions
    fc = cmu_walk.foot_contacts
    for f in range(1, cmu_walk.frame_count):
        if fc[f - 1, 0] >= 0.5 and fc[f, 0] >= 0.5:
            slips_mm.append(
                float(np.linalg.norm(wp[f, l_ankle_idx] - wp[f - 1, l_ankle_idx])) * 1000.0
            )
    assert len(slips_mm) >= 5
    p95_mm = float(np.percentile(slips_mm, 95))
    assert p95_mm < 1.5, f"Planted left foot slip P95={p95_mm:.3f} mm >= 1.5 mm"


@pytest.mark.skipif(
    not has_fulgur_anim_capi(),
    reason="Requires compiled libfulgur_anim_c (set FULGUR_ANIM_CAPI_LIB or FULGUR_ROOT)",
)
def test_r253r_05_multi_clip_cmu_corpus_unified_fmdb_v3(tmp_path: Path) -> None:
    """R253R-05 / R253R-08: pack 3 CMU locomotion clips into ONE unified FMDB v3 database."""
    target_rig = build_humanoid65_rig_spec()
    raw_clips = [
        ("cmu_07_01_walk", _make_cmu_locomotion_clip("07_01_walk", frames=45, speed_z=1.25)),
        ("cmu_09_01_run", _make_cmu_locomotion_clip("09_01_run", frames=45, speed_z=3.10)),
        (
            "cmu_16_15_turn",
            _make_cmu_locomotion_clip("16_15_turn", frames=45, speed_z=1.10, yaw_rate=0.9),
        ),
    ]
    retargeted_clips = [
        (name, retarget_motion_to_rig(clip, target_rig, backend="fulgur").kinematics)
        for name, clip in raw_clips
    ]
    out_a = tmp_path / "cmu_unified_a.fmdb"
    out_b = tmp_path / "cmu_unified_b.fmdb"
    meta_a = export_mocap_corpus_to_fmdb_v3(
        retargeted_clips, target_rig, out_a, database_name="cmu_loco"
    )
    meta_b = export_mocap_corpus_to_fmdb_v3(
        retargeted_clips, target_rig, out_b, database_name="cmu_loco"
    )
    assert meta_a["magic"] == "FMD3"
    assert meta_a["clip_count"] == 3
    assert meta_a["sha256"] == meta_b["sha256"]
    assert meta_a["database_count"] == 1
    assert meta_a["entry_count"] >= 120
    assert validate_fmdb_v3_file(out_a) == (meta_a["database_count"], meta_a["entry_count"])


def test_neg_260_01_default_backend_is_fulgur_and_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-260-01 (PLAN-0260 PR-260-02): default retarget_motion_to_rig() backend MUST be 'fulgur'
    and MUST fail closed with BackendUnavailableError when libfulgur_anim_c is missing (no silent
    python_oracle fallback); production callers MUST never specify backend='python_oracle'."""
    import ast
    import inspect

    sig = inspect.signature(retarget_motion_to_rig)
    assert sig.parameters["backend"].default == "fulgur", (
        f"NEG-260-01 violation: retarget_motion_to_rig default backend is "
        f"{sig.parameters['backend'].default!r}, expected 'fulgur'"
    )

    monkeypatch.delenv("FULGUR_ANIM_CAPI_LIB", raising=False)
    monkeypatch.delenv("FULGUR_ROOT", raising=False)
    reset_fulgur_anim_cache()
    try:
        src = _make_cmu_locomotion_clip("07_01_walk", frames=12)
        tgt_rig = build_humanoid65_rig_spec()
        with pytest.raises(BackendUnavailableError):
            retarget_motion_to_rig(src, tgt_rig)
    finally:
        reset_fulgur_anim_cache()

    # Static AST guard: production CLI / fusion / benchmark evaluators MUST NOT pass python_oracle.
    repo_root = Path(__file__).resolve().parent.parent
    prod_files = [
        repo_root / "python/synapse/cli/_recon_dispatch.py",
        repo_root / "python/synapse/mocap/human_motion_fusion.py",
        repo_root / "python/synapse/bench/_motion_runner/evaluators.py",
    ]
    for pf in prod_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        found_calls = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                is_retarget = (isinstance(fn, ast.Name) and fn.id == "retarget_motion_to_rig") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "retarget_motion_to_rig"
                )
                if not is_retarget:
                    continue
                found_calls += 1
                backend_kw = next((kw for kw in node.keywords if kw.arg == "backend"), None)
                if backend_kw is not None:
                    if isinstance(backend_kw.value, ast.Constant):
                        assert backend_kw.value.value == "fulgur", (
                            f"NEG-260-01 violation in {pf}: non-fulgur backend kwarg"
                        )
                    else:
                        # Parameter pass-through (e.g. retarget_backend) must default to 'fulgur'.
                        assert isinstance(backend_kw.value, ast.Name)
        assert found_calls >= 1, f"Expected >= 1 retarget_motion_to_rig call in {pf}"

    from synapse.mocap.human_motion_fusion import export_hymotion_composable_glb

    assert (
        inspect.signature(export_hymotion_composable_glb).parameters["retarget_backend"].default
        == "fulgur"
    )


@pytest.mark.skipif(
    not has_fulgur_anim_capi(),
    reason="Requires compiled libfulgur_anim_c (set FULGUR_ANIM_CAPI_LIB or FULGUR_ROOT)",
)
def test_pr260_02_default_retarget_routes_to_fulgur_cpp() -> None:
    """PR-260-02: calling retarget_motion_to_rig(src, tgt) with default args uses C++ fulgur."""
    cmu_walk = _make_cmu_locomotion_clip("07_01_walk", frames=24, speed_z=1.2)
    target_rig = build_humanoid65_rig_spec()
    res = retarget_motion_to_rig(cmu_walk, target_rig)
    assert res.telemetry["solver_backend"] == "fulgur_cpp_ik_retargeter"
