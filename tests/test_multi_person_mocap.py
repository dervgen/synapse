"""Tests for 2-person and 3-person multi-person mocap, tracking, metrics, and OpenUSD export."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from synapse.metrics.motion_fidelity import (
    evaluate_multi_person_fidelity,
    match_multi_person_tracks,
)
from synapse.recon.multi_person import (
    MultiPersonExtractionConfig,
    MultiPersonMotionResult,
    MultiPersonWorkerRegistry,
    TrackedPersonMotion,
    align_multi_person_world_space,
    associate_detections_hungarian,
    export_multi_person_usda,
    extract_multi_person_video_motion,
    linear_sum_assignment_min,
    resolve_inter_person_collisions,
    synthesize_multi_person_scene_gt,
)
from synapse.recon.types import MocapKinematics


def test_hungarian_assignment_square_and_rectangular() -> None:
    """Pure-NumPy exact Hungarian solver finds global minimum cost on square & rectangular costs."""
    cost_sq = np.array([[4.0, 1.0, 3.0], [2.0, 0.0, 5.0], [3.0, 2.0, 2.0]], dtype=np.float64)
    r, c = linear_sum_assignment_min(cost_sq)
    assert float(cost_sq[r, c].sum()) == pytest.approx(5.0)

    cost_rect = np.array([[9.0, 1.0], [2.0, 8.0], [5.0, 6.0]], dtype=np.float64)
    r2, c2 = linear_sum_assignment_min(cost_rect)
    assert len(r2) == 2
    assert float(cost_rect[r2, c2].sum()) == pytest.approx(3.0)


def test_crossing_3person_track_association_zero_id_switches() -> None:
    """Constant-velocity + Re-ID Hungarian tracker preserves identity when 3 people cross paths."""
    frame_dets: list[list[dict[str, object]]] = []
    # 3 distinct people moving linearly and crossing near frame 15
    embs = [
        np.array([1.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 1.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    ]
    for f in range(30):
        # Person A moves left -> right, Person B moves right -> left, Person C stays center-ish
        ax = 150.0 + 30.0 * f
        bx = 1050.0 - 30.0 * f
        cx = 600.0 + 6.0 * math.sin(0.2 * f)
        dets = [
            {
                "bbox_xyxy": [ax - 40, 200.0, ax + 40, 520.0],
                "conf": 0.95,
                "embedding": embs[0],
                "gt_id": 0,
            },
            {
                "bbox_xyxy": [bx - 40, 205.0, bx + 40, 525.0],
                "conf": 0.94,
                "embedding": embs[1],
                "gt_id": 1,
            },
            {
                "bbox_xyxy": [cx - 40, 220.0, cx + 40, 540.0],
                "conf": 0.93,
                "embedding": embs[2],
                "gt_id": 2,
            },
        ]
        # Scramble detection order every frame to stress association
        if f % 2 == 1:
            dets = list(reversed(dets))
        frame_dets.append(dets)

    tracks = associate_detections_hungarian(
        frame_dets, image_width=1280, image_height=720, max_persons=4
    )
    assert len(tracks) == 3
    for _tid, events in tracks.items():
        assert len(events) == 30
        gt_ids = {int(ev[1]["gt_id"]) for ev in events}
        assert len(gt_ids) == 1, f"Track switched identity across crossing: {gt_ids}"


def test_synthesize_2p_and_3p_gt_scenes_and_usda_export(tmp_path: Path) -> None:
    """2P (Boxing, Tai Chi) and 3P (Wushu Formation) GT scenes are grounded, separated, and export USD."""
    duo_box = synthesize_multi_person_scene_gt("duo_boxing_sparring", frame_count=48)
    duo_tai = synthesize_multi_person_scene_gt("duo_taichi_push_hands", frame_count=48)
    trio_wu = synthesize_multi_person_scene_gt("trio_wushu_formation", frame_count=48)

    assert duo_box.person_count == 2
    assert duo_tai.person_count == 2
    assert trio_wu.person_count == 3

    for scene in (duo_box, duo_tai, trio_wu):
        pos_list = [p.motion.joint_positions for p in scene.persons]
        report = evaluate_multi_person_fidelity(pos_list, pos_list, fps=30.0)
        assert report.gates_passed, f"GT self-eval failed: {report.gate_violations}"
        assert report.id_switch_count == 0
        assert report.inter_person_penetration_rate == 0.0
        assert report.rel_pair_dist_err_mm == pytest.approx(0.0, abs=1e-3)

    # Export 3-person OpenUSD UsdSkel stage & verify all 3 skeletons are present
    usda_path = export_multi_person_usda(trio_wu, tmp_path / "trio_wushu.usda")
    assert usda_path.is_file()
    text = usda_path.read_text(encoding="utf-8")
    assert 'def SkelRoot "Person_00"' in text
    assert 'def SkelRoot "Person_01"' in text
    assert 'def SkelRoot "Person_02"' in text
    assert 'prepend apiSchemas = ["SkelBindingAPI"]' in text
    assert "translations.timeSamples" in text
    assert "rotations.timeSamples" in text

    # Round-trip to_dir / from_dir
    out_dir = tmp_path / "trio_saved"
    trio_wu.to_dir(out_dir)
    loaded = MultiPersonMotionResult.from_dir(out_dir)
    assert loaded.person_count == 3
    assert loaded.frame_count == 48
    np.testing.assert_allclose(
        loaded.persons[2].motion.joint_positions,
        trio_wu.persons[2].motion.joint_positions,
        atol=1e-4,
    )


def test_shared_world_alignment_and_collision_resolution_preserve_bone_lengths() -> None:
    """Shared world rotation preserves relative spacing; collision push preserves bone lengths."""
    scene = synthesize_multi_person_scene_gt("duo_boxing_sparring", frame_count=36)
    p0, p1 = scene.persons
    orig_dist = np.linalg.norm(
        p0.motion.joint_positions[:, 0, :] - p1.motion.joint_positions[:, 0, :], axis=-1
    )

    # Apply a 60-degree shared rotation + floor alignment
    ang = math.radians(60.0)
    rot_y = np.array(
        [
            [math.cos(ang), 0.0, math.sin(ang)],
            [0.0, 1.0, 0.0],
            [-math.sin(ang), 0.0, math.cos(ang)],
        ],
        dtype=np.float64,
    )
    aligned = align_multi_person_world_space(scene.persons, floor_y=0.0, shared_rotation_3x3=rot_y)
    new_dist = np.linalg.norm(
        aligned[0].motion.joint_positions[:, 0, :] - aligned[1].motion.joint_positions[:, 0, :],
        axis=-1,
    )
    np.testing.assert_allclose(new_dist, orig_dist, atol=1e-4)

    # Force a severe torso overlap (0.12 m apart) and resolve collisions
    m1 = aligned[1].motion
    shift = aligned[0].motion.joint_positions[:, 0:1, :] - m1.joint_positions[:, 0:1, :]
    shift[:, :, 0] += 0.12
    shift[:, :, 1] = 0.0
    assert m1.root_translations is not None
    assert m1.joint_rotations_xyzw is not None
    assert m1.rest_local_positions is not None
    colliding_m1 = MocapKinematics(
        frame_count=m1.frame_count,
        joint_names=list(m1.joint_names),
        joint_positions=(m1.joint_positions + shift).astype(np.float32),
        foot_contacts=m1.foot_contacts.copy(),
        joint_rotations_xyzw=m1.joint_rotations_xyzw.copy(),
        root_translations=(m1.root_translations + shift[:, 0, :]).astype(np.float32),
        parent_indices=list(m1.parent_indices),
        rest_local_positions=m1.rest_local_positions.copy(),
        fps=m1.fps,
        skeleton_convention=m1.skeleton_convention,
        smpl_betas=m1.smpl_betas.copy() if m1.smpl_betas is not None else None,
    )
    colliding_p1 = TrackedPersonMotion(
        track_id=1,
        label="Person_01",
        motion=colliding_m1,
        bbox_xyxy=aligned[1].bbox_xyxy.copy(),
        present_mask=aligned[1].present_mask.copy(),
    )

    # Measure thigh bone length before collision resolution
    thigh_before = np.linalg.norm(
        colliding_m1.joint_positions[:, 4, :] - colliding_m1.joint_positions[:, 1, :], axis=-1
    )
    resolved, adjustments = resolve_inter_person_collisions(
        [aligned[0], colliding_p1], min_torso_separation_m=0.45
    )
    assert adjustments > 0

    # Torso separation now >= 0.44 m across all frames, and bone length drift == 0
    c0 = 0.5 * (
        resolved[0].motion.joint_positions[:, 0, [0, 2]]
        + resolved[0].motion.joint_positions[:, 6, [0, 2]]
    )
    c1 = 0.5 * (
        resolved[1].motion.joint_positions[:, 0, [0, 2]]
        + resolved[1].motion.joint_positions[:, 6, [0, 2]]
    )
    sep_after = np.linalg.norm(c0 - c1, axis=-1)
    assert float(np.min(sep_after)) >= 0.44

    thigh_after = np.linalg.norm(
        resolved[1].motion.joint_positions[:, 4, :] - resolved[1].motion.joint_positions[:, 1, :],
        axis=-1,
    )
    np.testing.assert_allclose(thigh_after, thigh_before, atol=1e-5)


def test_multi_person_metrics_catch_midclip_id_switch_and_handle_global_yaw() -> None:
    """Multi-person evaluator handles global yaw cleanly AND catches mid-clip identity swaps."""
    trio = synthesize_multi_person_scene_gt("trio_wushu_formation", frame_count=40)
    gt_pos = [p.motion.joint_positions for p in trio.persons]

    # Permute order AND rotate entire predicted 3P scene by 115 degrees around Y
    ang = math.radians(115.0)
    rot_y = np.array(
        [
            [math.cos(ang), 0.0, math.sin(ang)],
            [0.0, 1.0, 0.0],
            [-math.sin(ang), 0.0, math.cos(ang)],
        ],
        dtype=np.float32,
    )
    pred_rotated = [gt_pos[2] @ rot_y.T, gt_pos[0] @ rot_y.T, gt_pos[1] @ rot_y.T]
    rep_ok = evaluate_multi_person_fidelity(pred_rotated, gt_pos, fps=30.0)
    assert rep_ok.gates_passed, f"Rotated 3P scene should pass: {rep_ok.gate_violations}"
    assert rep_ok.id_switch_count == 0
    assert rep_ok.matched_count == 3
    assert rep_ok.mean_pa_mpjpe_mm is not None and rep_ok.mean_pa_mpjpe_mm < 1e-2
    assert rep_ok.rel_pair_dist_err_mm is not None and rep_ok.rel_pair_dist_err_mm < 1e-2

    # Now intentionally swap Person 1 and Person 2 halfway through the clip (frame 20)
    swapped_1 = gt_pos[1].copy()
    swapped_2 = gt_pos[2].copy()
    swapped_1[20:] = gt_pos[2][20:]
    swapped_2[20:] = gt_pos[1][20:]
    _, idsw = match_multi_person_tracks([gt_pos[0], swapped_1, swapped_2], gt_pos)
    assert idsw >= 2

    rep_bad = evaluate_multi_person_fidelity([gt_pos[0], swapped_1, swapped_2], gt_pos, fps=30.0)
    assert not rep_bad.gates_passed
    assert any("id_switch_count" in v for v in rep_bad.gate_violations)


def test_extract_multi_person_fail_closed_and_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-person extraction fails closed with [EXIT 30] unless configured or allow_mock=True."""
    monkeypatch.delenv("DERVGEN_RECON_WORKER_MULTI_PERSON", raising=False)
    dummy_video = tmp_path / "spar.mp4"
    dummy_video.write_bytes(b"fake")

    with pytest.raises(RuntimeError, match=r"\[EXIT 30\]"):
        extract_multi_person_video_motion(
            dummy_video, config=MultiPersonExtractionConfig(allow_mock=False)
        )

    mock_res = extract_multi_person_video_motion(
        dummy_video, config=MultiPersonExtractionConfig(allow_mock=True)
    )
    assert mock_res.is_mock is True
    assert mock_res.person_count == 2

    reg = MultiPersonWorkerRegistry()
    reg.register(
        "gvhmr_multi_person",
        lambda _p, _c: synthesize_multi_person_scene_gt("trio_wushu_formation", frame_count=24),
    )
    reg_res = extract_multi_person_video_motion(
        dummy_video,
        config=MultiPersonExtractionConfig(allow_mock=False),
        registry=reg,
    )
    assert reg_res.is_mock is False
    assert reg_res.person_count == 3
