# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0080 PR-EX02: 21/24-pt landmarks, multi-atlas masks, TPS & UV fusion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from synapse.errors import BackendUnavailableError
from synapse.recon.skin_detail.extremity_align import (
    MultiViewCameraSpec,
    align_extremity_dual_pose_piecewise_tps,
    fuse_multiview_extremity_uv,
)
from synapse.recon.skin_detail.extremity_ingest import (
    Foot24Landmarks,
    Hand21Landmarks,
    build_extremity_region_mask_atlases,
    canonical_foot_24_landmarks,
    canonical_hand_21_landmarks,
    load_extremity_landmarks_json,
)


def test_hand21_and_foot24_landmarks_validation_and_json_roundtrip(tmp_path: Path) -> None:
    hand_neu = canonical_hand_21_landmarks("l", "neutral")
    hand_flx = canonical_hand_21_landmarks("l", "flexed")
    assert hand_neu.as_array().shape == (21, 2)
    assert len(hand_neu.to_named_dict()) == 21
    assert not np.allclose(hand_neu.as_array(), hand_flx.as_array())

    foot_neu = canonical_foot_24_landmarks("r", "neutral")
    foot_flx = canonical_foot_24_landmarks("r", "flexed")
    assert foot_neu.as_array().shape == (24, 2)
    assert len(foot_neu.to_named_dict()) == 24
    assert not np.allclose(foot_neu.as_array(), foot_flx.as_array())

    lm_path = tmp_path / "foot_lm.json"
    lm_path.write_text(
        json.dumps(
            {
                "side": "r",
                "neutral": [list(p) for p in foot_neu.points_uv],
                "flexed": [list(p) for p in foot_flx.points_uv],
            }
        ),
        encoding="utf-8",
    )
    loaded_neu, loaded_flx = load_extremity_landmarks_json(lm_path, "foot_ankle", side="r")
    assert isinstance(loaded_neu, Foot24Landmarks)
    assert isinstance(loaded_flx, Foot24Landmarks)
    assert np.allclose(loaded_neu.as_array(), foot_neu.as_array())

    with pytest.raises(ValidationError):
        Hand21Landmarks(points_uv=[(0.5, 0.5)] * 10)
    with pytest.raises(ValidationError):
        Foot24Landmarks(points_uv=[(1.5, 0.5)] * 24)


def test_region_mask_atlases_are_non_overlapping_and_anatomically_partitioned() -> None:
    hand_masks = build_extremity_region_mask_atlases(
        height=96, width=96, domain="hand_full", side="l"
    )
    assert len(hand_masks.region_mask_atlases) == 5
    total_hand = sum(np.sum(a, axis=-1) for a in hand_masks.region_mask_atlases)
    assert float(np.max(total_hand)) <= 1.0 + 1e-4
    assert float(np.max(hand_masks.glabrous_mask)) > 0.8
    assert float(np.max(hand_masks.nail_plate_mask)) > 0.8
    assert float(np.max(hand_masks.dorsum_mask)) > 0.6

    foot_masks = build_extremity_region_mask_atlases(
        height=96, width=96, domain="foot_ankle", side="l"
    )
    assert len(foot_masks.region_mask_atlases) == 4
    total_foot = sum(np.sum(a, axis=-1) for a in foot_masks.region_mask_atlases)
    assert float(np.max(total_foot)) <= 1.0 + 1e-4
    assert float(np.max(foot_masks.callus_mask)) > 0.8
    assert float(np.max(foot_masks.tendon_mask)) > 0.8
    assert float(np.max(foot_masks.nail_plate_mask)) > 0.8


def test_piecewise_tps_prevents_cross_finger_ghosting_under_large_flexion() -> None:
    h, w = 128, 128
    neu_lm = canonical_hand_21_landmarks("l", "neutral").as_array()
    flx_lm = neu_lm.copy()
    # Strongly flex ONLY the index finger (landmarks 5..8) while keeping middle finger (9..12) fixed.
    flx_lm[6, 1] += 0.04
    flx_lm[7, 1] += 0.08
    flx_lm[8, 1] += 0.12

    # Paint a bright marker at flexed index tip and a distinct marker at stationary middle PIP.
    uu, vv = np.meshgrid(
        np.linspace(0.0, 1.0, w, dtype=np.float32),
        np.linspace(0.0, 1.0, h, dtype=np.float32),
    )
    flx_img = np.zeros((h, w, 3), dtype=np.float32)
    flx_img[..., 0] = np.exp(
        -0.5 * (((uu - flx_lm[8, 0]) / 0.025) ** 2 + ((vv - flx_lm[8, 1]) / 0.025) ** 2)
    )
    flx_img[..., 1] = np.exp(
        -0.5 * (((uu - neu_lm[10, 0]) / 0.025) ** 2 + ((vv - neu_lm[10, 1]) / 0.025) ** 2)
    )

    res = align_extremity_dual_pose_piecewise_tps(flx_img, neu_lm, flx_lm, domain="hand_full")
    assert res.segment_count == 6
    assert res.max_landmark_error_uv < 0.015

    # Red marker from flexed index tip must land at neutral index tip!
    idx_tip_x = round(float(neu_lm[8, 0]) * (w - 1))
    idx_tip_y = round(float(neu_lm[8, 1]) * (h - 1))
    assert float(res.warped_image[idx_tip_y, idx_tip_x, 0]) > 0.75

    # Green marker on stationary middle finger must remain unshifted with zero ghosting!
    mid_pip_x = round(float(neu_lm[10, 0]) * (w - 1))
    mid_pip_y = round(float(neu_lm[10, 1]) * (h - 1))
    assert float(res.warped_image[mid_pip_y, mid_pip_x, 1]) > 0.85
    assert float(res.warped_image[mid_pip_y, mid_pip_x, 0]) < 0.05

    # Also verify 24-landmark foot piecewise alignment runs with 7 segments.
    foot_neu = canonical_foot_24_landmarks("l", "neutral").as_array()
    foot_flx = canonical_foot_24_landmarks("l", "flexed").as_array()
    foot_res = align_extremity_dual_pose_piecewise_tps(
        flx_img, foot_neu, foot_flx, domain="foot_ankle"
    )
    assert foot_res.segment_count == 7
    assert foot_res.warped_image.shape == (h, w, 3)


def test_multiview_uv_fusion_zbuffer_grazing_and_neg_ex07_strict_native(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h_uv, w_uv = 32, 32
    uu, vv = np.meshgrid(
        np.linspace(-0.04, 0.04, w_uv, dtype=np.float64),
        np.linspace(-0.04, 0.04, h_uv, dtype=np.float64),
    )
    # Build two-sheet UV layout: top half is front surface (z=0.0), bottom half is occluded behind it (z=-0.03).
    uv_pos = np.zeros((h_uv, w_uv, 3), dtype=np.float64)
    uv_pos[..., 0] = uu
    uv_pos[..., 1] = vv
    uv_pos[h_uv // 2 :, :, 1] = vv[: h_uv // 2, :]  # overlaps top half in image projection
    uv_pos[h_uv // 2 :, :, 2] = -0.03  # behind front layer

    uv_nrm = np.zeros((h_uv, w_uv, 3), dtype=np.float64)
    uv_nrm[..., 2] = 1.0  # facing +Z

    # Front camera at z = +0.50 looking along -Z -> world-to-cam has R=diag(1,-1,-1), t=(0,0,0.50).
    k_mat = np.array([[400.0, 0.0, 32.0], [0.0, 400.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ext_front = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0.50],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    # Oblique camera rotated ~60 deg around Y (grazing angle should carry lower weight).
    theta = np.radians(60.0)
    c, s = float(np.cos(theta)), float(np.sin(theta))
    r_oblique = np.array([[c, 0.0, s], [0.0, -1.0, 0.0], [s, 0.0, -c]], dtype=np.float64)
    cam_oblique_pos = np.array([0.50 * s, 0.0, 0.50 * c], dtype=np.float64)
    ext_oblique = np.eye(4, dtype=np.float64)
    ext_oblique[:3, :3] = r_oblique
    ext_oblique[:3, 3] = -(r_oblique @ cam_oblique_pos)

    img_front = np.full((64, 64, 3), [0.80, 0.60, 0.50], dtype=np.float32)
    img_oblique = np.full((64, 64, 3), [0.20, 0.20, 0.80], dtype=np.float32)

    views = [
        MultiViewCameraSpec("front", img_front, ext_front, k_mat),
        MultiViewCameraSpec("oblique", img_oblique, ext_oblique, k_mat),
    ]
    res1 = fuse_multiview_extremity_uv(
        views=views,
        uv_positions_3d=uv_pos,
        uv_normals_3d=uv_nrm,
        grazing_gamma=2.0,
        depth_tolerance_m=0.005,
        strict_native=False,
    )
    res2 = fuse_multiview_extremity_uv(
        views=views,
        uv_positions_3d=uv_pos,
        uv_normals_3d=uv_nrm,
        grazing_gamma=2.0,
        depth_tolerance_m=0.005,
        strict_native=False,
    )
    assert np.array_equal(res1.fused_rgb, res2.fused_rgb)
    # Front surface is covered and dominated by front view (cos^2(0)=1.0 vs cos^2(60)=0.25 -> 80/20 blend).
    front_rgb = res1.fused_rgb[: h_uv // 2][res1.coverage_mask[: h_uv // 2]]
    assert front_rgb.shape[0] > 0
    assert float(np.mean(front_rgb[:, 0])) > 0.62
    # Occluded back surface has lower coverage than front layer because front occludes it in Z-buffer.
    assert int(np.sum(res1.coverage_mask[h_uv // 2 :])) < int(
        np.sum(res1.coverage_mask[: h_uv // 2])
    )

    # NEG-EX07: strict_native=True with missing aether_geo MUST raise BackendUnavailableError (exit 30).
    monkeypatch.setattr("synapse.recon.skin_detail.extremity_align.get_aether_geo", lambda: None)
    with pytest.raises(BackendUnavailableError, match="NEG-EX07") as exc_info:
        fuse_multiview_extremity_uv(
            views=views,
            uv_positions_3d=uv_pos,
            uv_normals_3d=uv_nrm,
            strict_native=True,
        )
    assert int(exc_info.value.exit_code) == 30
