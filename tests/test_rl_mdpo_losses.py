"""Unit tests for PR-RL01: M-DPO mask extraction, projection, Hausdorff, and DPO loss variants."""

from __future__ import annotations

import math
from unittest import mock

import numpy as np
import pytest
from synapse.bridge.aether_bridge import native_compute_hausdorff
from synapse.fgpp.frame import CameraParams
from synapse.metrics.roundtrip import hausdorff_mm
from synapse.recon.geometry.metrics import (
    compute_boundary_edge_ratio,
    extract_defect_face_mask,
    project_face_mask_to_frames,
)
from synapse.training.losses import (
    DiffusionDPOLoss,
    _align_mask_for_loss,
    diffusion_dpo_loss,
)

torch = pytest.importorskip("torch")


def _tetrahedron() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 1, 3],
            [1, 2, 3],
            [2, 0, 3],
        ],
        dtype=np.int64,
    )
    return verts, faces


def test_compute_boundary_edge_ratio() -> None:
    verts, closed_faces = _tetrahedron()
    assert compute_boundary_edge_ratio(verts, closed_faces) == pytest.approx(0.0)

    single_tri = np.array([[0, 1, 2]], dtype=np.int64)
    assert compute_boundary_edge_ratio(verts[:3], single_tri) == pytest.approx(1.0)
    assert compute_boundary_edge_ratio(verts, np.zeros((0, 3), dtype=np.int64)) == 0.0


def test_extract_defect_face_mask_clean_and_defects() -> None:
    verts, clean_faces = _tetrahedron()
    clean_res = extract_defect_face_mask(verts, clean_faces)
    assert clean_res["face_mask"].shape == (4,)
    assert not np.any(clean_res["face_mask"])
    assert len(clean_res["defect_faces"]) == 0
    assert clean_res["summary"]["defect_ratio"] == pytest.approx(0.0)

    # 1) Degenerate face (collinear vertices)
    v_deg = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    f_deg = np.array([[0, 1, 2], [0, 1, 3]], dtype=np.int64)
    deg_res = extract_defect_face_mask(v_deg, f_deg, include_boundary_faces=False)
    assert 0 in deg_res["reasons"]["degenerate"]
    assert bool(deg_res["face_mask"][0]) is True

    # 2) Non-manifold edge shared by 3 faces
    v_nm = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    f_nm = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]], dtype=np.int64)
    nm_res = extract_defect_face_mask(v_nm, f_nm, include_boundary_faces=False)
    assert set(nm_res["reasons"]["non_manifold"]) == {0, 1, 2}

    # 3) Pinched bowtie non-manifold vertex (two disconnected triangles meeting at vertex 0)
    v_bt = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.5, 0.0],
            [1.0, -0.5, 0.0],
            [-1.0, 0.5, 0.0],
            [-1.0, -0.5, 0.0],
        ],
        dtype=np.float64,
    )
    f_bt = np.array([[0, 1, 2], [0, 3, 4]], dtype=np.int64)
    bt_res = extract_defect_face_mask(
        v_bt, f_bt, check_intersections=False, include_boundary_faces=False
    )
    assert set(bt_res["reasons"]["non_manifold"]) == {0, 1}

    # 4) Self-intersecting crossing triangles
    v_si = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -0.5, -1.0],
            [0.0, -0.5, 1.0],
            [0.0, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    f_si = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int64)
    si_res = extract_defect_face_mask(v_si, f_si, include_boundary_faces=False)
    assert set(si_res["reasons"]["self_intersecting"]) == {0, 1}

    # 5) Open boundary toggle
    open_res = extract_defect_face_mask(v_bt, f_bt[:1], include_boundary_faces=True)
    assert open_res["reasons"]["open_boundary"] == [0]


def test_project_face_mask_to_frames_occlusion() -> None:
    # Camera at origin looking along -Z with 32x32 image
    cam = CameraParams(
        fx=32.0,
        fy=32.0,
        cx=16.0,
        cy=16.0,
        width=32,
        height=32,
        view_matrix=np.eye(4, dtype=np.float64),
        z_near=0.1,
        z_far=100.0,
    )
    # Front small quad at z=-2 (non-defect), back large quad at z=-4 (defect=True)
    verts = np.array(
        [
            # Front non-defect quad [-0.4, 0.4] at z=-2
            [-0.4, -0.4, -2.0],
            [0.4, -0.4, -2.0],
            [0.4, 0.4, -2.0],
            [-0.4, 0.4, -2.0],
            # Back defect quad [-2.5, 2.5] at z=-4
            [-2.5, -2.5, -4.0],
            [2.5, -2.5, -4.0],
            [2.5, 2.5, -4.0],
            [-2.5, 2.5, -4.0],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
        ],
        dtype=np.int64,
    )
    face_mask = np.array([False, True], dtype=bool)
    proj = project_face_mask_to_frames(verts, faces, face_mask, [cam])
    assert proj.shape == (1, 32, 32)
    assert proj.dtype == np.float32
    # Center is occluded by front non-defect face -> 0.0
    assert proj[0, 16, 16] == 0.0
    # Corners/border see the larger back defect face -> 1.0
    assert proj[0, 4, 4] == 1.0

    empty = project_face_mask_to_frames(verts, faces, face_mask, [], width=16, height=16)
    assert empty.shape == (0, 16, 16)


def test_hausdorff_mm_fallback_and_native() -> None:
    pts_a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    pts_b = np.array([[0.0, 0.0, 0.0], [1.02, 0.0, 0.0]], dtype=np.float64)
    with mock.patch("synapse.bridge.aether_bridge.get_aether_metrics", return_value=None):
        assert native_compute_hausdorff(pts_a, pts_b) is None
        hd = hausdorff_mm(pts_a, pts_b)
        assert hd == pytest.approx(20.0, abs=1e-6)
    assert math.isnan(hausdorff_mm(np.zeros((0, 3)), pts_b))

    fake_mod = mock.MagicMock()
    fake_mod.compute_chamfer_hausdorff.return_value = {
        "valid": True,
        "chamfer_mm": 1.25,
        "hausdorff_mm": 42.5,
    }
    with mock.patch("synapse.bridge.aether_bridge.get_aether_metrics", return_value=fake_mod):
        assert native_compute_hausdorff(pts_a, pts_b) == pytest.approx(42.5)
        assert hausdorff_mm(pts_a, pts_b) == pytest.approx(42.5)


def test_align_mask_for_loss_token_and_video_shapes() -> None:
    tok_target = torch.zeros((2, 16, 64))
    tok_mask = torch.ones((2, 16))
    aligned = _align_mask_for_loss(tok_mask, tok_target, torch)
    assert aligned.shape == (2, 16, 1)

    vid_target = torch.zeros((2, 4, 3, 8, 8))
    vid_mask = torch.ones((2, 3, 8, 8))
    assert _align_mask_for_loss(vid_mask, vid_target, torch).shape == (2, 1, 3, 8, 8)
    spat_mask = torch.ones((2, 16, 16))
    assert _align_mask_for_loss(spat_mask, vid_target, torch).shape == (2, 1, 1, 8, 8)


def test_diffusion_dpo_loss_variants_and_numpy_parity() -> None:
    rng = np.random.default_rng(7)
    shape = (2, 2, 4, 8, 8)
    tw_np = rng.normal(size=shape).astype(np.float32)
    tl_np = rng.normal(size=shape).astype(np.float32)
    vrw_np = tw_np + 0.1 * rng.normal(size=shape).astype(np.float32)
    vrl_np = tl_np + 0.1 * rng.normal(size=shape).astype(np.float32)
    vtw_np = tw_np + 0.05 * rng.normal(size=shape).astype(np.float32)
    vtl_np = tl_np + 0.25 * rng.normal(size=shape).astype(np.float32)

    loss_fn = DiffusionDPOLoss(beta=50.0, background_weight=0.05)

    v_tw = torch.tensor(vtw_np, requires_grad=True)
    v_tl = torch.tensor(vtl_np, requires_grad=True)
    v_rw = torch.tensor(vrw_np)
    v_rl = torch.tensor(vrl_np)
    t_w = torch.tensor(tw_np)
    t_l = torch.tensor(tl_np)

    # Standard parity + ln(2) identity when policy == ref
    eq_loss = loss_fn(v_rw, v_rl, v_rw, v_rl, t_w, t_l)
    assert float(eq_loss.item()) == pytest.approx(math.log(2.0), abs=1e-5)

    # M-DPO gradient focus inside mask
    mask_np = np.zeros((2, 4, 8, 8), dtype=np.float32)
    mask_np[:, :, :4, :4] = 1.0
    m_loss = loss_fn(v_tw, v_tl, v_rw, v_rl, t_w, t_l, mask=mask_np, background_weight=0.05)
    m_loss.backward()
    assert v_tw.grad is not None
    fg_grad = float(v_tw.grad[:, :, :, :4, :4].abs().mean().item())
    bg_grad = float(v_tw.grad[:, :, :, 4:, 4:].abs().mean().item())
    assert fg_grad > bg_grad * 5.0
    np_m_loss = diffusion_dpo_loss(
        vtw_np,
        vtl_np,
        vrw_np,
        vrl_np,
        beta=50.0,
        target_w=tw_np,
        target_l=tl_np,
        mask=mask_np,
        background_weight=0.05,
    )
    assert float(m_loss.item()) == pytest.approx(np_m_loss, abs=1e-4)

    # LocalDPO region_masks parity
    r1 = np.zeros((2, 4, 8, 8), dtype=np.float32)
    r1[:, :, :3, :3] = 1.0
    r2 = np.zeros((2, 4, 8, 8), dtype=np.float32)
    r2[:, :, 4:, 4:] = 1.0
    loc_loss = loss_fn(
        v_tw.detach(),
        v_tl.detach(),
        v_rw,
        v_rl,
        t_w,
        t_l,
        region_masks=[r1, r2],
        background_weight=0.05,
    )
    np_loc_loss = diffusion_dpo_loss(
        vtw_np,
        vtl_np,
        vrw_np,
        vrl_np,
        beta=50.0,
        target_w=tw_np,
        target_l=tl_np,
        region_masks=[r1, r2],
        background_weight=0.05,
    )
    assert float(loc_loss.item()) == pytest.approx(np_loc_loss, abs=1e-4)

    # DenseDPO segment_weights: uniform [+1, +1], zero segment stops gradient, negative reverses
    v_tw_d = torch.tensor(vtw_np, requires_grad=True)
    v_tl_d = torch.tensor(vtl_np, requires_grad=True)
    seg_w = np.array([1.0, 0.0, -1.0, 1.0], dtype=np.float32)
    dense_loss = loss_fn(v_tw_d, v_tl_d, v_rw, v_rl, t_w, t_l, segment_weights=seg_w)
    dense_loss.backward()
    assert v_tw_d.grad is not None
    # Segment index 1 has weight 0.0 -> zero gradient on frame t=1!
    assert float(v_tw_d.grad[:, :, 1, :, :].abs().max().item()) == pytest.approx(0.0, abs=1e-7)
    np_dense_loss = diffusion_dpo_loss(
        vtw_np,
        vtl_np,
        vrw_np,
        vrl_np,
        beta=50.0,
        target_w=tw_np,
        target_l=tl_np,
        segment_weights=seg_w,
    )
    assert float(dense_loss.item()) == pytest.approx(np_dense_loss, abs=1e-4)

    # Verify negative polarity reverses preference ordering on that segment
    pref_flip_l = t_l.clone()
    pos_flip = loss_fn(
        v_tw.detach(), pref_flip_l, v_rw, v_rl, t_w, t_l, segment_weights=[1.0, 1.0, 1.0, 1.0]
    )
    neg_flip = loss_fn(
        v_tw.detach(), pref_flip_l, v_rw, v_rl, t_w, t_l, segment_weights=[-1.0, -1.0, -1.0, -1.0]
    )
    assert float(neg_flip.item()) != pytest.approx(float(pos_flip.item()), abs=1e-3)
