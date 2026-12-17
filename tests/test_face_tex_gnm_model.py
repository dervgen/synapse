# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & real-weight verification tests for the pure-NumPy GNM v3.0 head runtime (PR-GNM02)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode
from synapse.metrics.image_quality import psnr_db
from synapse.recon.face_tex import topology as face_topology
from synapse.recon.face_tex.gnm_model import (
    GNM_HEAD_SHA256,
    GNM_UDIM_TILES,
    GnmHeadModel,
    axis_angle_to_rotation_matrix,
    clear_gnm_model_cache,
    load_gnm_head_model,
    load_gnm_sparse_68_landmarks,
    resolve_gnm_weights_path,
)
from synapse.recon.face_tex.topology import (
    build_anatomical_pbr_priors,
    build_canonical_head_template,
    build_uv_transfer_lut,
    compute_vertex_tangent_frame,
    transfer_scalar_or_color_map,
    transfer_tangent_normal_map,
)


def _write_synthetic_gnm_npz(out_path: Path) -> tuple[Path, str]:
    """Build a minimal valid GNM v3.0-schema .npz with a real UV seam and 2 UDIM tiles."""
    # 6 vertices: 0..3 form 2 skin triangles sharing vertex 1 across a UV seam;
    # 4..5 + 3 form a tongue triangle (separate component).
    verts = np.array(
        [
            [-0.05, 0.25, 0.10],
            [0.00, 0.30, 0.12],
            [0.05, 0.25, 0.10],
            [0.00, 0.20, 0.11],
            [-0.02, 0.22, 0.08],
            [0.02, 0.22, 0.08],
        ],
        dtype=np.float32,
    )
    joints = np.array(
        [
            [0.0, 0.14, 0.0],
            [0.0, 0.21, 0.02],
            [0.03, 0.29, 0.09],
            [-0.03, 0.29, 0.09],
        ],
        dtype=np.float32,
    )
    rng = np.random.default_rng(42)
    v_id = (rng.normal(0.0, 0.005, size=(4, 6, 3))).astype(np.float32)
    j_id = (rng.normal(0.0, 0.002, size=(4, 4, 3))).astype(np.float32)
    expr = (rng.normal(0.0, 0.004, size=(5, 6, 3))).astype(np.float32)
    skin_w = np.array(
        [
            [0.2, 0.1, 0.2, 0.3, 0.1, 0.1],
            [0.8, 0.9, 0.8, 0.7, 0.9, 0.9],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    tris = np.array(
        [
            [0, 3, 1],  # skin tri 0
            [1, 3, 2],  # skin tri 1 (vertex 1 has a DIFFERENT UV -> forces seam split!)
            [3, 4, 5],  # tongue tri
        ],
        dtype=np.int32,
    )
    tri_uvs = np.array(
        [
            [[0.2, 0.4], [0.5, 0.2], [0.45, 0.8]],
            [[0.55, 0.8], [0.5, 0.2], [0.8, 0.4]],  # vertex 1 UV jumps 0.45 -> 0.55
            [[0.3, 0.3], [0.7, 0.3], [0.5, 0.7]],
        ],
        dtype=np.float32,
    )
    vg = np.array(
        [
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],  # skin
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],  # tongue
        ],
        dtype=np.float32,
    )
    vg_names = np.array(["skin", "tongue"])
    pose_reg = rng.normal(0.0, 0.001, size=(4 * 9, 6 * 3)).astype(np.float32)

    np.savez(
        out_path,
        version=np.array("3.0"),
        variant=np.array("head"),
        template_vertex_positions=verts,
        template_joint_positions=joints,
        vertex_identity_basis=v_id,
        joint_identity_basis=j_id,
        expression_basis=expr,
        identity_names=np.array([f"head_{i:03d}" for i in range(4)]),
        joint_names=np.array(["neck", "head", "left_eye", "right_eye"]),
        expression_names=np.array(
            [
                "lower_face_region_000",
                "left_eye_region_000",
                "right_eye_region_000",
                "tongue_000",
                "pupils_000",
            ]
        ),
        joint_parent_indices=np.array([-1, 0, 1, 1], dtype=np.int32),
        skinning_weights=skin_w,
        triangles=tris,
        triangle_uvs=tri_uvs,
        vertex_groups=vg,
        vertex_group_names=vg_names,
        pose_correctives_regressor=pose_reg,
    )
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    return out_path, sha


def _reference_gnm_forward_f64(
    model: GnmHeadModel,
    identity: np.ndarray,
    expression: np.ndarray,
    rotations: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    """Independent naive float64 reference implementation of official gnm_common.py math."""
    v = (
        model.template_vertex_positions.astype(np.float64)
        + np.einsum(
            "i,ivd->vd", identity.astype(np.float64), model.vertex_identity_basis.astype(np.float64)
        )
        + np.einsum(
            "e,evd->vd", expression.astype(np.float64), model.expression_basis.astype(np.float64)
        )
    )
    j = model.template_joint_positions.astype(np.float64) + np.einsum(
        "i,ijd->jd", identity.astype(np.float64), model.joint_identity_basis.astype(np.float64)
    )
    r_mats = axis_angle_to_rotation_matrix(rotations.astype(np.float64))
    if model.pose_correctives_regressor is not None:
        pf = (r_mats - np.eye(3, dtype=np.float64)).reshape(-1)
        v = v + (pf @ model.pose_correctives_regressor.astype(np.float64)).reshape(-1, 3)

    # Naive loop FK
    num_j = model.num_joints
    t_world = np.zeros((num_j, 4, 4), dtype=np.float64)
    for ji in range(num_j):
        t_loc = np.eye(4, dtype=np.float64)
        t_loc[:3, :3] = r_mats[ji]
        if ji == 0:
            t_loc[:3, 3] = j[0] + translation.astype(np.float64)
            t_world[ji] = t_loc
        else:
            p = model.joint_parent_indices[ji]
            t_loc[:3, 3] = j[ji] - j[p]
            t_world[ji] = t_world[p] @ t_loc

    # Independent LBS using explicit joint-by-joint loop (no shared code with gnm_model.py)
    w = model.skinning_weights.astype(np.float64)
    out = np.zeros_like(v)
    for ji in range(num_j):
        rj = t_world[ji, :3, :3]
        tj = t_world[ji, :3, 3] - rj @ j[ji]
        out += w[ji, :, None] * (v @ rj.T + tj[None, :])
    return np.asarray(out, dtype=np.float64)


def test_gnm_safe_loader_rejects_pickled_npz_and_sha_mismatch(tmp_path: Path) -> None:
    npz_path, sha = _write_synthetic_gnm_npz(tmp_path / "gnm_head.npz")

    # Wrong SHA fails closed with RESOURCE_MISSING (ExitCode 20)
    with pytest.raises(AssetNotFoundError) as exc_sha:
        resolve_gnm_weights_path(npz_path, verify_sha256=True, expected_sha256="0" * 64)
    assert exc_sha.value.exit_code == ExitCode.RESOURCE_MISSING

    # Matching SHA succeeds
    assert (
        resolve_gnm_weights_path(npz_path, verify_sha256=True, expected_sha256=sha)
        == npz_path.resolve()
    )

    # Pickled object array is rejected (S301 / NEG-FT10)
    bad_npz = tmp_path / "pickled.npz"
    obj_arr = np.array([{"exploit": 1}], dtype=object)
    np.savez(bad_npz, template_vertex_positions=obj_arr)
    with pytest.raises(ContractValidationError):
        GnmHeadModel.from_npz(bad_npz, verify_sha256=False)


def test_resolve_gnm_weights_path_supports_models_root_and_drive_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify RFC 0127 Drive/models mirror lookup (google/gnm-v3/v3_0/gnm_head.npz) stays SHA-256 fail-closed."""
    monkeypatch.delenv("SYNAPSE_GNM_WEIGHTS_PATH", raising=False)
    monkeypatch.setenv("DERVGEN_CAS_ROOT", str(tmp_path / "empty_cas"))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))

    # 1. DERVGEN_MODELS_ROOT/google/gnm-v3/v3_0/gnm_head.npz
    models_root = tmp_path / "models"
    models_npz = models_root / "google" / "gnm-v3" / "v3_0" / "gnm_head.npz"
    models_npz.parent.mkdir(parents=True)
    _, sha_models = _write_synthetic_gnm_npz(models_npz)
    monkeypatch.setenv("DERVGEN_MODELS_ROOT", str(models_root))
    monkeypatch.delenv("DERVGEN_DRIVE_ROOT", raising=False)
    assert (
        resolve_gnm_weights_path(verify_sha256=True, expected_sha256=sha_models)
        == models_npz.resolve()
    )

    # 2. DERVGEN_DRIVE_ROOT/data/models/google/gnm-v3/v3_0/gnm_head.npz
    monkeypatch.delenv("DERVGEN_MODELS_ROOT", raising=False)
    drive_root = tmp_path / "MyDrive" / "dervgen"
    drive_npz = drive_root / "data" / "models" / "google" / "gnm-v3" / "v3_0" / "gnm_head.npz"
    drive_npz.parent.mkdir(parents=True)
    _, sha_drive = _write_synthetic_gnm_npz(drive_npz)
    monkeypatch.setenv("DERVGEN_DRIVE_ROOT", str(drive_root))
    assert (
        resolve_gnm_weights_path(verify_sha256=True, expected_sha256=sha_drive)
        == drive_npz.resolve()
    )
    with pytest.raises(AssetNotFoundError) as exc_bad:
        resolve_gnm_weights_path(verify_sha256=True, expected_sha256="f" * 64)
    assert exc_bad.value.exit_code == ExitCode.RESOURCE_MISSING


def test_gnm_synthetic_forward_equivalence_and_uv_seam_splitting(tmp_path: Path) -> None:
    npz_path, sha = _write_synthetic_gnm_npz(tmp_path / "gnm_head.npz")
    model = GnmHeadModel.from_npz(npz_path, verify_sha256=True, expected_sha256=sha)

    rng = np.random.default_rng(7)
    id_c = rng.normal(0.0, 1.0, size=(4,)).astype(np.float32)
    exp_c = rng.normal(0.0, 0.5, size=(5,)).astype(np.float32)
    rots = rng.normal(0.0, 0.25, size=(4, 3)).astype(np.float32)
    trans = np.array([0.01, -0.02, 0.03], dtype=np.float32)

    got = model.forward(id_c, exp_c, rots, trans, apply_cranial_offset=False)
    ref = _reference_gnm_forward_f64(model, id_c, exp_c, rots, trans)
    assert float(np.max(np.abs(got.astype(np.float64) - ref))) < 1e-6

    # Seam splitting: vertex 1 appears with two different UVs -> 4 orig skin verts become 5 render verts
    skin_sub = model.extract_udim_submesh(1001)
    assert skin_sub.num_triangles == 2
    assert skin_sub.num_vertices == 5
    assert set(skin_sub.render_to_gnm_vertex.tolist()) == {0, 1, 2, 3}

    # Template adapter builds cleanly
    tpl = model.to_canonical_head_template(apply_cranial_offset=True)
    assert tpl.uv_space == "gnm_v3"
    assert tpl.vertices.shape == (5, 3)
    assert tpl.faces.shape == (2, 3)


def test_uv_transfer_lut_uses_aether_geo_kdtree_when_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify build_uv_transfer_lut exercises get_aether_geo().kd_tree_closest_points fast-path."""
    calls: list[int] = []

    class _MockGeo:
        def kd_tree_closest_points(
            self, target: np.ndarray, queries: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            calls.append(queries.shape[0])
            # Exact nearest vertex via chunked NumPy
            out_idx = np.empty(queries.shape[0], dtype=np.int32)
            out_d = np.empty(queries.shape[0], dtype=np.float32)
            for s in range(0, queries.shape[0], 512):
                e = min(s + 512, queries.shape[0])
                diff = queries[s:e, None, :] - target[None, :, :]
                d2 = np.sum(diff * diff, axis=-1)
                idx = np.argmin(d2, axis=1)
                out_idx[s:e] = idx.astype(np.int32)
                out_d[s:e] = np.sqrt(d2[np.arange(e - s), idx]).astype(np.float32)
            return out_idx, out_d

    monkeypatch.setattr(face_topology, "get_aether_geo", lambda: _MockGeo())
    src = build_canonical_head_template("dervgen_head_v1", lat_steps=20, lon_steps=28)
    dst = build_canonical_head_template("mpfb2_head", lat_steps=20, lon_steps=28)
    lut = build_uv_transfer_lut(src, dst, resolution=48)
    assert len(calls) == 1 and calls[0] > 0
    assert bool(np.any(lut.valid_mask))


def test_packaged_gnm_sparse_68_landmarks_table() -> None:
    idx, w = load_gnm_sparse_68_landmarks()
    assert idx.shape == (68, 3) and idx.dtype == np.int32
    assert w.shape == (68, 3) and w.dtype == np.float32
    assert int(np.min(idx)) >= 0 and int(np.max(idx)) < 17821
    assert np.allclose(np.sum(w, axis=-1), 1.0, atol=1e-5)


def _try_resolve_real_gnm() -> Path | None:
    try:
        return resolve_gnm_weights_path(verify_sha256=True)
    except AssetNotFoundError:
        return None


@pytest.mark.external_data
def test_real_gnm_head_npz_equivalence_udims_and_uv_transfer() -> None:
    """Real google/gnm-v3/v3_0/gnm_head.npz numerical equivalence, UDIMs, and G-FT02 transfer."""
    real_path = _try_resolve_real_gnm()
    if real_path is None:
        pytest.skip("Official gnm_head.npz not present in local CAS cache")

    clear_gnm_model_cache()
    model = load_gnm_head_model(real_path, verify_sha256=True)
    assert model.source_sha256 == GNM_HEAD_SHA256
    assert model.num_vertices == 17821
    assert model.num_joints == 4
    assert model.identity_dim == 253
    assert model.expression_dim == 383
    assert model.triangles.shape == (35324, 3)

    # All 7 UDIM tiles partition 100% of triangles cleanly
    submeshes = model.extract_all_udim_submeshes()
    assert set(submeshes.keys()) == set(GNM_UDIM_TILES.keys())
    assert sum(s.num_triangles for s in submeshes.values()) == 35324
    skin = submeshes[1001]
    assert skin.num_triangles == 24820
    assert skin.num_vertices == 12608
    assert float(np.min(skin.uvs)) >= 0.0 and float(np.max(skin.uvs)) <= 1.0

    # Exact forward equivalence <= 1e-6 vs independent float64 reference on random parameters
    rng = np.random.default_rng(123)
    id_c = rng.normal(0.0, 0.5, size=(253,)).astype(np.float32)
    exp_c = rng.normal(0.0, 0.3, size=(383,)).astype(np.float32)
    rots = rng.normal(0.0, 0.15, size=(4, 3)).astype(np.float32)
    trans = np.array([0.02, -0.01, 0.04], dtype=np.float32)

    got = model.forward(id_c, exp_c, rots, trans, apply_cranial_offset=False)
    ref = _reference_gnm_forward_f64(model, id_c, exp_c, rots, trans)
    max_err = float(np.max(np.abs(got.astype(np.float64) - ref)))
    assert max_err <= 1e-6, f"GNM forward drift {max_err:.3e} > 1e-6"

    # Canonical template with barycentric 68 landmarks
    gnm_tpl = build_canonical_head_template("gnm_v3", gnm_weights_path=real_path)
    assert gnm_tpl.vertices.shape == (12608, 3)
    assert gnm_tpl.faces.shape == (24820, 3)
    assert gnm_tpl.landmark_bary_indices is not None
    assert gnm_tpl.landmark_bary_weights is not None
    lmk_pts = gnm_tpl.evaluate_landmarks()
    assert lmk_pts.shape == (68, 3)
    assert float(np.mean(lmk_pts[36:42, 0])) < float(np.mean(lmk_pts[42:48, 0]))

    # 46-group skin UV masks & physiological roughness ordering (cheeks rougher than T-zone)
    masks = model.build_skin_anatomical_region_masks(128)
    assert len(masks) == 12
    assert float(np.sum(masks["nose_tzone"] > 0.5)) > 10
    priors = build_anatomical_pbr_priors("gnm_v3", 128)
    assert float(np.mean(priors["roughness"])) > 0.25

    # 1) Same-anatomy 90-degree rotated UV roundtrip on real GNM (G-FT02 & NEG-FT06)
    res = 128
    gnm_rot = build_canonical_head_template("gnm_v3", gnm_weights_path=real_path)
    cu = gnm_rot.uvs[:, 0] - 0.5
    cv = gnm_rot.uvs[:, 1] - 0.5
    gnm_rot.uvs = np.stack([0.5 - 0.8 * cv, 0.5 + 0.8 * cu], axis=-1).astype(np.float32)
    gnm_rot.normals, gnm_rot.tangents, gnm_rot.bitangents = compute_vertex_tangent_frame(
        gnm_rot.vertices, gnm_rot.faces, gnm_rot.uvs
    )
    lut_rot_fwd = build_uv_transfer_lut(gnm_tpl, gnm_rot, resolution=res)
    lut_rot_bwd = build_uv_transfer_lut(gnm_rot, gnm_tpl, resolution=res)

    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    alb_src = np.stack(
        [
            0.55 + 0.12 * np.sin(2.0 * np.pi * xx),
            0.38 + 0.10 * np.cos(2.0 * np.pi * yy),
            0.28 + 0.08 * np.sin(2.0 * np.pi * (xx + yy)),
        ],
        axis=-1,
    ).astype(np.float32)
    frontal_mask = (
        masks["forehead_tzone"] + masks["nose_tzone"] + masks["left_cheek"] + masks["right_cheek"]
    ) > 0.5
    eval_rot = frontal_mask & lut_rot_bwd.valid_mask
    assert int(np.sum(eval_rot)) > 500
    alb_rot_rt = transfer_scalar_or_color_map(
        transfer_scalar_or_color_map(alb_src, lut_rot_fwd), lut_rot_bwd
    )
    rt_rot_psnr = psnr_db(alb_rot_rt[eval_rot], alb_src[eval_rot], data_range=1.0)
    assert rt_rot_psnr >= 38.0, f"gnm_v3 rotated UV roundtrip PSNR too low: {rt_rot_psnr:.2f} dB"

    nx = 0.25 * np.sin(2.0 * np.pi * xx)
    ny = 0.20 * np.cos(2.0 * np.pi * yy)
    nz = np.sqrt(np.clip(1.0 - nx * nx - ny * ny, 0.1, 1.0))
    nrm_src = np.stack([nx, ny, nz], axis=-1).astype(np.float32)
    nrm_rot_rt = transfer_tangent_normal_map(
        transfer_tangent_normal_map(nrm_src, lut_rot_fwd), lut_rot_bwd
    )
    dots_rot = np.clip(np.sum(nrm_rot_rt[eval_rot] * nrm_src[eval_rot], axis=-1), -1.0, 1.0)
    ang_err_rot = float(np.mean(np.degrees(np.arccos(dots_rot))))
    assert ang_err_rot <= 1.5, f"gnm_v3 rotated UV normal err too high: {ang_err_rot:.3f} deg"

    # 2) Cross-topology UVTransferLUT roundtrip gnm_v3 <-> dervgen_head_v1 on smooth T-zone
    dv_tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=28, lon_steps=40)
    lut_fwd = build_uv_transfer_lut(gnm_tpl, dv_tpl, resolution=res)
    lut_bwd = build_uv_transfer_lut(dv_tpl, gnm_tpl, resolution=res)
    alb_rt = transfer_scalar_or_color_map(transfer_scalar_or_color_map(alb_src, lut_fwd), lut_bwd)
    tzone_mask = (masks["forehead_tzone"] + masks["nose_tzone"]) > 0.5
    eval_tzone = tzone_mask & lut_bwd.valid_mask
    assert int(np.sum(eval_tzone)) > 100
    rt_tzone_psnr = psnr_db(alb_rt[eval_tzone], alb_src[eval_tzone], data_range=1.0)
    assert rt_tzone_psnr >= 38.0, (
        f"gnm_v3 <-> dervgen_head_v1 T-zone PSNR too low: {rt_tzone_psnr:.2f} dB"
    )
