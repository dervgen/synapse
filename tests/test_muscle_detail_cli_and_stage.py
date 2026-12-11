# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI & JobBundle Stage #38 tests for SYN-RFC-0081 (PR-MR04)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
from synapse.cli import main as cli_main
from synapse.mocap._fk_math import _quat_axis_angle_xyzw
from synapse.mocap.rig_spec import HUMANOID_SKELETON_SPEC
from synapse.pipeline.bundle_worker import _STAGE_HANDLERS, BundleManifest
from synapse.pipeline.stages import handle_muscle_detail_recon  # noqa: F401
from synapse.recon.muscle_detail.contracts import MuscleFiberSpec, TissueZoneId
from synapse.recon.muscle_detail.forward_kernel import (
    compute_signed_mesh_volume,
    deform_vertices_multi_fiber,
)
from synapse.recon.muscle_detail.muscle_ingest import (
    build_humanoid_rest_skeleton,
    compute_lbs_mesh,
)


def _write_dual_arm_npz(root: Path) -> tuple[Path, Path]:
    o = np.array([0.18, 1.44, 0.02], dtype=np.float64)
    ins = np.array([0.42, 1.44, 0.02], dtype=np.float64)
    axis = ins - o
    radius = 0.052
    n_rings, n_seg = 14, 18
    verts = []
    for r in range(n_rings):
        c = o + (r / float(n_rings - 1)) * axis
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / float(n_seg)
            verts.append(c + np.array([0.0, radius * math.cos(ang), radius * math.sin(ang)]))
    c0, c1 = len(verts), len(verts) + 1
    verts.extend([o.copy(), ins.copy()])
    faces = []
    for r in range(n_rings - 1):
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            a, b = r * n_seg + s, r * n_seg + sn
            c_idx, d_idx = (r + 1) * n_seg + s, (r + 1) * n_seg + sn
            faces.extend([(a, c_idx, b), (b, c_idx, d_idx)])
    top = (n_rings - 1) * n_seg
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        faces.extend([(c0, s, sn), (c1, top + sn, top + s)])
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if compute_signed_mesh_volume(v_arr, f_arr) < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]

    n_joints = len(HUMANOID_SKELETON_SPEC)
    rel_rots = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n_joints, 1))
    flx_rots = rel_rots.copy()
    flx_rots[11] = _quat_axis_angle_xyzw(np.array([0.0, 0.0, 1.0]), 1.55)
    sj = np.full((v_arr.shape[0], 1), 10, dtype=np.int64)
    sw = np.ones((v_arr.shape[0], 1), dtype=np.float64)
    j_pos, parents, _ = build_humanoid_rest_skeleton()
    lbs_v = compute_lbs_mesh(v_arr, j_pos, parents, flx_rots, skin_joints=sj, skin_weights=sw)
    gt_fiber = MuscleFiberSpec(
        name="biceps_brachii_l",
        muscle_group="biceps_brachii",
        driver_joint_index=11,
        driver_axis=2,
        zone_id=TissueZoneId.kUpperArmBicep,
        origin_local=(0.18, 1.44, 0.02),
        insertion_local=(0.42, 1.44, 0.02),
        preferred_bulge_dir=(0.0, 0.35, 0.94),
        activation_start_rad=0.15,
        activation_full_rad=1.55,
        max_radial_bulge_mm=12.0,
        influence_radius_mm=62.0,
    )
    flx_v, _ = deform_vertices_multi_fiber(lbs_v, [gt_fiber], activations=[1.0])

    rel_p = root / "relaxed.npz"
    flx_p = root / "flexed.npz"
    np.savez(
        rel_p,
        vertices=v_arr,
        faces=f_arr,
        joint_rotations_xyzw=rel_rots,
        skin_joints=sj,
        skin_weights=sw,
    )
    np.savez(
        flx_p,
        vertices=flx_v,
        faces=f_arr,
        joint_rotations_xyzw=flx_rots,
        skin_joints=sj,
        skin_weights=sw,
    )
    return rel_p, flx_p


def test_cli_muscle_detail_fit_and_verify_json_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rel_p, flx_p = _write_dual_arm_npz(tmp_path)
    out_dir = tmp_path / "muscle_out"
    rc = cli_main(
        [
            "--json",
            "recon",
            "muscle-detail",
            "fit",
            "--relaxed",
            str(rel_p),
            "--flexed",
            str(flx_p),
            "--body-profile",
            "athletic",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["verification"]["passed"] is True
    ir_p = Path(payload["exported_files"]["muscle_tissue_ir"])
    sd_p = Path(payload["exported_files"]["muscle_surface_detail"])
    assert ir_p.is_file() and sd_p.is_file()

    rc_v = cli_main(
        [
            "--json",
            "recon",
            "muscle-detail",
            "verify",
            "--ir",
            str(ir_p),
            "--surface-detail",
            str(sd_p),
        ]
    )
    assert rc_v == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["passed"] is True


def test_cli_muscle_detail_exit_codes_20_and_30(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_20 = cli_main(
        [
            "--json",
            "recon",
            "muscle-detail",
            "fit",
            "--relaxed",
            str(tmp_path / "missing_rel.npz"),
            "--flexed",
            str(tmp_path / "missing_flx.npz"),
            "--out",
            str(tmp_path / "o20"),
        ]
    )
    assert rc_20 == 20
    assert "agent_fix_hint" in json.loads(capsys.readouterr().out)

    rel_p, flx_p = _write_dual_arm_npz(tmp_path)
    rc_30 = cli_main(
        [
            "--json",
            "recon",
            "muscle-detail",
            "fit",
            "--relaxed",
            str(rel_p),
            "--flexed",
            str(flx_p),
            "--require-gpu",
            "--out",
            str(tmp_path / "o30"),
        ]
    )
    assert rc_30 == 30
    _ = capsys.readouterr()


def test_stage_38_muscle_detail_recon_executes(tmp_path: Path) -> None:
    assert "muscle_detail_recon" in _STAGE_HANDLERS
    rel_p, flx_p = _write_dual_arm_npz(tmp_path)
    manifest = BundleManifest(
        job_id="job-mr-01",
        stage="muscle_detail_recon",
        inputs={"relaxed_mesh": str(rel_p), "flexed_mesh": str(flx_p)},
        outputs={"output_dir": str(tmp_path / "stage_mr_out")},
        params={"body_profile": "average"},
    )
    summary = _STAGE_HANDLERS["muscle_detail_recon"](manifest)
    assert summary["verification"]["passed"] is True
    assert summary["tissue_zone_count"] == 11
