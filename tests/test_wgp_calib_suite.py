# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & multi-oracle integration tests for WGP-Calib-v1 standard calibration suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from synapse.bench.wgp_calib_models import (
    build_wgp_calib_v1_models,
    export_standard_wgp_files,
)
from synapse.bench.wgp_calib_verifier import (
    compute_mesh_mass_and_topology,
    run_wgp_calib_verification_suite,
)
from synapse.recon.wgp_geo import parse_wgp_geo_dsl

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_standard_wgp_calib_files_roundtrip_parse(tmp_path: Path) -> None:
    models = build_wgp_calib_v1_models()
    assert len(models) == 10
    exported = export_standard_wgp_files(tmp_path / "wgp")
    assert len(exported) == 10
    for path in exported:
        bp = parse_wgp_geo_dsl(path.read_text(encoding="utf-8"))
        assert bp.blueprint_id == path.stem


def test_mesh_topology_oracle_catches_inverted_winding_and_open_edges() -> None:
    # Unit cube [0,1]^3 with inverted winding -> negative signed volume
    verts = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ],
        dtype=np.float64,
    )
    outward_faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    m_ok = compute_mesh_mass_and_topology(verts, outward_faces)
    assert abs(m_ok.signed_volume_m3 - 1.0) < 1e-9
    assert abs(m_ok.surface_area_m2 - 6.0) < 1e-9
    assert m_ok.euler_chi == 2
    assert m_ok.boundary_edges == 0
    assert m_ok.non_manifold_edges == 0

    inverted_faces = outward_faces[:, [0, 2, 1]]
    m_inv = compute_mesh_mass_and_topology(verts, inverted_faces)
    assert m_inv.signed_volume_m3 < -0.99

    # Remove top face (2 triangles) -> 1 open boundary loop of 4 edges
    open_faces = outward_faces[:10]
    m_open = compute_mesh_mass_and_topology(verts, open_faces)
    assert m_open.boundary_edges == 4
    assert m_open.open_loop_count == 1


def test_wgp_calib_v1_full_10_models_oracles_and_html_dashboard(tmp_path: Path) -> None:
    out_dir = tmp_path / "calib_out"
    report = run_wgp_calib_verification_suite(
        output_dir=out_dir,
        render_html_report=True,
    )
    assert report.model_count == 10
    assert report.passed_count == 10, [
        (r.calib_id, r.failures) for r in report.results if not r.passed
    ]
    assert report.all_passed is True
    assert report.report_html_path is not None and report.report_html_path.is_file()
    assert report.report_json_path is not None and report.report_json_path.is_file()

    html_text = report.report_html_path.read_text(encoding="utf-8")
    assert "cdn." not in html_text.lower()
    assert "data:image/png;base64," in html_text
    assert "WC10_torture_concave_thinwall" in html_text
    assert (out_dir / "glbs" / "WC02_hollow_ceramic_mug_calib.glb").is_file()
