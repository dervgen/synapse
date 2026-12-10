# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for PR-WG05 Google Drive GT staging & PR-WG06 full 24-slot WGP-Geo reference catalog."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
from synapse.bench.wgp_roundtrip_catalog import (
    build_24slot_reference_catalog,
    run_wgp_roundtrip_24slot_replay,
)
from synapse.bench.wgp_roundtrip_staging import (
    load_staged_mesh_file,
    stage_wgp_roundtrip_dataset,
)
from synapse.errors import AssetNotFoundError
from synapse.models.decontam import DecontamLock

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "benchmarks" / "wgp_roundtrip_bench" / "manifest_v1.json"


def _write_minimal_glb(path: Path) -> None:
    """Write a valid binary glTF 2.0 (.glb) unit cube for pure-NumPy loader testing."""
    verts = np.array(
        [
            [-0.05, -0.05, -0.05],
            [0.05, -0.05, -0.05],
            [0.05, 0.05, -0.05],
            [-0.05, 0.05, -0.05],
            [-0.05, -0.05, 0.05],
            [0.05, -0.05, 0.05],
            [0.05, 0.05, 0.05],
            [-0.05, 0.05, 0.05],
        ],
        dtype="<f4",
    )
    faces = np.array(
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
        dtype="<u2",
    )
    v_bytes = verts.tobytes()
    f_bytes = faces.tobytes()
    bin_blob = v_bytes + f_bytes
    while len(bin_blob) % 4 != 0:
        bin_blob += b"\x00"

    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(v_bytes)},
            {"buffer": 0, "byteOffset": len(v_bytes), "byteLength": len(f_bytes)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(verts), "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": faces.size, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    json_bytes = json.dumps(gltf).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_blob)
    header = struct.pack("<4sII", b"glTF", 2, total_len)
    j_chunk = struct.pack("<II", len(json_bytes), 0x4E4F534A) + json_bytes
    b_chunk = struct.pack("<II", len(bin_blob), 0x004E4942) + bin_blob
    path.write_bytes(header + j_chunk + b_chunk)


def test_staged_mesh_loaders_obj_glb_npz(tmp_path: Path) -> None:
    glb_path = tmp_path / "cube.glb"
    _write_minimal_glb(glb_path)
    gv, gf = load_staged_mesh_file(glb_path)
    assert gv.shape == (8, 3)
    assert gf.shape == (12, 3)

    obj_path = tmp_path / "tri.obj"
    obj_path.write_text("v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n", encoding="utf-8")
    ov, of = load_staged_mesh_file(obj_path)
    assert ov.shape == (3, 3)
    assert of.shape == (1, 3)

    npz_path = tmp_path / "mesh.npz"
    np.savez_compressed(npz_path, vertices=gv, faces=gf)
    nv, nf = load_staged_mesh_file(npz_path)
    assert nv.shape == (8, 3)
    assert nf.shape == (12, 3)


def test_stage_gdrive_quartets_and_decontam_lock(tmp_path: Path) -> None:
    staging_dir = tmp_path / "gdrive_staged"
    staging_dir.mkdir()
    _write_minimal_glb(staging_dir / "RT01_ceramic_mug_hollow.glb")

    # Fail-closed when staging_dir misses requested slot and fallback is disabled
    with pytest.raises(AssetNotFoundError):
        stage_wgp_roundtrip_dataset(
            manifest_path=MANIFEST_PATH,
            output_dir=tmp_path / "out_fail",
            staging_dir=staging_dir,
            slot_ids=["RT02_turned_wood_side_table"],
            allow_catalog_fallback=False,
        )

    out_dir = tmp_path / "out_ok"
    res = stage_wgp_roundtrip_dataset(
        manifest_path=MANIFEST_PATH,
        output_dir=out_dir,
        staging_dir=staging_dir,
        slot_ids=["RT01_ceramic_mug_hollow", "RT04_industrial_flange_bracket"],
        allow_catalog_fallback=True,
        num_slices=8,
        grid_size=32,
    )
    assert res["staged_count"] == 2
    assert res["training_allowed"] is False
    assert (out_dir / "quartet_manifest.v1.json").is_file()
    assert (out_dir / "RT01_ceramic_mug_hollow" / "ortho_front.png").is_file()
    assert (out_dir / "RT01_ceramic_mug_hollow" / "holdout_07.png").is_file()
    assert (out_dir / "RT01_ceramic_mug_hollow" / "slices_contact_sheet.png").is_file()
    assert res["records"][0]["source_kind"] == "gdrive_staged:glb"
    assert res["records"][1]["source_kind"] == "wgp_reference_catalog"

    lock = DecontamLock.model_validate_json(
        (out_dir / "decontam_simhash.lock.json").read_text(encoding="utf-8")
    )
    assert len(lock.entries) == 2
    assert lock.entries[0].geometry_simhash64.startswith("0x")


def test_24slot_reference_catalog_and_gate_a_replay(tmp_path: Path) -> None:
    catalog = build_24slot_reference_catalog(tmp_path / "packs")
    assert len(catalog) == 24

    report = run_wgp_roundtrip_24slot_replay(
        manifest_path=MANIFEST_PATH,
        output_dir=tmp_path / "replay_report",
    )
    assert report.slot_count == 24
    assert report.passed_count == 24
    assert report.all_passed is True
    assert report.commercial_slot_count == 18
    assert set(report.tier_summary.keys()) == {
        "G1_analytic_hardsurface",
        "G2_articulated_assembly",
        "G3_open_shell_hybrid",
        "G4_cinema_organic_hero",
    }
    for tier, stats in report.tier_summary.items():
        assert stats["count"] == 6, tier
        assert stats["passed"] == 6, tier
    assert report.report_html_path is not None and report.report_html_path.is_file()
    html_text = report.report_html_path.read_text(encoding="utf-8")
    assert "cdn." not in html_text.lower()
    assert "RT24_ten24_8k_scan_realistic_head" in html_text
