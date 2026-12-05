"""Unit & negative tests for RFC 0105 PR-160-08 QuadMesh-Corpus & QuadEdit-Trace ingestor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from synapse.errors import ContractValidationError
from synapse.training.quad_corpus_ingestor import (
    COMMERCIAL_SPDX_ALLOWLIST,
    FMeshV2Data,
    QuadCorpusIngestConfig,
    QuadCorpusRecord,
    RawQuadAssetInput,
    hamming_distance_hex64,
    ingest_and_package_quad_corpus,
    is_commercial_spdx,
    iter_tar_zst_members,
    read_fmesh_v2,
    synthesize_quad_edit_trace,
    validate_lossless_quad_source,
    write_fmesh_v2,
)


def _make_sample_quad_fmesh() -> FMeshV2Data:
    verts = (
        (-0.5, -0.5, 0.0),
        (0.5, -0.5, 0.0),
        (0.5, 0.5, 0.0),
        (-0.5, 0.5, 0.0),
        (1.5, -0.5, 0.0),
        (1.5, 0.5, 0.0),
    )
    return FMeshV2Data(
        vertices=verts,
        face_counts=(4, 4),
        poly_indices=(0, 1, 2, 3, 1, 4, 5, 2),
        uvs=((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0)),
    )


def _write_lock(path: Path) -> Path:
    lock = {
        "schema_version": "decontam_simhash_lock_v1",
        "hamming_threshold": 6,
        "locked_benchmarks": ["quadflow-bench", "e2e-recon-rig", "repair-bench", "agent-bench"],
        "entries": [
            {
                "benchmark": "quadflow-bench",
                "task_id": "Q2_human_hand_004",
                "sha256": "deadbeef" * 8,
                "geometry_simhash64": "0x0000000000000000",
                "skeleton_hash": "0x31a9c002",
            }
        ],
    }
    path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return path


def test_commercial_spdx_allowlist_and_neg_105_01() -> None:
    for lic in COMMERCIAL_SPDX_ALLOWLIST:
        assert is_commercial_spdx(lic)
    for bad in ("", "Custom", "Unknown", "CC-BY-NC-4.0", "GPL-3.0", "AGPL-3.0", "CC-BY-NC-SA-4.0"):
        assert not is_commercial_spdx(bad)


def test_fmesh_v2_lossless_roundtrip_and_neg_105_02_rejects_glb(tmp_path: Path) -> None:
    mesh = _make_sample_quad_fmesh()
    fmesh_path = tmp_path / "clean_quad.fmesh.bin"
    fmesh_path.write_bytes(write_fmesh_v2(mesh))

    decoded = validate_lossless_quad_source(fmesh_path, require_lossless_quad=True)
    assert decoded.quad_ratio == 1.0
    assert decoded.face_counts == (4, 4)
    assert len(decoded.uvs) == 6

    glb_path = tmp_path / "triangulated.glb"
    glb_path.write_bytes(b"glTF\x02\x00\x00\x00")
    with pytest.raises(ContractValidationError, match="NEG-105-02"):
        validate_lossless_quad_source(glb_path, require_lossless_quad=True)

    with pytest.raises(ValidationError, match="NEG-105-02"):
        QuadCorpusRecord(
            sample_id="bad_01",
            canonical_asset_id="asset_01",
            spdx_license="CC0-1.0",
            tier="Tier-C",
            geometry_simhash64="0xffffffffffffffff",
            quad_ratio=1.0,
            quad_score=0.92,
            fmesh_rel_path="bad_01.glb",
        )


def test_quad_edit_trace_inverse_surgery_has_positive_step_prm_deltas() -> None:
    trace = synthesize_quad_edit_trace(
        sample_id="hero_01",
        canonical_asset_id="hero",
        clean_quad_score=0.94,
        seed=123,
        num_steps=4,
    )
    assert trace.num_steps == 4
    assert len(trace.steps) == 4
    assert trace.initial_degraded_score < trace.clean_quad_score
    assert trace.steps[-1].restored_quad_score == pytest.approx(0.94, abs=1e-5)
    for step in trace.steps:
        assert step.delta_r > 0.0
        assert step.restored_quad_score > step.degraded_quad_score


def test_ingest_spdx_quarantine_group_decontam_and_tar_zst_roundtrip(tmp_path: Path) -> None:
    lock_path = _write_lock(tmp_path / "decontam_simhash.lock.json")
    fmesh_a = tmp_path / "clean_a.fmesh.bin"
    fmesh_b = tmp_path / "clean_b.fmesh.bin"
    obj_c = tmp_path / "quad_c.obj"

    fmesh_a.write_bytes(write_fmesh_v2(_make_sample_quad_fmesh()))
    fmesh_b.write_bytes(write_fmesh_v2(_make_sample_quad_fmesh()))
    obj_c.write_text(
        "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n",
        encoding="utf-8",
    )

    # Hamming distance from 0x0000000000000000:
    # - 0x000000000000001f -> 5 bits (< 6 => COLLISION! NEG-105-06)
    # - 0x000000000000ffff -> 16 bits (>= 6 => CLEAN, BUT shares canonical_asset_id 'dup_group'!)
    # - 0xffffffff0000ffff -> 48 bits (>= 6 => CLEAN)
    assert hamming_distance_hex64("0x0000000000000000", "0x000000000000001f") == 5

    candidates = [
        RawQuadAssetInput(
            sample_id="ok_clean_01",
            canonical_asset_id="asset_clean_1",
            source_path=fmesh_a,
            spdx_license="CC0-1.0",
            geometry_simhash64="0xffffffff0000ffff",
            quad_score=0.92,
            rig_payload={"bones": ["root", "spine"]},
        ),
        RawQuadAssetInput(
            sample_id="ok_obj_02",
            canonical_asset_id="asset_clean_2",
            source_path=obj_c,
            spdx_license="MIT",
            geometry_simhash64="0xf0f0f0f0f0f0f0f0",
            quad_score=0.90,
        ),
        # NEG-105-01: Non-commercial license blocked in Tier-C.
        RawQuadAssetInput(
            sample_id="bad_nc_03",
            canonical_asset_id="asset_nc_3",
            source_path=fmesh_b,
            spdx_license="CC-BY-NC-4.0",
            geometry_simhash64="0xaaaaaaaaaaaaaaaa",
            quad_score=0.95,
        ),
        # NEG-105-06: Variant 1 collides (Hamming=5 < 6); Variant 2 shares canonical_asset_id ->
        # BOTH must be quarantined together!
        RawQuadAssetInput(
            sample_id="collide_v1",
            canonical_asset_id="dup_group",
            source_path=fmesh_b,
            spdx_license="Apache-2.0",
            geometry_simhash64="0x000000000000001f",
            quad_score=0.93,
        ),
        RawQuadAssetInput(
            sample_id="collide_v2_sibling",
            canonical_asset_id="dup_group",
            source_path=fmesh_b,
            spdx_license="Apache-2.0",
            geometry_simhash64="0x000000000000ffff",
            quad_score=0.93,
        ),
    ]

    out_dir = tmp_path / "shards_out"
    res = ingest_and_package_quad_corpus(
        candidates,
        QuadCorpusIngestConfig(
            output_dir=out_dir,
            decontam_lock_path=lock_path,
            target_tier="Tier-C",
            target_shard_bytes=1024,
            allow_small_test_shards=True,
        ),
    )

    assert [r.sample_id for r in res.accepted_records] == ["ok_clean_01", "ok_obj_02"]
    assert res.rejected_license_count == 1
    assert res.quarantined_decontam_count == 2  # Both variants of 'dup_group' quarantined!
    assert len(res.shard_paths) >= 1
    assert res.manifest_path.is_file()
    assert res.sha256sums_path.is_file()

    # Verify real zstd magic bytes (0x28 0xB5 0x2F 0xFD) and zero-extract streaming readback.
    members: dict[str, bytes] = {}
    for sp in res.shard_paths:
        assert sp.read_bytes()[:4] == b"\x28\xb5\x2f\xfd"
        for name, data in iter_tar_zst_members(sp):
            members[name] = data

    assert "ok_clean_01.fmesh.bin" in members
    assert "ok_clean_01.rig.json" in members
    assert "ok_clean_01.trace.json" in members
    assert "ok_clean_01.meta.json" in members
    assert "ok_obj_02.fmesh.bin" in members
    assert "collide_v1.fmesh.bin" not in members
    assert "collide_v2_sibling.fmesh.bin" not in members
    assert "bad_nc_03.fmesh.bin" not in members

    decoded_fmesh = read_fmesh_v2(members["ok_obj_02.fmesh.bin"])
    assert decoded_fmesh.face_counts == (4,)
    assert decoded_fmesh.quad_ratio == 1.0
