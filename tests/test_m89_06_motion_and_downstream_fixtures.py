"""Comprehensive contract & NEG-M89-06 tests for PLAN-M89 PR-M89-06.

Verifies:
1. Total Tier-Git fixture footprint (``data/fixtures/`` + ``benchmarks/jev_eval_bench/``)
   is strictly ``<= 15.0 MiB`` (``NEG-M89-06``).
2. Zero fictitious ``vault://`` or ``file:///fixtures/`` URIs remain in
   ``python/synapse/morph/benchmarks.py``, and every fixture referenced by Slice-0 and all
   46 OmniMorph benchmark cases exists on disk and parses as valid ``.glb`` or ``.png``.
3. ``benchmarks/jev_eval_bench/blind_eval_bundle_v1.json`` passes all 5 blind splits / 6
   dimensions and ``NEG-106-03`` zero-collision audit against
   ``data/manifests/decontam_simhash.lock.json`` (both Python API and CLI Exit 0).
4. ``data/fixtures/quad_mesh_v1/`` (``.obj`` + ``.fmesh.bin`` v2) ingests cleanly via
   ``ingest_and_package_quad_corpus`` with ``allow_small_test_shards=True``.
5. ``data/fixtures/couture_v1/`` covers all 7 couture categories with multi-part ``.glb``
   and 64x64 roughness ``.npy`` / preview ``.png`` passing ``run_couture_synth``.
6. ``scripts/stage_training_smoke_corpora.py --output-dir <tmp> --verify`` stages and
   verifies Local-DPO, UI-Distillation v3.0 4-stream JSONL, and LoRA ``.tar`` shards
   (Exit 0), and fails closed (Exit 20) on tampering.
7. ``MotionBenchManifest`` marks ``D01`` as ``modality == "skeleton_only"``, tracks
   ``optional_external_veo_slots`` (``G01``-``G04`` ``external_pending``), and
   ``scripts/build_motion_bench_dataset.py --verify`` passes when staged and exits 20 on
   missing/corrupted video or missing ``D01`` skeleton replay.
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.jev_eval_bench import (
    JevEvalBundle,
    audit_simhash_zero_collision,
    evaluate_jev_eval_bench,
)
from synapse.bench.motion_bench import MotionBenchManifest
from synapse.couture import COUTURE_CATEGORIES, CoutureSynthConfig, run_couture_synth
from synapse.morph.benchmarks import (
    TIER_GIT_MAX_MIB,
    build_rfc0124_benchmark_catalog,
    list_slice0_fixture_uris,
    resolve_omnimorph_fixture_path,
    run_benchmark_suite,
    run_slice0_pilots,
)
from synapse.morph.glb_io import read_glb
from synapse.training.quad_corpus_ingestor import (
    QuadCorpusIngestConfig,
    RawQuadAssetInput,
    ingest_and_package_quad_corpus,
    iter_tar_zst_members,
    load_decontam_lock,
    read_fmesh_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES_DIR = REPO_ROOT / "data" / "fixtures"
JEV_BENCH_DIR = REPO_ROOT / "benchmarks" / "jev_eval_bench"
JEV_BUNDLE_PATH = JEV_BENCH_DIR / "blind_eval_bundle_v1.json"
DECONTAM_LOCK_PATH = REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"
MOTION_MANIFEST_PATH = REPO_ROOT / "benchmarks" / "motion_bench" / "manifest_v1.json"
MORPH_BENCHMARKS_PY = REPO_ROOT / "python" / "synapse" / "morph" / "benchmarks.py"


def _dir_size_bytes(directory: Path) -> int:
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def _assert_valid_png(path: Path) -> tuple[int, int]:
    """Validate PNG signature, IHDR dimensions, and zlib-decompressible IDAT payload."""
    raw = path.read_bytes()
    assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature: {path}"
    off = 8
    width = height = 0
    idat_chunks: list[bytes] = []
    saw_iend = False
    while off + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack_from(">I4s", raw, off)
        data = raw[off + 8 : off + 8 + chunk_len]
        if chunk_type == b"IHDR":
            width, height = struct.unpack_from(">II", data, 0)
        elif chunk_type == b"IDAT":
            idat_chunks.append(data)
        elif chunk_type == b"IEND":
            saw_iend = True
            break
        off += 12 + chunk_len
    assert width > 0 and height > 0, f"Invalid PNG IHDR dimensions in {path}"
    assert saw_iend and idat_chunks, f"Truncated PNG chunks in {path}"
    decompressed = zlib.decompress(b"".join(idat_chunks))
    assert len(decompressed) >= height * (1 + width), f"Corrupt PNG pixel stream in {path}"
    return width, height


def _run_script(script_rel: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    script_path = REPO_ROOT / script_rel
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")},
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Tier-Git <= 15.0 MiB Budget Guard (NEG-M89-06)
# ---------------------------------------------------------------------------


def test_neg_m89_06_tier_git_fixtures_strictly_under_15_mib() -> None:
    assert FIXTURES_DIR.is_dir(), f"Missing {FIXTURES_DIR}"
    assert JEV_BENCH_DIR.is_dir(), f"Missing {JEV_BENCH_DIR}"
    fixtures_bytes = _dir_size_bytes(FIXTURES_DIR)
    jev_bytes = _dir_size_bytes(JEV_BENCH_DIR)
    total_mib = (fixtures_bytes + jev_bytes) / (1024.0 * 1024.0)
    assert fixtures_bytes > 0
    assert jev_bytes > 0
    assert total_mib <= TIER_GIT_MAX_MIB, (
        f"NEG-M89-06 violation: Tier-Git fixtures total {total_mib:.3f} MiB > "
        f"{TIER_GIT_MAX_MIB:.1f} MiB"
    )
    assert total_mib < 2.0, f"Expected lean fixtures < 2 MiB, got {total_mib:.3f} MiB"


# ---------------------------------------------------------------------------
# 2. OmniMorph Zero Fictitious URIs & Real .glb / .png Fixtures
# ---------------------------------------------------------------------------


def test_omnimorph_benchmarks_zero_fictitious_uris_and_all_fixtures_parse() -> None:
    src = MORPH_BENCHMARKS_PY.read_text(encoding="utf-8")
    assert "vault://" not in src, "Found residual fictitious vault:// URI in morph/benchmarks.py"
    assert "file:///fixtures/" not in src, (
        "Found residual fictitious file:///fixtures/ URI in morph/benchmarks.py"
    )

    referenced_uris: set[str] = set(list_slice0_fixture_uris())
    catalog = build_rfc0124_benchmark_catalog()
    assert len(catalog) == 46

    for case in catalog:
        spec = case.morph_spec
        if spec.base_asset_uri:
            referenced_uris.add(spec.base_asset_uri)
        if case.donor is not None:
            referenced_uris.add(case.donor.uri)
        for mref in spec.model_refs:
            referenced_uris.add(mref.mesh_uri)
        for iref in spec.image_refs:
            referenced_uris.add(iref.image_uri)
            if iref.foreground_mask_uri:
                referenced_uris.add(iref.foreground_mask_uri)
        for sig_uri in case.mesh_signals:
            referenced_uris.add(sig_uri)
        for sig_uri in case.image_signals:
            referenced_uris.add(sig_uri)

    assert len(referenced_uris) >= 20
    glb_count = 0
    png_count = 0
    for uri in sorted(referenced_uris):
        assert uri.startswith("data/fixtures/omnimorph_v1/"), (
            f"OmniMorph fixture URI must be repo-relative under data/fixtures/omnimorph_v1/: {uri}"
        )
        resolved = resolve_omnimorph_fixture_path(uri)
        assert resolved.is_file(), f"Missing OmniMorph fixture file on disk: {uri} -> {resolved}"
        if resolved.suffix == ".glb":
            mesh = read_glb(resolved)
            assert mesh.vertex_count > 0 and mesh.face_count > 0
            glb_count += 1
        elif resolved.suffix == ".png":
            w, h = _assert_valid_png(resolved)
            assert w >= 32 and h >= 32
            png_count += 1
        else:
            pytest.fail(f"Unexpected OmniMorph fixture extension: {uri}")

    assert glb_count == 10
    assert png_count >= 16

    # Confirm Slice-0 and full 46-case benchmark suite pass cleanly with real fixtures
    assert run_slice0_pilots().all_passed is True
    assert run_benchmark_suite().all_passed is True


# ---------------------------------------------------------------------------
# 3. Jev-Eval-Bench Blind Bundle + NEG-106-03 Zero Collision
# ---------------------------------------------------------------------------


def test_jev_eval_bench_blind_bundle_loads_passes_and_cli_exits_0(tmp_path: Path) -> None:
    assert JEV_BUNDLE_PATH.is_file(), f"Missing {JEV_BUNDLE_PATH}"
    bundle = JevEvalBundle.model_validate_json(JEV_BUNDLE_PATH.read_text(encoding="utf-8"))

    # Verify NEG-106-03 zero collision against repo decontam_simhash.lock.json
    lock = load_decontam_lock(DECONTAM_LOCK_PATH)
    lock_ints = [int(e.geometry_simhash64, 16) for e in lock.entries]
    assert len(lock_ints) >= 24
    audit_simhash_zero_collision(bundle.samples, lock_ints, min_hamming=6)

    report = evaluate_jev_eval_bench(bundle, strict_promotion=True, raise_on_fail=True)
    assert report.passed is True
    assert report.failed_gates == []
    assert report.simhash_leakage_count == 0
    assert len(report.split_counts) == 5
    assert all(cnt > 0 for cnt in report.split_counts.values())

    # End-to-end CLI check
    out_report = tmp_path / "jev_eval_report_v1.json"
    proc = _run_script(
        "scripts/run_jev_eval_bench.py",
        ["--bundle", str(JEV_BUNDLE_PATH), "--output", str(out_report)],
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    cli_payload = json.loads(proc.stdout)
    assert cli_payload["passed"] is True
    assert out_report.is_file()


# ---------------------------------------------------------------------------
# 4. QuadMesh Fixtures Ingestion (QuadCorpusIngestor)
# ---------------------------------------------------------------------------


def test_quad_mesh_v1_fixtures_ingest_cleanly_with_decontam_lock(tmp_path: Path) -> None:
    quad_dir = FIXTURES_DIR / "quad_mesh_v1"
    manifest = json.loads((quad_dir / "manifest.json").read_text(encoding="utf-8"))
    samples = manifest["samples"]
    assert len(samples) >= 3

    candidates = [
        RawQuadAssetInput(
            sample_id=str(entry["sample_id"]),
            canonical_asset_id=str(entry["canonical_asset_id"]),
            source_path=quad_dir / str(entry["source_relpath"]),
            spdx_license=str(entry["spdx_license"]),
            geometry_simhash64=str(entry["geometry_simhash64"]),
            quad_score=float(entry["quad_score"]),
        )
        for entry in samples
    ]
    res = ingest_and_package_quad_corpus(
        candidates,
        QuadCorpusIngestConfig(
            output_dir=tmp_path / "quad_shards",
            decontam_lock_path=DECONTAM_LOCK_PATH,
            target_tier="Tier-C",
            target_shard_bytes=4096,
            allow_small_test_shards=True,
        ),
    )
    assert len(res.accepted_records) == len(candidates)
    assert res.rejected_license_count == 0
    assert res.quarantined_decontam_count == 0
    assert res.rejected_quality_count == 0
    assert len(res.shard_paths) >= 1

    members: dict[str, bytes] = {}
    for sp in res.shard_paths:
        for name, data in iter_tar_zst_members(sp):
            members[name] = data
    for entry in samples:
        sid = str(entry["sample_id"])
        assert f"{sid}.fmesh.bin" in members
        decoded = read_fmesh_v2(members[f"{sid}.fmesh.bin"])
        assert decoded.quad_ratio == 1.0


# ---------------------------------------------------------------------------
# 5. Couture Multi-Part .glb + Roughness Fixtures (All 7 Categories)
# ---------------------------------------------------------------------------


def test_couture_v1_fixtures_cover_all_7_categories_and_pass_microsurface(tmp_path: Path) -> None:
    couture_dir = FIXTURES_DIR / "couture_v1"
    manifest = json.loads((couture_dir / "manifest.json").read_text(encoding="utf-8"))
    entries = manifest["categories"]
    cats_found = {str(e["category"]) for e in entries}
    assert cats_found == set(COUTURE_CATEGORIES)

    for entry in entries:
        cat = str(entry["category"])
        glb_path = couture_dir / str(entry["mesh_relpath"])
        assert glb_path.is_file()
        mesh = read_glb(glb_path)
        assert mesh.vertex_count > 0 and mesh.face_count > 0

        preview_png = couture_dir / str(entry["roughness_preview_png"])
        assert preview_png.is_file()
        _assert_valid_png(preview_png)

        part_grids: dict[str, list[list[float]]] = {}
        for part_id, npy_rel in dict(entry["part_roughness_npy"]).items():
            npy_path = couture_dir / str(npy_rel)
            assert npy_path.is_file()
            arr = np.load(npy_path, allow_pickle=False)
            assert arr.shape == (64, 64)
            part_grids[part_id] = arr.tolist()

        res = run_couture_synth(
            CoutureSynthConfig(
                category=cat,
                ref=str(glb_path),
                out_dir=tmp_path / cat,
                part_roughness_grids=part_grids,
                dry_run_contract=False,
                commercial_allowed=True,
                spdx_id="Apache-2.0",
            )
        )
        assert res.microsurface_report["passed"] is True
        assert res.provenance["execution_mode"] == "caller_provided_grid"


# ---------------------------------------------------------------------------
# 6. Training Smoke Corpora Stager (Local-DPO, UI-Distillation v3.0, LoRA)
# ---------------------------------------------------------------------------


def test_stage_training_smoke_corpora_verify_and_tamper_exit_20(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_corpora"
    proc = _run_script(
        "scripts/stage_training_smoke_corpora.py",
        ["--output-dir", str(out_dir), "--verify", "--json"],
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    payload = json.loads(proc.stdout)
    assert payload["status"] == "ok"
    assert payload["verified"] is True
    assert payload["license_spdx"] == "Apache-2.0"

    # Confirm all 3 corpora produced expected artifacts
    assert (out_dir / "local_dpo" / "manifest.json").is_file()
    for fname in (
        "golden_sft.jsonl",
        "dpo_pairs.jsonl",
        "prm_steps.jsonl",
        "visual_critic.jsonl",
    ):
        fp = out_dir / "ui_distillation" / fname
        assert fp.is_file() and fp.read_text(encoding="utf-8").strip()
    lora_tars = list((out_dir / "lora_shards").glob("*.tar"))
    assert len(lora_tars) >= 1

    # Tamper a file -> --verify-only must fail closed with Exit 20
    (out_dir / "ui_distillation" / "golden_sft.jsonl").write_text(
        '{"schema_version":"3.0","path_sanitized":true}\n', encoding="utf-8"
    )
    proc_bad = _run_script(
        "scripts/stage_training_smoke_corpora.py",
        ["--output-dir", str(out_dir), "--verify-only", "--json"],
    )
    assert proc_bad.returncode == 20
    bad_payload = json.loads(proc_bad.stdout)
    assert bad_payload["exit_code"] == 20
    assert "agent_fix_hint" in bad_payload


# ---------------------------------------------------------------------------
# 7. MotionBench D01 skeleton_only, Optional Veo Slots, & --verify Exit 20
# ---------------------------------------------------------------------------


def test_motion_bench_modality_veo_slots_and_verify_cli(tmp_path: Path) -> None:
    manifest = MotionBenchManifest.from_json(MOTION_MANIFEST_PATH)
    assert len(manifest.clips) == 22

    by_id = {c.clip_id: c for c in manifest.clips}
    assert by_id["D01"].modality == "skeleton_only"
    assert by_id["D01"].video_relpath == ""
    video_clips = [c for c in manifest.clips if c.modality == "video"]
    assert len(video_clips) == 21
    assert all(bool(c.video_relpath) for c in video_clips)

    # Optional external Veo 3 slots (G01-G04) tracked transparently as external_pending
    assert len(manifest.optional_external_veo_slots) == 4
    slot_ids = [s.slot_id for s in manifest.optional_external_veo_slots]
    assert slot_ids == [
        "G01_flow_studio_walk",
        "G02_flow_tracking_run",
        "G03_flow_turn_gesture",
        "G04_flow_boxing_combo",
    ]
    for slot in manifest.optional_external_veo_slots:
        assert slot.status == "external_pending"
        assert slot.prompt_bank == "benchmarks/motion_bench/google_flow_prompts.yaml"

    # Stage all 21 video clips + D01 skeleton replay .npz with real matching video_sha256
    data_dir = tmp_path / "motion_data"
    raw_manifest: dict[str, Any] = json.loads(MOTION_MANIFEST_PATH.read_text(encoding="utf-8"))
    for entry in raw_manifest["clips"]:
        if entry["modality"] == "skeleton_only":
            rp = data_dir / entry["replay_npz_relpath"]
            rp.parent.mkdir(parents=True, exist_ok=True)
            np.savez(rp, joint_positions=np.zeros((30, 22, 3), dtype=np.float32))
        else:
            vp = data_dir / entry["video_relpath"]
            vp.parent.mkdir(parents=True, exist_ok=True)
            content = f"synthetic-mp4-bytes-{entry['clip_id']}".encode()
            if not vp.exists():
                vp.write_bytes(content)
            entry["video_sha256"] = hashlib.sha256(vp.read_bytes()).hexdigest()

    staged_manifest_path = data_dir / "manifest_v1.json"
    staged_manifest_path.write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")

    # 1) Clean staged dataset (with 0 external Veo renders) -> Exit 0
    proc_ok = _run_script(
        "scripts/build_motion_bench_dataset.py",
        [
            "--manifest",
            str(staged_manifest_path),
            "--output-dir",
            str(data_dir),
            "--verify",
            "--require-sha256",
            "--json",
        ],
    )
    assert proc_ok.returncode == 0, proc_ok.stderr + proc_ok.stdout
    ok_payload = json.loads(proc_ok.stdout)
    assert ok_payload["verified_video_count"] == 21
    assert ok_payload["verified_skeleton_only_count"] == 1
    assert ok_payload["verified_skeleton_only_ids"] == ["D01"]
    assert len(ok_payload["optional_external_veo_slots"]) == 4

    # 2) Corrupted video -> Exit 20
    a02_vid = data_dir / by_id["A02"].video_relpath
    orig_bytes = a02_vid.read_bytes()
    a02_vid.write_bytes(b"corrupted-video-payload")
    proc_corrupt = _run_script(
        "scripts/build_motion_bench_dataset.py",
        [
            "--manifest",
            str(staged_manifest_path),
            "--output-dir",
            str(data_dir),
            "--verify",
            "--json",
        ],
    )
    assert proc_corrupt.returncode == 20
    corrupt_payload = json.loads(proc_corrupt.stdout)
    assert any("A02" in e and "sha256 mismatch" in e for e in corrupt_payload["errors"])
    a02_vid.write_bytes(orig_bytes)

    # 3) Missing video -> Exit 20
    b01_vid = data_dir / by_id["B01"].video_relpath
    b01_bytes = b01_vid.read_bytes()
    b01_vid.unlink()
    proc_missing = _run_script(
        "scripts/build_motion_bench_dataset.py",
        [
            "--manifest",
            str(staged_manifest_path),
            "--output-dir",
            str(data_dir),
            "--verify",
            "--json",
        ],
    )
    assert proc_missing.returncode == 20
    missing_payload = json.loads(proc_missing.stdout)
    assert any("B01" in e and "missing" in e for e in missing_payload["errors"])
    b01_vid.write_bytes(b01_bytes)

    # 4) Missing D01 skeleton replay .npz -> Exit 20
    d01_replay = data_dir / by_id["D01"].replay_npz_relpath
    d01_replay.unlink()
    proc_d01_missing = _run_script(
        "scripts/build_motion_bench_dataset.py",
        [
            "--manifest",
            str(staged_manifest_path),
            "--output-dir",
            str(data_dir),
            "--verify",
            "--json",
        ],
    )
    assert proc_d01_missing.returncode == 20
    d01_payload = json.loads(proc_d01_missing.stdout)
    assert any("D01" in e and "skeleton replay" in e for e in d01_payload["errors"])
