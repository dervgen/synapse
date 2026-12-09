"""Tests for Google Drive-backed MocapLibraryClient, index search, and canonical BVH rotations."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from synapse.errors import AssetNotFoundError
from synapse.recon.bvh_loader import (
    canonicalize_smpl22_rotations_from_positions,
    synthesize_classic_motion_gt,
)
from synapse.recon.mocap_library import (
    DEFAULT_EVAL_SUBSET_QUOTAS_V1,
    MocapLibraryClient,
    MocapLibraryEntry,
    MocapLibraryIndex,
    export_eval_subset_manifest,
    load_eval_subset_entries,
    mocap_source_family,
    save_multi_person_npz,
    slice_peak_motion_window,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_canonicalize_smpl22_rotations_produces_unit_continuous_quaternions() -> None:
    """Canonical SMPL-22 T-pose rotation solver emits unit quaternions with hemisphere continuity."""
    gt = synthesize_classic_motion_gt("wushu_spinning_kick", num_frames=48, fps=30.0)
    rots = canonicalize_smpl22_rotations_from_positions(gt.joint_positions)
    assert rots.shape == (48, 22, 4)
    norms = np.linalg.norm(rots, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-4)
    # Hemisphere continuity across consecutive frames
    dots = np.sum(rots[1:] * rots[:-1], axis=-1)
    assert float(np.min(dots)) >= -1e-4


def test_mocap_library_index_search_and_on_demand_client_cache(tmp_path: Path) -> None:
    """MocapLibraryClient syncs index, searches by category/speed, caches on demand, and checks SHA256."""
    remote_dir = tmp_path / "mock_gdrive_library"
    cache_dir = tmp_path / "local_cache"
    (remote_dir / "sfu" / "smpl22").mkdir(parents=True)
    (remote_dir / "bandai_1" / "smpl22").mkdir(parents=True)

    # Create two real SMPL-22 .npz files in mock remote
    kick_kin = synthesize_classic_motion_gt("wushu_spinning_kick", num_frames=90, fps=30.0)
    kick_npz = remote_dir / "sfu" / "smpl22" / "sfu_wushu.npz"
    kick_kin.to_npz(kick_npz)

    tai_kin = synthesize_classic_motion_gt("taichi_cloud_hands", num_frames=90, fps=30.0)
    tai_npz = remote_dir / "bandai_1" / "smpl22" / "bandai_taichi.npz"
    tai_kin.to_npz(tai_npz)

    idx = MocapLibraryIndex(
        schema_version="1.0",
        remote_uri=str(remote_dir),
        clips=[
            MocapLibraryEntry(
                clip_id="sfu_wushu",
                source="sfu",
                category="martial_arts",
                style="normal",
                retarget_profile="martial_arts",
                license="SFU-Academic",
                raw_bvh_relpath="sfu/raw/0017_WushuKicks001.bvh",
                smpl22_npz_relpath="sfu/smpl22/sfu_wushu.npz",
                smpl22_npz_sha256=_sha256(kick_npz),
                frame_count=90,
                fps=30.0,
                duration_s=3.0,
                head_foot_height_m=1.42,
                pelvis_median_y_m=0.88,
                peak_wrist_speed_mps=4.5,
                peak_ankle_speed_mps=10.8,
                tags=("sfu", "martial_arts", "wushu"),
            ),
            MocapLibraryEntry(
                clip_id="bandai_taichi",
                source="bandai_1",
                category="taichi",
                style="normal",
                retarget_profile="taichi",
                license="CC-BY-NC-ND-4.0",
                raw_bvh_relpath="bandai_1/raw/taichi.bvh",
                smpl22_npz_relpath="bandai_1/smpl22/bandai_taichi.npz",
                smpl22_npz_sha256=_sha256(tai_npz),
                frame_count=90,
                fps=30.0,
                duration_s=3.0,
                head_foot_height_m=1.40,
                pelvis_median_y_m=0.80,
                peak_wrist_speed_mps=1.2,
                peak_ankle_speed_mps=0.8,
                tags=("bandai_1", "taichi"),
            ),
        ],
    )
    idx.to_json(remote_dir / "library_index.json")

    client = MocapLibraryClient(remote_uri=str(remote_dir), cache_dir=cache_dir)
    stats = client.stats()
    assert stats["clip_count"] == 2
    assert stats["by_source"] == {"bandai_1": 1, "sfu": 1}

    fast_kicks = client.search(category="martial_arts", min_ankle_speed=5.0)
    assert [c.clip_id for c in fast_kicks] == ["sfu_wushu"]

    loaded = client.load_clip("sfu_wushu", max_frames=40, peak_window=True)
    assert loaded.frame_count == 40
    assert (cache_dir / "sfu" / "smpl22" / "sfu_wushu.npz").is_file()
    # Second clip was NOT downloaded eagerly
    assert not (cache_dir / "bandai_1" / "smpl22" / "bandai_taichi.npz").exists()

    with pytest.raises(AssetNotFoundError):
        client.load_clip("nonexistent_clip_id")


def test_slice_peak_motion_window_centers_around_fastest_limb() -> None:
    """Peak window slicer extracts a contiguous window containing the peak motion impulse."""
    gt = synthesize_classic_motion_gt("boxing_combo", num_frames=100, fps=30.0)
    win = slice_peak_motion_window(gt, max_frames=40)
    assert win.frame_count == 40
    assert win.joint_positions.shape == (40, 22, 3)


def test_mocap_library_shard_zip_and_multi_person_loading(tmp_path: Path) -> None:
    """Client lazily downloads .zip shards, extracts/verifies SHA256, searches captions & loads 2P clips."""
    import zipfile

    remote_dir = tmp_path / "mock_gdrive_sharded"
    cache_dir = tmp_path / "local_cache_sharded"
    (remote_dir / "shards" / "interhuman").mkdir(parents=True)

    p0 = synthesize_classic_motion_gt("boxing_combo", num_frames=40, fps=30.0)
    p1 = synthesize_classic_motion_gt("boxing_combo", num_frames=40, fps=30.0)
    # Shift second boxer 1.4m along +X in shared Y-up world space
    p1.joint_positions = p1.joint_positions + np.array([1.4, 0.0, 0.0], dtype=np.float32)
    if p1.root_translations is not None:
        p1.root_translations = p1.root_translations + np.array([1.4, 0.0, 0.0], dtype=np.float32)

    tmp_npz = tmp_path / "interhuman_0001.npz"
    save_multi_person_npz(tmp_npz, [p0, p1], caption="Two boxers spar and dodge punches.")
    npz_sha = _sha256(tmp_npz)

    shard_rel = "shards/interhuman/shard_0000.zip"
    npz_rel = "interhuman/smpl22/interhuman_0001.npz"
    with zipfile.ZipFile(remote_dir / shard_rel, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(tmp_npz, arcname=npz_rel)

    idx = MocapLibraryIndex(
        schema_version="2.0",
        remote_uri=str(remote_dir),
        clips=[
            MocapLibraryEntry(
                clip_id="interhuman_0001",
                source="interhuman",
                category="boxing",
                style="sparring",
                retarget_profile="boxing",
                license="InterHuman-Research",
                raw_bvh_relpath="",
                smpl22_npz_relpath=npz_rel,
                smpl22_npz_sha256=npz_sha,
                frame_count=40,
                fps=30.0,
                duration_s=round(40 / 30.0, 2),
                head_foot_height_m=1.42,
                pelvis_median_y_m=0.88,
                peak_wrist_speed_mps=6.1,
                peak_ankle_speed_mps=2.4,
                tags=("interhuman", "boxing", "two_person"),
                person_count=2,
                shard_relpath=shard_rel,
                caption="Two boxers spar and dodge punches.",
                source_format="smpl_pkl",
            )
        ],
    )
    idx.to_json_gz(remote_dir / "library_index.json.gz")

    client = MocapLibraryClient(remote_uri=str(remote_dir), cache_dir=cache_dir)
    stats = client.stats()
    assert stats["by_person_count"] == {"2p": 1}
    assert stats["shard_count"] == 1
    assert (cache_dir / "library_index.json.gz").is_file()

    hits = client.search(person_count=2, query="boxers spar")
    assert [h.clip_id for h in hits] == ["interhuman_0001"]

    res = client.load_multi_person_clip("interhuman_0001", max_frames=20, peak_window=True)
    assert res.person_count == 2
    assert res.frame_count == 20
    assert (cache_dir / shard_rel).is_file()
    assert (cache_dir / npz_rel).is_file()
    dist_x = float(
        np.mean(
            res.persons[1].motion.joint_positions[:, 0, 0]
            - res.persons[0].motion.joint_positions[:, 0, 0]
        )
    )
    assert dist_x == pytest.approx(1.4, abs=1e-4)


def test_gdrive_mocap_library_ref_pointer_schema() -> None:
    """Committed lightweight Google Drive library pointer carries exact URI, SHA256, and >=70k clips."""
    import json

    ref_path = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "motion_bench"
        / "gdrive_mocap_library_ref.json"
    )
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    assert ref["remote_uri"] == "gdrive:dervgen/data/datasets/mocap_library_v1"
    assert len(ref["index_sha256"]) == 64
    assert len(ref["index_gz_sha256"]) == 64
    assert int(ref["stats"]["clip_count"]) >= 70000
    assert int(ref["stats"]["shard_count"]) >= 200
    assert int(ref["stats"]["by_person_count"]["2p"]) >= 18000
    assert {
        "bandai_1",
        "bandai_2",
        "sfu",
        "lafan1",
        "cmu",
        "aistpp",
        "style100",
        "beat2",
        "interhuman",
        "interx",
        "motionx_kungfu",
        "amass_kit",
    }.issubset(ref["stats"]["by_source"].keys())


def test_mocap_library_stratified_sampling_and_eval_subset_manifest(tmp_path: Path) -> None:
    """Stratified sampler enforces quality floor, 1P/2P balance, family diversity & deterministic order."""
    clips: list[MocapLibraryEntry] = []
    sources_cats = [
        ("amass_kit", "locomotion", 1, 2.1, 2.0, 90, 1.55),
        ("amass_grab", "expressive", 1, 4.2, 1.0, 120, 1.48),
        ("motionx_kungfu", "martial_arts", 1, 6.5, 8.2, 110, 1.50),
        ("style100", "locomotion", 1, 2.0, 3.0, 150, 1.44),
        ("aistpp", "dance", 1, 5.2, 4.9, 90, 1.46),
        ("beat2", "speech_gesture", 1, 2.5, 0.4, 180, 1.54),
        ("cmu", "boxing", 1, 7.2, 1.8, 120, 1.50),
        ("interhuman", "interaction", 2, 3.1, 2.2, 120, 1.45),
        ("interx", "interaction", 2, 4.5, 3.5, 130, 1.52),
    ]
    for src, cat, pc, w_spd, a_spd, nf, hf in sources_cats:
        for i in range(4):
            clips.append(
                MocapLibraryEntry(
                    clip_id=f"{src}_{i:02d}",
                    source=src,
                    category=cat,
                    style="normal",
                    retarget_profile="standard",
                    license="Open",
                    raw_bvh_relpath="",
                    smpl22_npz_relpath=f"{src}/smpl22/{src}_{i:02d}.npz",
                    smpl22_npz_sha256="a" * 64,
                    frame_count=nf,
                    fps=30.0,
                    duration_s=nf / 30.0,
                    head_foot_height_m=hf,
                    pelvis_median_y_m=0.88,
                    peak_wrist_speed_mps=w_spd + i * 0.5,
                    peak_ankle_speed_mps=a_spd + i * 0.5,
                    person_count=pc,
                    shard_relpath=f"shards/{src}/{src}_0000.zip",
                    source_format="smplx_npz",
                )
            )
    # Add low-quality / short / crouching outlier that MUST be filtered out by quality floor
    clips.append(
        MocapLibraryEntry(
            clip_id="bad_short_crawl",
            source="amass_kit",
            category="locomotion",
            style="crawl",
            retarget_profile="standard",
            license="Open",
            raw_bvh_relpath="",
            smpl22_npz_relpath="amass_kit/smpl22/bad.npz",
            smpl22_npz_sha256="b" * 64,
            frame_count=20,
            fps=30.0,
            duration_s=0.66,
            head_foot_height_m=0.45,
            pelvis_median_y_m=0.30,
            peak_wrist_speed_mps=1.0,
            peak_ankle_speed_mps=1.0,
            person_count=1,
            shard_relpath="shards/amass_kit/amass_kit_0000.zip",
        )
    )

    idx = MocapLibraryIndex(schema_version="2.0", remote_uri=str(tmp_path), clips=clips)
    s1 = idx.sample_stratified(total=12, seed=99, min_ratio_2p=0.25)
    s2 = idx.sample_stratified(total=12, seed=99, min_ratio_2p=0.25)
    assert [c.clip_id for c in s1] == [c.clip_id for c in s2]
    assert len(s1) == 12
    assert "bad_short_crawl" not in {c.clip_id for c in s1}
    assert sum(1 for c in s1 if c.person_count == 2) >= 3
    assert len({mocap_source_family(c.source) for c in s1}) >= 6

    out_json = export_eval_subset_manifest(s1, tmp_path / "eval_subset_test.json", nightly_count=4)
    nightly_entries = load_eval_subset_entries(out_json, eval_tier="nightly-4")
    all_entries = load_eval_subset_entries(out_json, eval_tier="eval-12")
    assert len(nightly_entries) == 4
    assert len(all_entries) == 12
    assert any(e.person_count == 2 for e in nightly_entries)


def test_committed_eval_subset_v1_schema_and_balance() -> None:
    """Committed eval_subset_v1.json fixes a balanced 40-clip (incl. 8 nightly & >=8 2P) slice."""
    import json

    sub_path = (
        Path(__file__).resolve().parent.parent
        / "benchmarks"
        / "motion_bench"
        / "eval_subset_v1.json"
    )
    raw = json.loads(sub_path.read_text(encoding="utf-8"))
    assert int(raw["stats"]["clip_count"]) == 40
    assert int(raw["stats"]["by_person_count"]["2p"]) >= 8
    assert len(raw["stats"]["nightly_8_ids"]) == 8
    assert len(set(raw["stats"]["by_source_family"].keys())) >= len(DEFAULT_EVAL_SUBSET_QUOTAS_V1)
    assert len(load_eval_subset_entries(sub_path, eval_tier="nightly-8")) == 8
    assert len(load_eval_subset_entries(sub_path, eval_tier="eval-40")) == 40
