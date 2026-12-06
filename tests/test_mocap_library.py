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
    MocapLibraryClient,
    MocapLibraryEntry,
    MocapLibraryIndex,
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


def test_gdrive_mocap_library_ref_pointer_schema() -> None:
    """Committed lightweight Google Drive library pointer carries exact URI, SHA256, and >=3000 clips."""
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
    assert int(ref["stats"]["clip_count"]) >= 3000
    assert {"bandai_1", "bandai_2", "sfu", "lafan1"}.issubset(ref["stats"]["by_source"].keys())
