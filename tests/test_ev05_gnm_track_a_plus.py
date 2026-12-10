"""Tests for SYN-RFC-0076 / PR-EV05: GNM-v3 Track A-Plus 24 commercial facial side-manifest."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from synapse.models.decontam import hamming_distance_hex64, load_decontam_lock

from scripts.verify_decontam_lock import verify_decontam_lock

REPO_ROOT = Path(__file__).resolve().parent.parent
TRACK_A_PLUS_MANIFEST = (
    REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_track_a_plus_v1.json"
)
BASE_V2_MANIFEST = REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"
DECONTAM_LOCK = REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"


def test_track_a_plus_manifest_commercial_stratified_and_holdout_20deg() -> None:
    """PR-EV05 Done Definition: 24 Apache-2.0 commercial assets, 4 per Fitzpatrick I-VI, Holdout >= 20 deg."""
    assert TRACK_A_PLUS_MANIFEST.is_file()
    raw = json.loads(TRACK_A_PLUS_MANIFEST.read_text(encoding="utf-8"))
    assets = raw["assets"]
    assert len(assets) == 24
    assert raw["commercial_count"] == 24

    fitz_counts = Counter(a["fitzpatrick"] for a in assets)
    assert fitz_counts == {"I": 4, "II": 4, "III": 4, "IV": 4, "V": 4, "VI": 4}

    for a in assets:
        assert a["commercial_allowed"] is True
        assert a["license_spdx"] == "Apache-2.0"
        assert a["base_model"] == "google/gnm-v3"
        assert float(a["min_view_separation_deg"]) >= 20.0
        assert a["simhash64"].startswith("0x") and len(a["simhash64"]) == 18
        assert len(a["bundle_meta_sha256"]) == 64

    # Base v2 manifest stays completely immutable (28 assets)
    base_raw = json.loads(BASE_V2_MANIFEST.read_text(encoding="utf-8"))
    assert len(base_raw["assets"]) == 28


def test_decontam_lock_76_entries_all_separated_by_ge_6_bits() -> None:
    """PR-EV05 Done Definition: all 76 geometry_3d lock entries pass verify_decontam_lock with >= 6 bit gap."""
    code, report = verify_decontam_lock(
        lock_path=DECONTAM_LOCK,
        recon_manifest_path=REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json",
        face_tex_manifest_path=BASE_V2_MANIFEST,
    )
    assert code == 0, f"verify_decontam_lock failed: {report['errors']}"
    assert report["ok"] is True
    assert report["hash_spaces"]["geometry_3d"] >= 76
    assert report["entry_count"] >= 76
    assert report["benchmarks"]["face-tex-track-a-plus-v1"] == 24

    lock = load_decontam_lock(DECONTAM_LOCK)
    geom_entries = [e for e in lock.entries if e.hash_space == "geometry_3d"]
    assert len(geom_entries) >= 76
    tap_entries = [e for e in geom_entries if e.benchmark == "face-tex-track-a-plus-v1"]
    assert len(tap_entries) == 24
    for tap in tap_entries:
        for other in geom_entries:
            if other.benchmark == tap.benchmark and other.task_id == tap.task_id:
                continue
            d = hamming_distance_hex64(
                tap.geometry_simhash64,
                other.geometry_simhash64,
            )
            assert d >= 6, f"Collision ({d} < 6) between {tap.task_id} and {other.task_id}"
