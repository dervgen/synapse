"""Tests for SYN-RFC-0076 / PR-EV04B: MotionBench commercial side-manifest & --extra-manifest merge."""

from __future__ import annotations

import json
from pathlib import Path

from synapse.bench.motion_bench import (
    MotionBenchManifest,
    is_commercial_motion_license,
    is_mixamo_character_rig,
)

from scripts.run_motion_bench import main as run_motion_main

REPO_ROOT = Path(__file__).resolve().parent.parent
BASE_MANIFEST = REPO_ROOT / "benchmarks" / "motion_bench" / "manifest_v1.json"
COMM_MANIFEST = REPO_ROOT / "benchmarks" / "motion_bench" / "manifest_commercial_v1.json"


def test_commercial_motion_side_manifest_all_clean_and_hashed() -> None:
    """PR-EV04B Done Definition: manifest_commercial_v1.json has >=8 commercial zero-Mixamo hashed clips."""
    assert COMM_MANIFEST.is_file()
    manifest = MotionBenchManifest.from_json(COMM_MANIFEST)
    assert len(manifest.clips) >= 8

    comm_selected = manifest.select_clips(commercial_only=True)
    assert len(comm_selected) == len(manifest.clips)

    for clip in comm_selected:
        assert clip.commercial_allowed is True
        assert clip.license in {"Apache-2.0", "CC0-1.0"}
        assert is_commercial_motion_license(clip.license) is True
        assert is_mixamo_character_rig(clip.character_rig) is False
        sha = str(clip.video_sha256 or "").strip()
        assert len(sha) == 64, f"Clip {clip.clip_id} missing 64-hex video_sha256"
        int(sha, 16)


def test_run_motion_bench_extra_manifest_and_commercial_only_preserves_base(
    tmp_path: Path,
    capsys: object,
) -> None:
    """RV-469-05: --extra-manifest + --commercial-only runs commercial subset while base manifest stays untouched."""
    base = MotionBenchManifest.from_json(BASE_MANIFEST)
    assert len(base.clips) == 22
    assert base.select_clips(commercial_only=True) == []

    out_dir = tmp_path / "comm_fast"
    rc = run_motion_main(
        [
            "--manifest",
            str(BASE_MANIFEST),
            "--extra-manifest",
            str(COMM_MANIFEST),
            "--commercial-only",
            "--mode",
            "fast",
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    summary = json.loads(captured.out)
    assert summary["status"] == "ok"
    assert summary["clip_count"] >= 4
    assert (out_dir / "scorecard.json").is_file()
