"""End-to-end test for PLAN-0170 PR-170-15 4-shot aquatic mocap distillation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from synapse.mocap.aquatic_mocap_distill import distill_aquatic_four_shot_motion_pack


def test_distill_aquatic_four_shot_motion_pack_passes_g170_02_gates(tmp_path: Path) -> None:
    report = distill_aquatic_four_shot_motion_pack(
        tmp_path / "aquatic_pack",
        frames_per_shot=24,
        fps=30.0,
        backend="python",
    )

    assert report.animation_ir_path.is_file()
    assert report.tactile_track_path.is_file()
    assert report.usd_clip_path.is_file()
    assert report.quality_report_path.is_file()

    m = report.metrics
    assert m["policy_state"] == "allowed"
    assert m["detected_shot_cuts"] == [24, 48, 72]
    assert m["shot01_jitter_reduction_pct"] >= 70.0
    assert m["shot02_foot_slide_cm_per_sec"] < 0.15
    assert m["shot03_seat_max_error_mm"] < 3.0
    assert m["shot04_wipe_min_clearance_mm"] >= 3.5 - 1e-3
    assert m["shot04_wipe_max_clearance_mm"] <= 6.5 + 1e-3
    assert m["shot04_wipe_penetration_frames"] == 0
    assert m["shot04_towel_pin_slip_mm"] < 1e-3
    assert m["g170_02_passed"] is True

    anim_ir = json.loads(report.animation_ir_path.read_text(encoding="utf-8"))
    assert anim_ir["frame_count"] == 96
    assert len(anim_ir["joint_positions"]) == 96

    usda = report.usd_clip_path.read_text(encoding="utf-8")
    assert "#usda 1.0" in usda
    assert 'defaultPrim = "AquaticEmergenceMotion"' in usda
    assert "xformOp:translate.timeSamples" in usda
