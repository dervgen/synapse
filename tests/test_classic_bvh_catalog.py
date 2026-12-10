"""Tests for real optical mocap BVH catalog (Bandai Namco, SFU, LAFAN1) and enhanced BVH loader."""

from __future__ import annotations

import json
from pathlib import Path

from synapse.mocap.bvh_loader import load_bvh_as_kinematics

REPO_ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = REPO_ROOT / "benchmarks" / "motion_bench" / "classic_bvh_catalog.json"


def _write_bandai_style_bvh(path: Path) -> None:
    """Write a minimal Bandai Namco 6-channel child Hips + _L/_R suffix cm-scale BVH."""
    text = """HIERARCHY
ROOT joint_Root
{
    OFFSET 0 0 0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
    JOINT Hips
    {
        OFFSET 0 92.0 0
        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
        JOINT Spine
        {
            OFFSET 0 15.0 0
            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
            JOINT Chest
            {
                OFFSET 0 22.0 0
                CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                JOINT Neck
                {
                    OFFSET 0 18.0 0
                    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                    JOINT Head
                    {
                        OFFSET 0 12.0 0
                        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                        End Site { OFFSET 0 15.0 0 }
                    }
                }
                JOINT Shoulder_L
                {
                    OFFSET 6.0 14.0 0
                    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                    JOINT UpperArm_L
                    {
                        OFFSET 12.0 0 0
                        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                        JOINT LowerArm_L
                        {
                            OFFSET 28.0 0 0
                            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                            JOINT Hand_L
                            {
                                OFFSET 26.0 0 0
                                CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                                End Site { OFFSET 10.0 0 0 }
                            }
                        }
                    }
                }
                JOINT Shoulder_R
                {
                    OFFSET -6.0 14.0 0
                    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                    JOINT UpperArm_R
                    {
                        OFFSET -12.0 0 0
                        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                        JOINT LowerArm_R
                        {
                            OFFSET -28.0 0 0
                            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                            JOINT Hand_R
                            {
                                OFFSET -26.0 0 0
                                CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                                End Site { OFFSET -10.0 0 0 }
                            }
                        }
                    }
                }
            }
        }
        JOINT UpperLeg_L
        {
            OFFSET 10.0 -4.0 0
            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
            JOINT LowerLeg_L
            {
                OFFSET 0 -43.0 0
                CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                JOINT Foot_L
                {
                    OFFSET 0 -42.0 0
                    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                    JOINT Toes_L
                    {
                        OFFSET 0 -3.0 12.0
                        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                        End Site { OFFSET 0 0 5.0 }
                    }
                }
            }
        }
        JOINT UpperLeg_R
        {
            OFFSET -10.0 -4.0 0
            CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
            JOINT LowerLeg_R
            {
                OFFSET 0 -43.0 0
                CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                JOINT Foot_R
                {
                    OFFSET 0 -42.0 0
                    CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                    JOINT Toes_R
                    {
                        OFFSET 0 -3.0 12.0
                        CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
                        End Site { OFFSET 0 0 5.0 }
                    }
                }
            }
        }
    }
}
MOTION
Frames: 12
Frame Time: 0.0333333
"""
    # 22 joints * 6 channels = 132 values per frame; Hips translates forward along Z!
    rows: list[str] = []
    offsets_22 = [
        (0.0, 0.0, 0.0),
        (0.0, 92.0, 0.0),
        (0.0, 15.0, 0.0),
        (0.0, 22.0, 0.0),
        (0.0, 18.0, 0.0),
        (0.0, 12.0, 0.0),
        (6.0, 14.0, 0.0),
        (12.0, 0.0, 0.0),
        (28.0, 0.0, 0.0),
        (26.0, 0.0, 0.0),
        (-6.0, 14.0, 0.0),
        (-12.0, 0.0, 0.0),
        (-28.0, 0.0, 0.0),
        (-26.0, 0.0, 0.0),
        (10.0, -4.0, 0.0),
        (0.0, -43.0, 0.0),
        (0.0, -42.0, 0.0),
        (0.0, -3.0, 12.0),
        (-10.0, -4.0, 0.0),
        (0.0, -43.0, 0.0),
        (0.0, -42.0, 0.0),
        (0.0, -3.0, 12.0),
    ]
    for f in range(12):
        vals: list[float] = []
        for j, (ox, oy, oz) in enumerate(offsets_22):
            if j == 1:  # Child Hips moves forward 5cm/frame!
                vals.extend([ox, oy, oz + 5.0 * f, 0.0, 0.0, 0.0])
            else:
                vals.extend([ox, oy, oz, 0.0, 0.0, 0.0])
        rows.append(" ".join(f"{v:.3f}" for v in vals))
    path.write_text(text + "\n".join(rows) + "\n", encoding="utf-8")


def _write_lafan1_x_aligned_cm_bvh(path: Path) -> None:
    """Write a minimal LAFAN1-style BVH where rest-pose leg offsets point along +X in cm."""
    text = """HIERARCHY
ROOT Hips
{
    OFFSET 0 91.0 0
    CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
    JOINT LeftUpLeg
    {
        OFFSET 0 0 10.0
        CHANNELS 3 Zrotation Yrotation Xrotation
        JOINT LeftLeg
        {
            OFFSET 43.5 0 0
            CHANNELS 3 Zrotation Yrotation Xrotation
            JOINT LeftFoot
            {
                OFFSET 42.3 0 0
                CHANNELS 3 Zrotation Yrotation Xrotation
                JOINT LeftToe
                {
                    OFFSET 17.3 0 0
                    CHANNELS 3 Zrotation Yrotation Xrotation
                    End Site { OFFSET 5.0 0 0 }
                }
            }
        }
    }
    JOINT RightUpLeg
    {
        OFFSET 0 0 -10.0
        CHANNELS 3 Zrotation Yrotation Xrotation
        JOINT RightLeg
        {
            OFFSET 43.5 0 0
            CHANNELS 3 Zrotation Yrotation Xrotation
            JOINT RightFoot
            {
                OFFSET 42.3 0 0
                CHANNELS 3 Zrotation Yrotation Xrotation
                JOINT RightToe
                {
                    OFFSET 17.3 0 0
                    CHANNELS 3 Zrotation Yrotation Xrotation
                    End Site { OFFSET 5.0 0 0 }
                }
            }
        }
    }
    JOINT Spine
    {
        OFFSET 15.0 0 0
        CHANNELS 3 Zrotation Yrotation Xrotation
        JOINT Spine1
        {
            OFFSET 18.0 0 0
            CHANNELS 3 Zrotation Yrotation Xrotation
            JOINT Spine2
            {
                OFFSET 18.0 0 0
                CHANNELS 3 Zrotation Yrotation Xrotation
                JOINT Neck
                {
                    OFFSET 15.0 0 0
                    CHANNELS 3 Zrotation Yrotation Xrotation
                    JOINT Head
                    {
                        OFFSET 12.0 0 0
                        CHANNELS 3 Zrotation Yrotation Xrotation
                        End Site { OFFSET 10.0 0 0 }
                    }
                }
            }
        }
    }
}
MOTION
Frames: 8
Frame Time: 0.0333333
"""
    # 14 joints: root 6ch + 13 * 3ch = 45 channels; rotate LeftUpLeg/RightUpLeg -90 deg Z so legs hang down, Spine +90 deg Z up
    rows: list[str] = []
    for f in range(8):
        vals = [0.0, 91.0, float(f) * 3.0, 0.0, 0.0, 0.0]
        # LeftUpLeg (-90 Z), LeftLeg, LeftFoot, LeftToe
        vals.extend([-90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        # RightUpLeg (-90 Z), RightLeg, RightFoot, RightToe
        vals.extend([-90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        # Spine (+90 Z), Spine1, Spine2, Neck, Head
        vals.extend([90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        rows.append(" ".join(f"{v:.3f}" for v in vals))
    path.write_text(text + "\n".join(rows) + "\n", encoding="utf-8")


def test_classic_bvh_catalog_schema_and_source_coverage() -> None:
    """Catalog defines 15 verified optical mocap clips spanning Bandai Namco, SFU, and LAFAN1."""
    data = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    clips = data["clips"]
    assert data["clip_count"] == len(clips)
    assert len(clips) >= 15
    sources = {c["source"] for c in clips}
    assert {"bandai", "sfu", "lafan1"}.issubset(sources)
    categories = {c["category"] for c in clips}
    assert {"boxing", "martial_arts", "taichi", "dance", "locomotion"}.issubset(categories)
    for c in clips:
        assert c["clip_id"]
        assert c["license"]
        assert ("url" in c) or ("archive_url" in c and "zip_member" in c)


def test_bandai_namco_6ch_child_hips_and_suffix_bones_parse_in_metres(tmp_path: Path) -> None:
    """Bandai Namco 6-channel child Hips translations and _L/_R suffix bones map cleanly to SMPL-22."""
    bvh = tmp_path / "bandai_sample.bvh"
    _write_bandai_style_bvh(bvh)
    kin = load_bvh_as_kinematics(bvh, target_fps=30.0, map_to_smpl22=True)
    assert kin.frame_count == 12
    assert kin.joint_positions.shape == (12, 22, 3)

    # Child Hips translated 5cm/frame -> 0.55m over 11 intervals (must NOT be ignored!)
    z_disp = float(kin.joint_positions[-1, 0, 2] - kin.joint_positions[0, 0, 2])
    assert 0.50 <= z_disp <= 0.60, f"Expected ~0.55m child-Hips Z motion, got {z_disp:.3f}m"

    # Left/right wrist mapped from Hand_L / Hand_R (distinct X coordinates!)
    lw_x = float(kin.joint_positions[0, 20, 0])
    rw_x = float(kin.joint_positions[0, 21, 0])
    assert lw_x - rw_x > 1.2, (
        f"Expected symmetric Bandai _L/_R arms (~1.44m span), got {lw_x - rw_x:.3f}m"
    )

    # Standing height in metres (NOT cm)
    head_y = float(kin.joint_positions[0, 15, 1])
    assert 1.35 <= head_y <= 1.80, f"Expected adult metre height, got {head_y:.3f}m"


def test_lafan1_x_aligned_cm_auto_scale_and_start_frame_slicing(tmp_path: Path) -> None:
    """LAFAN1 X-aligned rest pose auto-scales cm -> m (never 100m!) and respects start_frame."""
    bvh = tmp_path / "lafan1_sample.bvh"
    _write_lafan1_x_aligned_cm_bvh(bvh)
    kin = load_bvh_as_kinematics(
        bvh, target_fps=30.0, start_frame=3, max_frames=4, map_to_smpl22=True
    )
    assert kin.frame_count == 4
    # Thigh (43.5cm) + Shin (42.3cm) -> 0.858m -> standing head_y ~ 1.64m
    head_y = float(kin.joint_positions[0, 15, 1])
    assert 1.40 <= head_y <= 1.95, f"LAFAN1 cm auto-scale failed: head_y={head_y:.3f}m"
