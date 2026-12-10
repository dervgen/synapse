# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0079 PR-SW04: dual-pose TPS align, 3-band baker & NEG-SW03/04/07/08."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError
from synapse.recon.skin_detail.baker import (
    SkinDetailBakeConfig,
    bake_dual_pose_skin_detail,
)
from synapse.recon.skin_detail.contracts import (
    SkinWrinkleBankSpec,
    default_hand_wrinkle_bindings,
)
from synapse.recon.skin_detail.dual_pose_align import eval_tps_2d, fit_tps_2d
from synapse.recon.skin_detail.verifier import (
    verify_skin_wrinkle_arrays,
    verify_skin_wrinkle_bank_file,
)


def _make_synthetic_hand_plates(
    h: int = 128,
    w: int = 128,
    *,
    fitzpatrick_base_rgb: tuple[float, float, float] = (0.68, 0.50, 0.40),
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize neutral (extended) and flexed (creased) macro hand skin plates."""
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    rng = np.random.default_rng(79)
    pores = rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)

    # Neutral pose: gentle rest creases at MCP (y=0.30), PIP (y=0.55), DIP (y=0.78).
    neu_folds = (
        -0.05 * np.exp(-0.5 * ((yy - 0.30) / 0.020) ** 2) * np.cos(14.0 * np.pi * yy)
        - 0.05 * np.exp(-0.5 * ((yy - 0.55) / 0.020) ** 2) * np.cos(16.0 * np.pi * yy)
        - 0.04 * np.exp(-0.5 * ((yy - 0.78) / 0.018) ** 2) * np.cos(18.0 * np.pi * yy)
    )
    # Flexed pose: deep palm/inner creases (compression) + taut flattened dorsal ridge (stretch).
    flx_folds = (
        -0.24 * np.exp(-0.5 * ((yy - 0.28) / 0.025) ** 2) * np.sin(24.0 * np.pi * yy) ** 2
        - 0.22 * np.exp(-0.5 * ((yy - 0.54) / 0.025) ** 2) * np.sin(26.0 * np.pi * yy) ** 2
        + 0.16 * np.exp(-0.5 * ((yy - 0.78) / 0.030) ** 2) * np.cos(8.0 * np.pi * xx) ** 2
    )
    base = np.asarray(fitzpatrick_base_rgb, dtype=np.float32)[None, None, :]
    neu_rgb = np.clip(base + (neu_folds + pores)[..., None], 0.02, 0.98)
    flx_rgb = np.clip(base + (flx_folds + pores * 0.7)[..., None], 0.02, 0.98)
    return neu_rgb, flx_rgb


def test_tps_2d_interpolates_control_landmarks_accurately() -> None:
    src = np.array(
        [[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9], [0.5, 0.5], [0.5, 0.25]],
        dtype=np.float64,
    )
    dst = src + np.array(
        [[0.0, 0.0], [0.0, 0.0], [0.02, -0.03], [-0.02, -0.03], [0.0, -0.04], [0.01, -0.02]],
        dtype=np.float64,
    )
    wx, wy = fit_tps_2d(src, dst, regularization=1e-6)
    pred = eval_tps_2d(src, src, wx, wy)
    assert float(np.max(np.abs(pred - dst))) < 1e-3


def test_bake_dual_pose_hand_and_verify_from_disk(tmp_path: Path) -> None:
    neu_rgb, flx_rgb = _make_synthetic_hand_plates(128, 128)
    neu_lm = np.array(
        [[0.2, 0.2], [0.8, 0.2], [0.2, 0.8], [0.8, 0.8], [0.5, 0.55]],
        dtype=np.float64,
    )
    flx_lm = neu_lm + np.array(
        [[0.0, 0.0], [0.0, 0.0], [0.0, -0.02], [0.0, -0.02], [0.0, -0.015]],
        dtype=np.float64,
    )

    result = bake_dual_pose_skin_detail(
        neutral_plate_rgb=neu_rgb,
        flexed_plate_rgb=flx_rgb,
        output_dir=tmp_path / "hand_bake",
        config=SkinDetailBakeConfig(anatomical_domain="hand", displacement_max_mm=1.6),
        neutral_landmarks_norm=neu_lm,
        flexed_landmarks_norm=flx_lm,
    )
    assert result.verification.passed is True
    assert result.verification.exit_code == 0
    assert result.verification.dual_state_mean_angle_deg >= 3.5
    assert result.verification.compress_mean_z >= 0.92
    assert result.verification.delit_lr_imbalance_ratio <= 0.08
    assert result.bank_json_path is not None and result.bank_json_path.is_file()
    assert float(np.max(np.abs(result.displacement_mm))) <= 1.6 + 1e-4

    # Round-trip verify directly from serialized JSON + PNG files on disk.
    disk_report = verify_skin_wrinkle_bank_file(result.bank_json_path)
    assert disk_report.passed is True
    assert disk_report.exit_code == 0


def test_verifier_blocks_copied_static_normals_neg_sw04_and_directional_light_neg_sw03(
    tmp_path: Path,
) -> None:
    neu_rgb, flx_rgb = _make_synthetic_hand_plates(96, 96)
    result = bake_dual_pose_skin_detail(
        neutral_plate_rgb=neu_rgb,
        flexed_plate_rgb=flx_rgb,
        output_dir=tmp_path / "base",
    )

    # NEG-SW04: Copying compress_normal into stretch_normal MUST fail with exit_code=40.
    copied_report = verify_skin_wrinkle_arrays(
        bank=result.bank,
        compress_normal=result.compress_normal,
        stretch_normal=result.compress_normal.copy(),
        delit_albedo_rgb01=result.delit_albedo,
        region_mask_rgba=result.region_mask_rgba,
    )
    assert copied_report.passed is False
    assert copied_report.exit_code == 40
    assert any("NEG-SW04" in v for v in copied_report.violations)

    # NEG-SW03: Heavily side-lit albedo fails left/right imbalance gate.
    biased_albedo = np.ones((64, 64, 3), dtype=np.float32) * 0.5
    biased_albedo[:, :32, :] = 0.85
    biased_albedo[:, 32:, :] = 0.25
    lit_report = verify_skin_wrinkle_arrays(
        bank=result.bank,
        compress_normal=result.compress_normal,
        stretch_normal=result.stretch_normal,
        delit_albedo_rgb01=biased_albedo,
        region_mask_rgba=result.region_mask_rgba,
    )
    assert lit_report.passed is False
    assert lit_report.exit_code == 40
    assert any("NEG-SW03" in v for v in lit_report.violations)


def test_neg_sw07_displacement_ceiling_and_neg_sw08_strict_native(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="NEG-SW07"):
        SkinWrinkleBankSpec(
            displacement_max_mm=2.5,
            region_mask_maps=["mask0.png"],
            bindings=default_hand_wrinkle_bindings("l"),
        )

    neu_rgb, flx_rgb = _make_synthetic_hand_plates(64, 64)
    monkeypatch.setattr(
        "synapse.recon.skin_detail.baker.get_aether_geo",
        lambda: None,
    )
    with pytest.raises(BackendUnavailableError, match="NEG-SW08"):
        bake_dual_pose_skin_detail(
            neutral_plate_rgb=neu_rgb,
            flexed_plate_rgb=flx_rgb,
            output_dir=tmp_path / "strict_fail",
            config=SkinDetailBakeConfig(strict_native=True),
        )


def test_studio_gray_backdrop_plate_masks_out_background_for_neg_sw04(tmp_path: Path) -> None:
    """Plates with a uniform #808080 backdrop must mask out background so NEG-SW04 evaluates skin."""
    neu_inner, flx_inner = _make_synthetic_hand_plates(64, 64)
    bg = np.full((128, 128, 3), 0.5, dtype=np.float32)
    neu_studio = bg.copy()
    flx_studio = bg.copy()
    neu_studio[32:96, 32:96] = neu_inner
    flx_studio[32:96, 32:96] = flx_inner

    res = bake_dual_pose_skin_detail(
        neutral_plate_rgb=neu_studio,
        flexed_plate_rgb=flx_studio,
        output_dir=tmp_path / "studio_bg",
    )
    # Corners must be masked out to 0 in region_mask_rgba while central skin passes NEG-SW04.
    assert float(np.max(res.region_mask_rgba[:16, :16])) == 0.0
    assert res.verification.passed is True
    assert res.verification.dual_state_mean_angle_deg >= 3.5
