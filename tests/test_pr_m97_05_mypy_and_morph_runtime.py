# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Regression tests for PLAN-M97-M101 PR-M97-05 (NEG-M97-05).

Verifies real runtime fixes surfaced by strict mypy:
  - morph/perception.py calibrate_revolve_from_photo() C++ pycaelum bridge constructs
    a valid RevolveCalibrationResult with the real dataclass fields (no swallowed TypeError).
  - morph/_mcp_live_route_step.py uses synapse.io.png.encode_png_stdlib instead of
    non-existent synapse.io.png.write_png_rgb.
"""

from __future__ import annotations

import types
from pathlib import Path

import numpy as np
import pytest
from synapse.morph import perception
from synapse.morph.perception import LoadedPhotoView, calibrate_revolve_from_photo
from synapse.morph.revolve_calibrator import RevolveCalibrationResult


def test_neg_m97_05_calibrate_revolve_cpp_bridge_constructs_valid_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pycaelum C++ path in calibrate_revolve_from_photo must return RevolveCalibrationResult."""
    fake_pycaelum = types.SimpleNamespace(
        calibrate_revolve_dual_ellipse=lambda _mask, _w, _h, n: {
            "roll_deg": 2.5,
            "elevation_deg": 12.0,
            "distance_ratio": 5.5,
            "fov_deg": 38.0,
            "y_center_norm": 0.48,
            "r_rim": 0.045,
            "r_base": 0.038,
            "calib_mode": "dual_ellipse",
            "reprojection_residual_px": 0.4,
            "profile_y_norm": np.linspace(0.0, 1.0, n).tolist(),
            "profile_r_true": [0.04] * n,
            "landmarks": {"rim_y": 0.9},
            "is_calibrated": True,
        }
    )
    monkeypatch.setattr(perception, "_try_import_pycaelum", lambda: fake_pycaelum)

    mask = np.zeros((32, 32), dtype=np.bool_)
    mask[6:26, 10:22] = True
    view = LoadedPhotoView(
        image_uri="file:///tmp/test.png",
        view_hint="front",
        rgb=np.zeros((32, 32, 3), dtype=np.float64),
        foreground_mask=mask,
        contour_xy=(),
    )
    res = calibrate_revolve_from_photo(view, num_profile_samples=16)
    assert isinstance(res, RevolveCalibrationResult)
    assert res.roll_deg == pytest.approx(2.5)
    assert res.elevation_deg == pytest.approx(12.0)
    assert res.fov_deg == pytest.approx(38.0)
    assert len(res.profile_r_true) == 16


def test_neg_m97_05_mcp_live_route_step_has_no_broken_write_png_rgb_import() -> None:
    """_mcp_live_route_step.py & _mcp_route_eval.py must use synapse.io.png, never missing write_png_rgb."""
    morph_dir = Path(__file__).resolve().parents[1] / "python" / "synapse" / "morph"
    step_src = (morph_dir / "_mcp_live_route_step.py").read_text(encoding="utf-8")
    eval_src = (morph_dir / "_mcp_route_eval.py").read_text(encoding="utf-8")
    assert "write_png_rgb" not in step_src
    assert "write_png_rgb" not in eval_src
    assert "encode_png_stdlib" in eval_src
