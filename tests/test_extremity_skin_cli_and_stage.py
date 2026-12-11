# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI & JobBundle Stage #37 tests for SYN-RFC-0080 (PR-EX04)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.cli import main as cli_main
from synapse.io.png import write_png_stdlib
from synapse.pipeline.bundle_worker import _STAGE_HANDLERS, BundleManifest
from synapse.pipeline.stages import handle_extremity_skin_bake  # noqa: F401
from synapse.recon.skin_detail.extremity_ingest import build_extremity_region_mask_atlases


def _write_dual_extremity_plates(
    root: Path, *, domain: str = "hand_full", identical: bool = False
) -> tuple[Path, Path]:
    h, w = 96, 96
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    rng = np.random.default_rng(804)
    pores = rng.normal(0.0, 0.011, size=(h, w)).astype(np.float32)
    masks = build_extremity_region_mask_atlases(
        height=h,
        width=w,
        domain="foot_ankle" if domain == "foot_ankle" else "hand_full",
        side="l",
    )
    base = np.asarray([0.58, 0.42, 0.34], dtype=np.float32)[None, None, :]
    palm = np.asarray([0.14, 0.12, 0.10], dtype=np.float32)[None, None, :]
    albedo = np.clip(base + palm * masks.glabrous_mask[..., None], 0.05, 0.92)
    neu_f = -0.04 * np.cos(18.0 * np.pi * yy) * np.exp(-0.5 * ((yy - 0.38) / 0.16) ** 2)
    flx_f = (
        -0.25 * (np.sin(24.0 * np.pi * yy) ** 2) * np.exp(-0.5 * ((yy - 0.35) / 0.22) ** 2)
        - 0.24 * (np.sin(26.0 * np.pi * yy) ** 2) * np.exp(-0.5 * ((yy - 0.72) / 0.18) ** 2)
        + 0.18 * (np.cos(10.0 * np.pi * xx) ** 2) * np.exp(-0.5 * ((yy - 0.52) / 0.20) ** 2)
    )
    light = 0.92 + 0.16 * xx
    neu = np.clip((albedo + (neu_f + pores)[..., None]) * light[..., None], 0.02, 0.98)
    flx = (
        neu.copy()
        if identical
        else np.clip((albedo + (flx_f + pores * 0.7)[..., None]) * light[..., None], 0.02, 0.98)
    )
    neu_p = root / f"{domain}_neu.png"
    flx_p = root / f"{domain}_flx.png"
    write_png_stdlib(neu_p, np.round(neu * 255.0).astype(np.uint8))
    write_png_stdlib(flx_p, np.round(flx * 255.0).astype(np.uint8))
    return neu_p, flx_p


def test_cli_extremity_bake_and_verify_json_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    neu_p, flx_p = _write_dual_extremity_plates(tmp_path, domain="foot_ankle")
    out_dir = tmp_path / "foot_out"
    rc = cli_main(
        [
            "--json",
            "recon",
            "skin-detail",
            "extremity-bake",
            "--domain",
            "foot_ankle",
            "--side",
            "l",
            "--neutral",
            str(neu_p),
            "--flexed",
            str(flx_p),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    bank_path = Path(payload["bank_json_path"])
    assert bank_path.is_file()

    rc_v = cli_main(
        [
            "--json",
            "recon",
            "skin-detail",
            "extremity-verify",
            "--bank",
            str(bank_path),
        ]
    )
    assert rc_v == 0
    ver_payload = json.loads(capsys.readouterr().out)
    assert ver_payload["passed"] is True


def test_cli_extremity_exit_codes_10_20_40(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Exit 20: missing file
    rc_missing = cli_main(
        [
            "--json",
            "recon",
            "skin-detail",
            "extremity-bake",
            "--neutral",
            str(tmp_path / "missing_n.png"),
            "--flexed",
            str(tmp_path / "missing_f.png"),
            "--out",
            str(tmp_path / "out_20"),
        ]
    )
    assert rc_missing == 20
    err20 = json.loads(capsys.readouterr().out)
    assert "agent_fix_hint" in err20

    neu_p, flx_p = _write_dual_extremity_plates(tmp_path, domain="hand_full")
    # Exit 10: displacement above hand ceiling (2.0 mm) -> NEG-EX06
    rc_10 = cli_main(
        [
            "--json",
            "recon",
            "skin-detail",
            "extremity-bake",
            "--domain",
            "hand_full",
            "--neutral",
            str(neu_p),
            "--flexed",
            str(flx_p),
            "--displacement-max-mm",
            "3.5",
            "--out",
            str(tmp_path / "out_10"),
        ]
    )
    assert rc_10 == 10
    _ = capsys.readouterr()

    # Exit 40: identical neutral/flexed plates -> NEG-EX03 circuit breaker
    neu_id, flx_id = _write_dual_extremity_plates(tmp_path, domain="hand_full", identical=True)
    rc_40 = cli_main(
        [
            "--json",
            "recon",
            "skin-detail",
            "extremity-bake",
            "--domain",
            "hand_full",
            "--neutral",
            str(neu_id),
            "--flexed",
            str(flx_id),
            "--out",
            str(tmp_path / "out_40"),
        ]
    )
    assert rc_40 == 40
    _ = capsys.readouterr()


def test_stage_37_extremity_skin_bake_executes(tmp_path: Path) -> None:
    assert "extremity_skin_bake" in _STAGE_HANDLERS
    neu_p, flx_p = _write_dual_extremity_plates(tmp_path, domain="hand_full")
    out_dir = tmp_path / "stage_out"
    manifest = BundleManifest(
        job_id="job-ex-01",
        stage="extremity_skin_bake",
        inputs={"neutral_plate": str(neu_p), "flexed_plate": str(flx_p)},
        outputs={"output_dir": str(out_dir)},
        params={"domain": "hand_full", "side": "r", "displacement_max_mm": 1.8},
    )
    summary = _STAGE_HANDLERS["extremity_skin_bake"](manifest)
    assert summary["anatomical_domain"] == "hand_full"
    assert summary["verification"]["passed"] is True
