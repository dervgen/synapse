# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI & JobBundle stage tests for SYN-RFC-0079 PR-SW05 (skin-detail bake/verify + stage)."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from synapse.cli import main as cli_main
from synapse.io.png import write_png_stdlib
from synapse.pipeline.registry import BundleManifest
from synapse.pipeline.stages.blueprint import handle_skin_detail_bake
from synapse.recon.blueprint.schema import BlueprintPartManifestV1


def _write_dual_pose_fixture(root: Path) -> tuple[Path, Path]:
    h, w = 96, 96
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    base = np.array([0.66, 0.49, 0.39], dtype=np.float32)[None, None, :]
    neu_f = -0.05 * np.exp(-0.5 * ((yy - 0.55) / 0.022) ** 2) * np.cos(16.0 * np.pi * yy) + 0.0 * xx
    flx_f = (
        -0.25 * np.exp(-0.5 * ((yy - 0.54) / 0.025) ** 2) * np.sin(24.0 * np.pi * yy) ** 2
        + 0.18 * np.exp(-0.5 * ((yy - 0.78) / 0.030) ** 2) * np.cos(8.0 * np.pi * xx) ** 2
    )
    neu = np.round(np.clip(base + neu_f[..., None], 0.02, 0.98) * 255.0).astype(np.uint8)
    flx = np.round(np.clip(base + flx_f[..., None], 0.02, 0.98) * 255.0).astype(np.uint8)
    neu_p = write_png_stdlib(root / "neutral.png", neu)
    flx_p = write_png_stdlib(root / "flexed.png", flx)
    return neu_p, flx_p


def test_cli_skin_detail_bake_and_verify_roundtrip(tmp_path: Path) -> None:
    neu_p, flx_p = _write_dual_pose_fixture(tmp_path)
    out_dir = tmp_path / "baked_hand"

    buf_bake = io.StringIO()
    with redirect_stdout(buf_bake):
        rc_bake = cli_main(
            [
                "recon",
                "skin-detail",
                "bake",
                "--neutral-plate",
                str(neu_p),
                "--flexed-plate",
                str(flx_p),
                "--output",
                str(out_dir),
                "--domain",
                "hand",
                "--side",
                "l",
                "--displacement-max-mm",
                "1.6",
                "--json",
            ]
        )
    assert rc_bake == 0
    bake_payload = json.loads(buf_bake.getvalue())
    assert bake_payload["passed"] is True
    assert bake_payload["exit_code"] == 0
    bank_json = Path(bake_payload["bank_json_path"])
    assert bank_json.is_file()

    buf_verify = io.StringIO()
    with redirect_stdout(buf_verify):
        rc_verify = cli_main(["recon", "skin-detail", "verify", "--bank", str(bank_json), "--json"])
    assert rc_verify == 0
    verify_payload = json.loads(buf_verify.getvalue())
    assert verify_payload["passed"] is True

    # NEG-SW07 invalid displacement returns deterministic exit code 10.
    buf_bad = io.StringIO()
    with redirect_stdout(buf_bad):
        rc_bad = cli_main(
            [
                "recon",
                "skin-detail",
                "bake",
                "--neutral-plate",
                str(neu_p),
                "--flexed-plate",
                str(flx_p),
                "--output",
                str(tmp_path / "bad_disp"),
                "--displacement-max-mm",
                "3.2",
                "--json",
            ]
        )
    assert rc_bad == 10


def test_job_bundle_stage_skin_detail_bake_and_bp02_pilot_manifest(tmp_path: Path) -> None:
    neu_p, flx_p = _write_dual_pose_fixture(tmp_path)
    res = handle_skin_detail_bake(
        BundleManifest(
            schema_version="synapse.job_bundle.v1.0",
            job_id="job-sw05-hand-pilot",
            stage="skin_detail_bake",
            inputs={"neutral_plate": str(neu_p), "flexed_plate": str(flx_p)},
            outputs={"output_dir": str(tmp_path / "stage_out")},
            params={"domain": "hand", "side": "l", "displacement_max_mm": 1.6},
        )
    )
    assert res["passed"] is True
    assert res["exit_code"] == 0

    pilot_path = (
        Path(__file__).resolve().parents[1]
        / "benchmarks"
        / "blueprint_bench"
        / "bp02_hand_detail_reference_pilot.json"
    )
    pilot = BlueprintPartManifestV1.model_validate_json(pilot_path.read_text(encoding="utf-8"))
    assert pilot.detail_reference is not None
    assert pilot.detail_reference.training_allowed is False
