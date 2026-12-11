# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI & JobBundle Stage #39 tests for SYN-RFC-0082 (PR-OG05)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.cli import main as cli_main
from synapse.pipeline.bundle_worker import _STAGE_HANDLERS, BundleManifest
from synapse.pipeline.stages import handle_oral_auricular_micro_groom  # noqa: F401
from synapse.recon.face_tex.topology import build_canonical_head_template


def _write_inputs(root: Path, *, meta_extra: dict[str, object] | None = None) -> tuple[Path, Path]:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=16, lon_steps=20)
    mesh_p = root / "head_mesh.npz"
    np.savez(mesh_p, vertices=tpl.vertices, faces=tpl.faces, uvs=tpl.uvs)
    meta: dict[str, object] = {
        "skin_rgb": [0.60, 0.44, 0.36],
        "age_years": 38.0,
        "beard_category": "medium_beard",
        "terminal_regions": ["forearm", "calf"],
        "license_spdx": "Apache-2.0",
    }
    if meta_extra:
        meta.update(meta_extra)
    in_p = root / "input_manifest.json"
    in_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return in_p, mesh_p


def test_cli_oral_groom_run_and_verify_json_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    in_p, mesh_p = _write_inputs(tmp_path)
    out_dir = tmp_path / "og_out"
    rc = cli_main(
        [
            "--json",
            "recon",
            "oral-groom",
            "run",
            "--input",
            str(in_p),
            "--mesh",
            str(mesh_p),
            "--modes",
            "facs12,oral,micro_groom",
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["passed"] is True
    assert payload["checks"]["facs12_zone_count"] is True
    assert payload["checks"]["NEG-OG01"] is True
    assert payload["checks"]["NEG-OG02"] is True
    assert payload["checks"]["NEG-OG04"] is True
    assert payload["checks"]["NEG-OG06"] is True

    rc_v = cli_main(
        [
            "--json",
            "recon",
            "oral-groom",
            "verify",
            "--bundle",
            str(out_dir),
        ]
    )
    assert rc_v == 0
    ver = json.loads(capsys.readouterr().out)
    assert ver["passed"] is True


def test_cli_oral_groom_exit_codes_10_20_30(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Exit 20: missing input
    rc_20 = cli_main(
        [
            "--json",
            "recon",
            "oral-groom",
            "run",
            "--input",
            str(tmp_path / "missing.json"),
            "--mesh",
            str(tmp_path / "missing.npz"),
            "--out",
            str(tmp_path / "o20"),
        ]
    )
    assert rc_20 == 20
    assert "agent_fix_hint" in json.loads(capsys.readouterr().out)

    # Exit 10: NEG-OG06 disallowed intimate region under commercial_general
    in_bad, mesh_p = _write_inputs(tmp_path, meta_extra={"terminal_regions": ["pubic"]})
    rc_10 = cli_main(
        [
            "--json",
            "recon",
            "oral-groom",
            "run",
            "--input",
            str(in_bad),
            "--mesh",
            str(mesh_p),
            "--modes",
            "micro_groom",
            "--out",
            str(tmp_path / "o10"),
        ]
    )
    assert rc_10 == 10
    _ = capsys.readouterr()

    # Exit 30: NEG-OG08 require GPU without serving backend -> Fail-Closed
    in_ok, mesh_p2 = _write_inputs(tmp_path / "gpu_case" if False else tmp_path)
    rc_30 = cli_main(
        [
            "--json",
            "recon",
            "oral-groom",
            "run",
            "--input",
            str(in_ok),
            "--mesh",
            str(mesh_p2),
            "--modes",
            "facs12",
            "--require-gpu",
            "--out",
            str(tmp_path / "o30"),
        ]
    )
    assert rc_30 == 30
    _ = capsys.readouterr()


def test_stage_39_oral_auricular_micro_groom_executes(tmp_path: Path) -> None:
    assert "oral_auricular_micro_groom" in _STAGE_HANDLERS
    in_p, mesh_p = _write_inputs(tmp_path)
    manifest = BundleManifest(
        job_id="job-og-01",
        stage="oral_auricular_micro_groom",
        inputs={"input_manifest": str(in_p), "mesh_path": str(mesh_p)},
        outputs={"output_dir": str(tmp_path / "stage_og_out")},
        params={"modes": ["facs12", "oral", "micro_groom"]},
    )
    summary = _STAGE_HANDLERS["oral_auricular_micro_groom"](manifest)
    assert summary["passed"] is True
    assert summary["compliance_scope"] == "commercial_general"
