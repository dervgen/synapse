# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for FaceTexBench-v1 manifest, runner & Hard/Delta gates (PR-FT12, G-FT07)."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from synapse.bench.face_tex_bench import (
    FaceTexBenchManifest,
    aggregate_face_tex_scorecard,
    compare_face_tex_scorecard_to_baseline,
    evaluate_procedural_face_asset,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_MANIFEST = _REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v1.json"
_BASELINE = _REPO_ROOT / "benchmarks" / "face_tex_bench" / "baseline_v1.json"


def test_face_tex_manifest_schema_and_fast_suite_g_ft07(tmp_path: Path) -> None:
    manifest = FaceTexBenchManifest.load(_MANIFEST)
    assert len(manifest.assets) == 16
    fast_assets = manifest.select_assets("fast")
    assert len(fast_assets) == 4

    outcomes = [
        evaluate_procedural_face_asset(a, recipe="cpu_classical", resolution=64)
        for a in fast_assets
    ]
    sc = aggregate_face_tex_scorecard("fast", "cpu_classical", outcomes)
    assert sc.passed, f"Fast suite failed hard gates: {sc.hard_violations}"
    assert sc.composite_score >= 80.0
    assert sc.aggregate_metrics["light_flip_albedo_delta_e00"] <= 4.5
    assert sc.aggregate_metrics["transfer_normal_err_deg"] <= 1.5

    cmp_ok, rc_ok = compare_face_tex_scorecard_to_baseline(sc, _BASELINE)
    assert rc_ok == 0
    assert cmp_ok["passed"] is True

    # Inject artificially unreachable baseline -> triggers ExitCode 40 regression
    strict_base = tmp_path / "strict_base.json"
    strict_base.write_text(
        json.dumps(
            {
                "baselines": {
                    "fast": {
                        "cpu_classical": {
                            "metrics": {"light_flip_albedo_delta_e00": 0.0, "composite_score": 99.9}
                        }
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cmp_reg, rc_reg = compare_face_tex_scorecard_to_baseline(sc, strict_base)
    assert rc_reg == 40
    assert len(cmp_reg["regressions"]) >= 1


def test_run_face_tex_bench_script_cli_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    scripts_dir = str(_REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    run_face_tex_bench: Any = importlib.import_module("run_face_tex_bench")

    out_dir = tmp_path / "bench_out"
    rc = run_face_tex_bench.main(
        [
            "--version",
            "v1",
            "--manifest",
            str(_MANIFEST),
            "--mode",
            "fast",
            "--recipes",
            "cpu_classical",
            "--resolution",
            "64",
            "--baseline",
            str(_BASELINE),
            "--output-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["asset_count"] == 4
    assert Path(payload["output_paths"]["report_html"]).is_file()
    assert Path(payload["output_paths"]["scorecard_cpu_classical"]).is_file()
