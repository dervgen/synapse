"""Unit tests for ``synapse bench recon`` CLI and ``recon_bench_eval`` JobBundle stage (PR-RB12)."""

from __future__ import annotations

import json
from pathlib import Path

from synapse.cli._app import main_synapse
from synapse.pipeline.bundle_worker import BundleManifest, get_registered_stages

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_synapse_bench_recon_cli_json_envelope(tmp_path: Path, capsys: object) -> None:
    rc = main_synapse(
        [
            "bench",
            "recon",
            "--manifest",
            str(REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"),
            "--recipes-file",
            str(REPO_ROOT / "benchmarks" / "recon_bench" / "recipes_v1.yaml"),
            "--mode",
            "fast",
            "--models",
            "replay",
            "--recipes",
            "raw_baseline",
            "--eval-resolution",
            "48",
            "--output-dir",
            str(tmp_path),
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()  # type: ignore[attr-defined]
    payload = json.loads(captured.out)
    assert payload["status"] == "ok"
    assert (tmp_path / "report.html").is_file()


def test_recon_bench_eval_stage_registered_and_executes(tmp_path: Path) -> None:
    import synapse.pipeline.stages as stages

    assert "recon_bench_eval" in get_registered_stages()

    manifest = BundleManifest(
        job_id="job-recon-bench-test",
        stage="recon_bench_eval",
        inputs={
            "manifest": str(REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"),
            "recipes": str(REPO_ROOT / "benchmarks" / "recon_bench" / "recipes_v1.yaml"),
        },
        outputs={"report_dir": str(tmp_path)},
        params={
            "mode": "fast",
            "models": ["replay"],
            "recipes": ["raw_baseline"],
            "eval_resolution": 48,
        },
    )
    res = stages.handle_recon_bench_eval(manifest)
    assert res["exit_code"] == 0
    assert (tmp_path / "ablation_summary.json").is_file()
