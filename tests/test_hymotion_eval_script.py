"""Tests for PR-HM07: run_hymotion_eval.py CPU fast gate and gpu-colab fail-closed guards."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest
from synapse.errors import ExitCode

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_hymotion_eval_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "run_hymotion_eval", REPO_ROOT / "scripts" / "run_hymotion_eval.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


hymotion_eval = _load_hymotion_eval_module()


def test_hymotion_eval_cpu_fast_json_all_6_categories(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = hymotion_eval.main(
        [
            "--mode",
            "cpu-fast",
            "--territory",
            "US",
            "--allow-restricted-community",
            "--output-dir",
            str(tmp_path / "out"),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["clip_count"] == 6
    assert payload["commercial_allowed"] is False
    assert payload["license_id"] == "Tencent-HY-Motion-1.0-Community"
    assert payload["ssae_summary"]["is_measured"] is False
    assert payload["ssae_summary"]["overall_score_0_100"] is None
    assert Path(payload["html_report"]).is_file()
    assert Path(payload["json_report"]).is_file()
    html_text = Path(payload["html_report"]).read_text(encoding="utf-8")
    assert "Semantic (SSAE) (N/A)" in html_text
    assert all(c["glb_animated_joints"] == 65 for c in payload["clips"])
    assert all(c["max_bone_length_drift_mm"] <= 0.02 for c in payload["clips"])


def test_hymotion_eval_blocks_eu_territory_and_missing_opt_in(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_eu = hymotion_eval.main(
        [
            "--mode",
            "cpu-fast",
            "--territory",
            "DE",
            "--allow-restricted-community",
            "--output-dir",
            str(tmp_path / "eu"),
            "--json",
        ]
    )
    assert rc_eu == int(ExitCode.CONTRACT_ERROR)
    err = json.loads(capsys.readouterr().out)
    assert err["agent_fix_hint"]

    rc_no_opt = hymotion_eval.main(
        [
            "--mode",
            "cpu-fast",
            "--territory",
            "US",
            "--output-dir",
            str(tmp_path / "no_opt"),
            "--json",
        ]
    )
    assert rc_no_opt == int(ExitCode.CONTRACT_ERROR)


def test_hymotion_eval_gpu_colab_fails_closed_without_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        hymotion_eval,
        "_probe_cuda_gpu",
        lambda: {"cuda_available": False, "device_name": "cpu", "vram_gb": 0.0},
    )
    rc = hymotion_eval.main(
        [
            "--mode",
            "gpu-colab",
            "--territory",
            "US",
            "--allow-restricted-community",
            "--output-dir",
            str(tmp_path / "gpu"),
            "--json",
        ]
    )
    assert rc == int(ExitCode.BACKEND_UNAVAILABLE)
    err = json.loads(capsys.readouterr().out)
    assert err["exit_code"] == 30
    assert err["agent_fix_hint"]
