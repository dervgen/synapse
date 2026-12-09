"""Tests for RFC 0094 PR-131-17: `synapse recon run-interaction-experiment` CLI."""

from __future__ import annotations

import importlib
import io
import json
import threading
from pathlib import Path
from unittest.mock import patch

import pytest
from dervgen_serving import create_http_server
from dervgen_serving.neural_models import export_reference_checkpoint
from synapse.cli import main_synapse
from synapse.errors import ExitCode


def test_run_interaction_experiment_cli_mock_and_commercial_fallback(tmp_path: Path) -> None:
    """G131-03 / PR-131-17: --allow-mock runs E2E and --commercial-refused routes to wan_vace."""
    out_ok = tmp_path / "exp_ok"
    cap_ok = io.StringIO()
    with patch("sys.stdout", cap_ok):
        rc_ok = main_synapse(
            [
                "--json",
                "recon",
                "run-interaction-experiment",
                "--allow-mock",
                "--prompt",
                "Dramatic two-actor cheek touch by candlelight",
                "--output",
                str(out_ok),
            ]
        )
    assert rc_ok == 0, cap_ok.getvalue()
    data_ok = json.loads(cap_ok.getvalue().strip())
    assert data_ok["status"] == "ok"
    assert data_ok["policy_state"] == "allowed"
    assert data_ok["fallback_route"] == "direct"
    assert data_ok["weights_mode"] == "mock"
    assert data_ok["interaction"]["final_interpenetration_ratio"] < 0.005
    assert (out_ok / "tactile_events.json").is_file()
    assert (out_ok / "experiment_report.json").is_file()

    # Commercial refusal -> deterministic Wan+VACE fallback (never silent empty exit 0)
    out_refused = tmp_path / "exp_refused"
    cap_ref = io.StringIO()
    with patch("sys.stdout", cap_ref):
        rc_ref = main_synapse(
            [
                "--json",
                "recon",
                "run-interaction-experiment",
                "--allow-mock",
                "--commercial-refused",
                "--prompt",
                "Shoulder strap slip and tender embrace",
                "--output",
                str(out_refused),
            ]
        )
    assert rc_ref == 0, cap_ref.getvalue()
    data_ref = json.loads(cap_ref.getvalue().strip())
    assert data_ref["policy_state"] == "fallback_wan_vace"
    assert data_ref["fallback_route"] == "wan_vace"


def test_run_interaction_experiment_cli_negative_adult_exit_10_and_missing_cas_exit_30(
    tmp_path: Path,
) -> None:
    """NEG-131-02/03: Explicit adult -> Exit 10; missing CAS without --allow-mock -> Exit 30."""
    cap_adult = io.StringIO()
    with patch("sys.stdout", cap_adult):
        rc_adult = main_synapse(
            [
                "--json",
                "recon",
                "run-interaction-experiment",
                "--prompt",
                "Explicit adult pornographic scene",
                "--output",
                str(tmp_path / "blocked"),
            ]
        )
    assert rc_adult == int(ExitCode.CONTRACT_ERROR)
    adult_json = json.loads(cap_adult.getvalue().strip())
    assert adult_json["exit_code"] == 10
    assert adult_json["agent_fix_hint"]

    cap_nocas = io.StringIO()
    with patch("sys.stdout", cap_nocas):
        rc_nocas = main_synapse(
            [
                "--json",
                "recon",
                "run-interaction-experiment",
                "--cas-dir",
                str(tmp_path / "empty_cas"),
                "--output",
                str(tmp_path / "missing_cas"),
            ]
        )
    assert rc_nocas == int(ExitCode.BACKEND_UNAVAILABLE)
    nocas_json = json.loads(cap_nocas.getvalue().strip())
    assert nocas_json["exit_code"] == 30


def test_run_interaction_experiment_cli_with_real_pytorch_cas(tmp_path: Path) -> None:
    """G131-02 / G131-07: Real PyTorch CAS weights run cleanly over HTTP serving without reverse import."""
    try:
        importlib.import_module("torch")
    except ImportError:
        pytest.skip("torch required for real CAS CLI test")

    cas_dir = tmp_path / "cas"
    for svc in ("multi_hmr", "buddi", "hamer", "smirk"):
        d = cas_dir / svc
        d.mkdir(parents=True)
        export_reference_checkpoint(svc, d / "model.pt")

    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=cas_dir,
        allow_mock=False,
        allow_synthetic_reference=True,
        allow_non_commercial=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        serving_url = f"http://127.0.0.1:{server.server_address[1]}"
        out_dir = tmp_path / "exp_cas"
        cap = io.StringIO()
        with patch("sys.stdout", cap):
            rc = main_synapse(
                [
                    "--json",
                    "recon",
                    "run-interaction-experiment",
                    "--serving-url",
                    serving_url,
                    "--output",
                    str(out_dir),
                ]
            )
        assert rc == 0, cap.getvalue()
        data = json.loads(cap.getvalue().strip())
        assert data["weights_mode"] == "real_cas"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)
