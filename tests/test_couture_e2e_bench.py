"""Tests for SYN-RFC-0076 / PR-EV07: Couture S1->S6 E2E bench & HairGroom curve routing fix."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.bench.couture_e2e_bench import run_couture_e2e_bench
from synapse.errors import ContractValidationError, ExitCode, QualityGateError
from synapse.recon.domains.base import AssetReconExecution, AssetReconSpec, DomainReconContext
from synapse.recon.domains.orchestrator import (
    _resolve_domain_serving_endpoint,
    run_domain_recon_pipeline,
)

from scripts.run_couture_e2e_bench import main as couture_e2e_cli

REPO_ROOT = Path(__file__).resolve().parent.parent
COUTURE_MANIFEST = REPO_ROOT / "benchmarks" / "couture_bench" / "manifest_v1.json"


def test_couture_e2e_fast_cli_and_stage_gates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR-EV07 Done Definition: Couture S1->S6 fast gate passes cleanly and catches optics/penetration."""
    out_dir = tmp_path / "couture_e2e"
    rc = couture_e2e_cli(
        [
            "--manifest",
            str(COUTURE_MANIFEST),
            "--mode",
            "fast",
            "--output-dir",
            str(out_dir),
            "--write-baseline",
            "--json",
        ]
    )
    assert rc == int(ExitCode.OK)
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert len(payload["stages"]) == 6
    assert payload["failed_stages"] == []
    assert (out_dir / "baseline_v1.json").is_file()

    # Baked grey transparent collapse -> S4 fails (ExitCode 40)
    with pytest.raises(QualityGateError) as exc_grey:
        run_couture_e2e_bench(
            COUTURE_MANIFEST,
            mode="fast",
            inject_baked_grey=True,
            raise_on_fail=True,
        )
    assert exc_grey.value.exit_code == ExitCode.CIRCUIT_BREAKER

    # Wearable slot penetration > 1.0mm -> S5 fails (ExitCode 40)
    with pytest.raises(QualityGateError) as exc_pen:
        run_couture_e2e_bench(
            COUTURE_MANIFEST,
            mode="fast",
            inject_penetration_mm=8.0,
            raise_on_fail=True,
        )
    assert exc_pen.value.exit_code == ExitCode.CIRCUIT_BREAKER


def test_hairgroom_serving_endpoint_routing_and_commercial_gate() -> None:
    """RV-469-07: hairstep/strand no longer route to /v1/trellis; commercial_only=True blocks hairstep."""
    ep_nc, svc_nc = _resolve_domain_serving_endpoint("http://127.0.0.1:8080", "hairstep_strand_v1")
    assert ep_nc.endswith("/v1/hairstep_strand_v1")
    assert svc_nc == "hairstep_strand_v1"

    ep_comm, svc_comm = _resolve_domain_serving_endpoint(
        "http://127.0.0.1:8080", "hair_strand_comm"
    )
    assert ep_comm.endswith("/v1/hair_strand_comm")
    assert svc_comm == "hair_strand_comm"

    # Explicitly requesting non-commercial hairstep_strand_v1 under commercial_only=True -> ExitCode 10
    spec_nc = AssetReconSpec(
        asset_id="H_NC_TEST",
        domain="hair_groom",
        representation="strand_curves",
        topology_policy="curve_bundle",
        spdx_license="CC0-1.0",
        execution=AssetReconExecution(
            model_id="hairstep_strand_v1",
            commercial_only=True,
        ),
    )
    ctx = DomainReconContext(
        asset_id="H_NC_TEST",
        views_rgba=[np.zeros((32, 32, 4), dtype=np.uint8)],
        camera_rig={},
    )
    with pytest.raises(ContractValidationError) as exc_info:
        run_domain_recon_pipeline(spec_nc, ctx, allow_procedural_fallback=True)
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR
