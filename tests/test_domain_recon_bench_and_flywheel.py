"""End-to-end tests for multi-domain benchmark suites, HTML report, RSI flywheel, CLI & stages."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.bench.domain_recon_bench import (
    build_procedural_domain_context,
    run_domain_recon_bench,
)
from synapse.cli import main_synapse
from synapse.errors import ExitCode
from synapse.pipeline.bundle_worker import _STAGE_HANDLERS, BundleManifest
from synapse.recon.domains import AssetReconSpec, run_domain_recon_pipeline
from synapse.rsi import (
    DomainPreferenceRouter,
    PreferencePair,
    evaluate_domain_monotonic_promotion,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DOMAINS_DIR = REPO_ROOT / "benchmarks" / "recon_bench" / "domains"


def test_all_four_domain_suites_full_and_degraded_l1_healing(tmp_path: Path) -> None:
    suites = [
        DOMAINS_DIR / "hair_suite_v1.json",
        DOMAINS_DIR / "apparel_suite_v1.json",
        DOMAINS_DIR / "footwear_suite_v1.json",
        DOMAINS_DIR / "jewelry_suite_v1.json",
    ]
    # 1. Clean full sweep (32 graded assets across 4 domains)
    res_clean = run_domain_recon_bench(suites, mode="full", output_dir=tmp_path / "clean")
    assert res_clean["passed"] is True
    assert res_clean["exit_code"] == int(ExitCode.OK)
    assert len(res_clean["suites"]) == 4
    total_assets = sum(len(s["results"]) for s in res_clean["suites"])
    assert total_assets == 32
    html_text = Path(res_clean["report_html"]).read_text(encoding="utf-8")
    assert "Synapse Common Backbone + Domain Packs" in html_text
    assert "http://" not in html_text and "https://" not in html_text

    # 2. Degraded stress sweep: L1 self-healing recovers all 4 domains
    res_deg = run_domain_recon_bench(
        suites,
        mode="fast",
        inject_degradation=True,
        output_dir=tmp_path / "degraded",
    )
    assert res_deg["passed"] is True
    for s in res_deg["suites"]:
        assert s["l1_repaired_pass_count"] >= 1


def test_domain_rsi_preference_router_and_dual_suite_promotion_gate() -> None:
    router = DomainPreferenceRouter()
    spec = AssetReconSpec(
        asset_id="shoe_flywheel_01",
        domain="footwear",
        sub_category="crystal_stiletto",
        representation="part_assembly_glb",
        topology_policy="manifold_with_cavity",
        domain_params={"heel_height_m": 0.108, "min_parts": 3},
    )
    ctx_bad, _ = build_procedural_domain_context(spec, inject_degradation=True)
    res = run_domain_recon_pipeline(spec, ctx_bad)
    assert res.triage == "L1_REPAIRED_PASS"

    sample = router.record_run_result(
        res,
        rejected_uri="s3://dervgen/tmp/shoe_bad.glb",
        chosen_uri="s3://dervgen/tmp/shoe_repaired.glb",
    )
    assert sample is not None
    assert router.counts_by_domain()["footwear"] == 1

    golden = [
        PreferencePair(
            pair_id="gold_fw_01",
            prompt="golden crystal shoe anchor",
            chosen_uri="s3://dervgen/golden/shoe_good.glb",
            rejected_uri="s3://dervgen/golden/shoe_bad.glb",
            source="golden",
            category="domain_footwear",
            is_golden=True,
        )
    ]
    dataset = router.build_domain_dataset("footwear", golden_anchors=golden, min_golden_ratio=0.20)
    assert len(dataset) >= 2
    golden_ratio = sum(1 for p in dataset if p.is_golden) / len(dataset)
    assert golden_ratio >= 0.20

    # Dual-suite promotion: PASS when target improves & core holds
    promo_ok = evaluate_domain_monotonic_promotion(
        "footwear",
        baseline_domain_scores={"F01": 80.0, "F02": 82.0},
        candidate_domain_scores={"F01": 86.0, "F02": 85.0},
        baseline_core_scores={"R01": 90.0, "R08": 85.0},
        candidate_core_scores={"R01": 90.0, "R08": 85.1},
    )
    assert promo_ok.promoted is True
    assert promo_ok.domain_delta > 0.0

    # Dual-suite promotion: REJECT when core regresses (catastrophic forgetting guard)
    promo_forgot = evaluate_domain_monotonic_promotion(
        "footwear",
        baseline_domain_scores={"F01": 80.0, "F02": 82.0},
        candidate_domain_scores={"F01": 92.0, "F02": 93.0},
        baseline_core_scores={"R01": 90.0, "R08": 85.0},
        candidate_core_scores={"R01": 86.0, "R08": 85.0},
    )
    assert promo_forgot.promoted is False
    assert len(promo_forgot.core_asset_regressions) == 1


def test_cli_list_run_and_bench_recon_domain(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc_list = main_synapse(["recon", "list-domains", "--json"])
    assert rc_list == 0
    out_list = json.loads(capsys.readouterr().out)
    assert out_list["count"] >= 5

    spec_file = tmp_path / "spec_jewelry.json"
    spec_file.write_text(
        json.dumps(
            {
                "schema": "dervgen.asset_recon_spec.v1",
                "asset_id": "cli_ring_01",
                "domain": "jewelry",
                "sub_category": "diamond_ring",
                "representation": "part_assembly_glb",
                "domain_params": {
                    "target_inner_diameter_mm": 17.0,
                    "min_expected_genus": 1,
                    "has_gemstones": True,
                },
            }
        ),
        encoding="utf-8",
    )
    rc_run = main_synapse(
        [
            "recon",
            "run-domain",
            "--spec",
            str(spec_file),
            "--procedural-smoke",
            "--inject-degradation",
            "--output-dir",
            str(tmp_path / "run_out"),
            "--json",
        ]
    )
    assert rc_run == 0
    out_run = json.loads(capsys.readouterr().out)
    assert out_run["triage"] == "L1_REPAIRED_PASS"

    rc_bench = main_synapse(
        [
            "bench",
            "recon-domain",
            "--domain",
            "all",
            "--suites-dir",
            str(DOMAINS_DIR),
            "--mode",
            "fast",
            "--output-dir",
            str(tmp_path / "bench_out"),
            "--json",
        ]
    )
    assert rc_bench == 0
    out_bench = json.loads(capsys.readouterr().out)
    assert out_bench["passed"] is True
    assert len(out_bench["suites"]) == 4

    # Invalid domain filter fails closed with exit 10
    rc_bad = main_synapse(["bench", "recon-domain", "--domain", "unknown_cat", "--json"])
    assert rc_bad == int(ExitCode.CONTRACT_ERROR)
    capsys.readouterr()


def test_job_bundle_worker_stages_registered_and_executable(tmp_path: Path) -> None:
    import synapse.pipeline.stages.recon  # noqa: F401

    run_handler = _STAGE_HANDLERS.get("domain_recon_run")
    bench_handler = _STAGE_HANDLERS.get("domain_recon_bench")
    assert run_handler is not None
    assert bench_handler is not None

    m_run = BundleManifest(
        job_id="job_dom_run_01",
        stage="domain_recon_run",
        params={
            "spec": {
                "schema": "dervgen.asset_recon_spec.v1",
                "asset_id": "stage_hair_01",
                "domain": "hair_groom",
                "representation": "strand_curves",
                "topology_policy": "curve_bundle",
            },
            "procedural_smoke": True,
            "inject_degradation": True,
            "output_dir": str(tmp_path / "stage_run_out"),
        },
    )
    res_run = run_handler(m_run)
    assert res_run["passed"] is True
    assert res_run["triage"] == "L1_REPAIRED_PASS"

    m_bench = BundleManifest(
        job_id="job_dom_bench_01",
        stage="domain_recon_bench",
        params={
            "suites_dir": str(DOMAINS_DIR),
            "mode": "fast",
            "output_dir": str(tmp_path / "stage_bench_out"),
        },
    )
    res_bench = bench_handler(m_bench)
    assert res_bench["passed"] is True
    assert len(res_bench["suites"]) == 4
