"""PLAN-0160 PR-160-07 tests: 13-probe QuadJevCritic, logsumexp, JevViewBundle <=8 & Cascade."""

from __future__ import annotations

import math

import pytest
from dervgen_serving.schemas import VISUAL_JEV_SERVING_METADATA
from pydantic import ValidationError
from synapse.errors import ContractValidationError
from synapse.inspect.jev_critic import (
    ALL_DEFECT_PROBES,
    MAX_IMAGES_PER_PROMPT,
    PROBE_REGISTRY,
    CascadeJevTransport,
    HttpJevTransport,
    JevViewBundle,
    MockJevTransport,
    QuadJevCritic,
    VisualJevCritic,
    _extract_yes_no_logprobs,
)
from synapse.inspect.schemas import CalibrationProfileV1, InspectionReport


def test_logsumexp_aggregates_bpe_token_variants_and_rejects_missing_or_nan() -> None:
    """R1056-F03 + NEG-106-01: logsumexp sums probability mass across BPE Yes/No variants."""
    # Two Yes tokens each with log(0.25) -> combined log(0.50); single No token with log(0.50)
    lp = {"Yes": math.log(0.25), " yes": math.log(0.25), "No": math.log(0.50)}
    z_yes, z_no = _extract_yes_no_logprobs(lp, "quad_pinch_or_bowtie")
    assert z_yes == pytest.approx(math.log(0.50), abs=1e-9)
    assert z_no == pytest.approx(math.log(0.50), abs=1e-9)

    critic = QuadJevCritic(MockJevTransport(), calibration_temperature=1.0)
    assert critic.calibrated_probability(z_yes, z_no) == pytest.approx(0.5, abs=1e-9)

    # NEG-106-01: missing No or non-finite logprob must fail closed
    with pytest.raises(ContractValidationError):
        _extract_yes_no_logprobs({"Yes": -0.1}, "mesh_crumple")
    with pytest.raises(ContractValidationError):
        _extract_yes_no_logprobs({"Yes": float("nan"), "No": -0.2}, "mesh_crumple")


def test_jev_view_bundle_enforces_8_image_cap_and_prefix_grouping() -> None:
    """R1056-F04: every probe request stays <= 8 images and shares contiguous prefix batches."""
    bundle = JevViewBundle(
        views={
            "ref_rgb": ["ref_0.png"],
            "global_4view_grid": ["g0.png", "g1.png", "g2.png", "g3.png"],
            "clay_normal": ["clay0.png", "clay1.png", "clay2.png", "clay3.png"],
            "wireframe_overlay": ["wire0.png", "wire1.png", "wire2.png", "wire3.png"],
            "zebra_subd1": ["z0.png", "z1.png", "z2.png", "z3.png"],
            "stress_pose_grid": ["s0.png", "s1.png", "s2.png"],
            "uv_checker_render": ["uv0.png", "uv1.png"],
        },
        macro_rois={
            "quad_pinch_or_bowtie": ["macro_pinch_0.png", "macro_pinch_1.png", "macro_pinch_2.png"],
        },
    )
    assert len(bundle.all_uris) > MAX_IMAGES_PER_PROMPT

    transport = MockJevTransport(defect_overrides={"quad_pinch_or_bowtie": 0.55})
    critic = QuadJevCritic(transport=transport)
    report = critic.evaluate("asset-1", "Arm", [], view_bundle=bundle)

    assert report.schema_version == "2.1.0"
    assert len(transport.recorded_calls) == 13
    for uris, _ in transport.recorded_calls:
        assert 1 <= len(uris) <= MAX_IMAGES_PER_PROMPT

    # Verify macro ROI cap (<= 2) and inclusion for quad_pinch_or_bowtie
    pinch_calls = [u for u, p in transport.recorded_calls if "bowtie" in p.lower()]
    assert len(pinch_calls) == 1
    assert "macro_pinch_0.png" in pinch_calls[0]
    assert "macro_pinch_1.png" in pinch_calls[0]
    assert "macro_pinch_2.png" not in pinch_calls[0]

    # Verify HttpJevTransport fails closed if > 8 images are passed directly
    http_t = HttpJevTransport("http://127.0.0.1:9999/v1/chat/completions")
    with pytest.raises(ContractValidationError):
        http_t.query_logprobs([f"img_{i}.png" for i in range(9)], "test?")


def test_quad_jev_critic_13_probes_7_actions_and_per_probe_calibration() -> None:
    """R1056-F02: QuadJevCritic emits v2.1.0 report, 7 actions, and 4-domain reward scores."""
    assert len(ALL_DEFECT_PROBES) == 13
    assert len(PROBE_REGISTRY) == 13

    calib = CalibrationProfileV1(
        model_id="qwen2.5-vl-7b-visual_jev",
        val_calib_sha256="a" * 64,
        ece_10bin=0.031,
        macro_auroc=0.89,
        probe_temperatures={"quad_spiral_loop": 0.8, "uv_checker_distortion_or_mip_bleed": 2.2},
    )
    transport = MockJevTransport(
        defect_overrides={
            "quad_spiral_loop": 0.50,
            "uv_checker_distortion_or_mip_bleed": 0.52,
            "rig_joint_collapse_or_candy_wrapper": 0.55,
        }
    )
    critic = QuadJevCritic(transport=transport, calibration_profile=calib)
    report = critic.evaluate("asset-quad-1", "HeroLimb", ["v0.png", "v1.png"])

    assert report.schema_version == "2.1.0"
    assert report.production_eligible is False  # MockJevTransport is non-production
    assert len(report.probe_severities) == 13
    assert report.probe_temperatures["quad_spiral_loop"] == pytest.approx(0.8)
    assert report.probe_temperatures["uv_checker_distortion_or_mip_bleed"] == pytest.approx(2.2)

    actions_by_cat = {d.category: d.suggested_action for d in report.defects}
    assert actions_by_cat["quad_spiral_loop"] == "mesh_edit_quad_flow"
    assert actions_by_cat["uv_checker_distortion_or_mip_bleed"] == "re_cut_uv_seam"
    assert actions_by_cat["rig_joint_collapse_or_candy_wrapper"] == "adjust_rig_weights"

    # Fail-Closed rejection of retired InspectionReport v2.0.0 schema_version
    with pytest.raises(ValidationError):
        InspectionReport.model_validate(
            {
                "schema_version": "2.0.0",
                "asset_id": "legacy-1",
                "asset_name": "LegacyCrate",
                "inspection_timestamp": "2026-12-05T00:00:00Z",
                "overall_quality_score": 0.95,
            }
        )

    # Dynamic 4-domain evaluate_hi3deval & compute_reward_score
    hi3d = critic.evaluate_hi3deval("asset-quad-1", ["v0.png"])
    assert {"geometry", "texture", "topology", "rigging", "semantic", "overall"} <= set(hi3d.keys())
    rew = critic.compute_reward_score("asset-quad-1", ["v0.png"])
    assert 0.0 <= rew["overall_score"] <= 1.0
    assert len(rew["category_severities"]) == 13

    # CalibrationProfileV1 rejects temperatures outside [0.3, 5.0]
    with pytest.raises(ValueError):
        CalibrationProfileV1(
            model_id="bad",
            val_calib_sha256="b" * 64,
            ece_10bin=0.05,
            macro_auroc=0.85,
            probe_temperatures={"mesh_crumple": 0.1},
        )


def test_cascade_jev_transport_escalates_only_in_gray_zone() -> None:
    """7B -> 72B CascadeJevTransport escalates ambiguous gray-zone scores only."""
    lite = MockJevTransport(
        defect_overrides={
            "mesh_crumple": 0.05,  # confident clean -> no escalation
            "quad_pinch_or_bowtie": 0.50,  # ambiguous gray zone -> escalate to 72B
            "floating_debris": 0.95,  # confident defective -> no escalation
        }
    )
    heavy = MockJevTransport(defect_overrides={"quad_pinch_or_bowtie": 0.88})
    cascade = CascadeJevTransport(
        lite_transport=lite,
        heavy_transport=heavy,
        gray_zone=(0.25, 0.75),
        temperature=1.0,
    )
    critic = QuadJevCritic(
        transport=cascade,
        calibration_temperature=1.0,
        active_probes=["mesh_crumple", "quad_pinch_or_bowtie", "floating_debris"],
    )
    rep = critic.evaluate("asset-casc", "CascMesh", ["v0.png"])
    assert cascade.total_queries == 3
    assert cascade.escalated_queries == 1
    assert cascade.escalation_rate == pytest.approx(1.0 / 3.0)
    assert rep.probe_severities["quad_pinch_or_bowtie"] == pytest.approx(0.88, abs=1e-4)

    # Verify Foundary/serving metadata alignment
    assert VISUAL_JEV_SERVING_METADATA.adapter_name == "visual_jev"
    assert VISUAL_JEV_SERVING_METADATA.max_images_per_prompt == 8
    assert VISUAL_JEV_SERVING_METADATA.max_lora_rank == 32
    assert VISUAL_JEV_SERVING_METADATA.top_logprobs == 5

    # Verify 6-probe VisualJevCritic emits canonical v2.1.0 schema_version
    base_critic = VisualJevCritic(MockJevTransport())
    base_rep = base_critic.evaluate("base", "Base", ["v0.png"])
    assert base_rep.schema_version == "2.1.0"
    assert len(base_rep.probe_severities) == 6
