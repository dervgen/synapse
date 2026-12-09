"""Tests for PR-HM06: Tier-1 Clean-Room SSAE, Tier-3 VLM contact sheet & MotionBench-v1.1."""

from __future__ import annotations

import json
from typing import Any

import pytest
from synapse.bench.motion_bench import (
    TRACKED_MOTION_METRICS,
    ClipEvalOutcome,
    MotionBenchClip,
    MotionBenchManifest,
    MotionBenchScorecard,
    is_commercial_motion_license,
)
from synapse.bench.motion_report import render_motion_bench_html
from synapse.bench.motion_ssae_eval import (
    HttpVlmSsaeJudge,
    build_motion_contact_sheet_png,
    evaluate_t2m_roundtrip_clip,
    render_kinematics_preview_frames,
)
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.metrics.motion_fidelity import MotionFidelityReport
from synapse.metrics.motion_ssae import (
    SSAE_CATEGORIES,
    SsaeCategory,
    aggregate_ssae_scores,
    build_unmeasured_ssae_result,
    decompose_motion_prompt_to_ssae,
    parse_ssae_judge_response,
    score_ssae_verdicts,
)
from synapse.recon.hymotion_codec import (
    build_synthetic_o6dp_walk_fixture,
    decode_o6dp_to_kinematics,
)


class TestTier1SsaeDecompositionAndParsing:
    """Verify Tier-1 pure SSAE decomposition, chirality/order checks, and strict parser."""

    def test_all_six_categories_and_chirality_order_gait(self) -> None:
        prompts: dict[SsaeCategory, str] = {
            "daily": "Stand up and then wave with the right hand.",
            "fitness": "Perform a squat then jump upward.",
            "game": "Crouch low then sidestep to the left.",
            "locomotion": "Walk forward then turn left smoothly.",
            "social": "Bow politely then raise the left arm to greet.",
            "sports": "Step forward then swing the right arm like tennis.",
        }
        assert set(prompts.keys()) == set(SSAE_CATEGORIES)

        for cat, text in prompts.items():
            spec = decompose_motion_prompt_to_ssae(text, cat)
            assert spec.category == cat
            aspects = {c.aspect for c in spec.checks}
            assert "action" in aspects
            assert "order" in aspects

        chiral_spec = decompose_motion_prompt_to_ssae(
            "Walk forward and raise the left hand then turn right.", "locomotion"
        )
        chiral_aspects = {c.aspect for c in chiral_spec.checks}
        assert {"action", "order", "chirality", "gait_direction"}.issubset(chiral_aspects)

    def test_strict_json_yes_no_parser_and_rejections(self) -> None:
        spec = decompose_motion_prompt_to_ssae("Walk forward and wave right hand", "social")
        verdicts_in = {
            chk.check_id: ("Yes" if i % 2 == 0 else "No") for i, chk in enumerate(spec.checks)
        }

        # Markdown-fenced JSON accepted
        fenced = f"```json\n{json.dumps({'verdicts': verdicts_in})}\n```"
        parsed = parse_ssae_judge_response(fenced, spec)
        assert set(parsed.keys()) == {c.check_id for c in spec.checks}

        score = score_ssae_verdicts(spec, parsed, judge_model="gemini-4-hydrogen")
        assert score.is_measured is True
        assert score.score_0_100 is not None
        assert 0.0 <= score.score_0_100 <= 100.0

        # Ambiguous verdict ("Maybe") rejected -> ExitCode 10
        bad_ambiguous = dict(verdicts_in)
        bad_ambiguous[spec.checks[0].check_id] = "Maybe"
        with pytest.raises(ContractValidationError) as exc_amb:
            parse_ssae_judge_response({"verdicts": bad_ambiguous}, spec)
        assert int(exc_amb.value.exit_code) == int(ExitCode.CONTRACT_ERROR)

        # Truncated JSON rejected -> ExitCode 10
        with pytest.raises(ContractValidationError) as exc_trunc:
            parse_ssae_judge_response('{"verdicts": {"c01_action": "Yes"', spec)
        assert int(exc_trunc.value.exit_code) == int(ExitCode.CONTRACT_ERROR)

        # Missing check_id rejected -> ExitCode 10
        partial = dict(verdicts_in)
        partial.pop(spec.checks[-1].check_id)
        with pytest.raises(ContractValidationError) as exc_miss:
            parse_ssae_judge_response({"verdicts": partial}, spec)
        assert int(exc_miss.value.exit_code) == int(ExitCode.CONTRACT_ERROR)

    def test_unmeasured_never_fabricates_score(self) -> None:
        spec = decompose_motion_prompt_to_ssae("Walk forward", "locomotion")
        unm = build_unmeasured_ssae_result(spec)
        assert unm.is_measured is False
        assert unm.score_0_100 is None

        agg = aggregate_ssae_scores([unm])
        assert agg["is_measured"] is False
        assert agg["overall_score_0_100"] is None
        assert agg["measured_count"] == 0
        assert agg["total_count"] == 1


class TestTier3SsaeEvalAndMotionBenchV11:
    """Verify 2x4 PNG contact sheet, ProviderRouter HTTP judge, T2M roundtrip, and firewall."""

    def test_contact_sheet_png_zero_gcs(self) -> None:
        o6dp = build_synthetic_o6dp_walk_fixture(num_frames=32)
        kin = decode_o6dp_to_kinematics(o6dp)
        frames = render_kinematics_preview_frames(kin, num_frames=12, width=120, height=90)
        png_bytes = build_motion_contact_sheet_png(frames, fps=30.0, tile_width=80, tile_height=60)
        assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
        assert len(png_bytes) > 500

    def test_http_vlm_judge_fails_closed_30_without_credentials(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("DERVGEN_GEMINI_ENDPOINT", raising=False)
        spec = decompose_motion_prompt_to_ssae("Walk forward", "locomotion")
        judge = HttpVlmSsaeJudge(judge_model="gemini-4-hydrogen")
        with pytest.raises(BackendUnavailableError) as exc_info:
            judge(spec, b"\x89PNG\r\n\x1a\n")
        assert int(exc_info.value.exit_code) == int(ExitCode.BACKEND_UNAVAILABLE)

    def test_http_vlm_judge_and_t2m_roundtrip_with_mock_transport(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DERVGEN_GEMINI_ENDPOINT", "https://vlm.example.invalid/v1/chat")
        monkeypatch.setenv("DERVGEN_GEMINI_API_KEY", "test-key-redacted")

        captured: dict[str, Any] = {}

        def _fake_transport(
            url: str,
            payload: dict[str, Any],
            headers: dict[str, str],
            timeout_sec: float,
        ) -> dict[str, Any]:
            captured["url"] = url
            captured["headers"] = headers
            captured["timeout_sec"] = timeout_sec
            # Extract all check_ids from prompt text and answer Yes
            content_list = payload["messages"][0]["content"]
            prompt_str = str(content_list[0]["text"])
            img_url = str(content_list[1]["image_url"]["url"])
            assert img_url.startswith("data:image/png;base64,")
            assert "gs://" not in prompt_str
            verdicts: dict[str, str] = {}
            for line in prompt_str.splitlines():
                if line.startswith("- c"):
                    cid = line.split()[1]
                    verdicts[cid] = "Yes"
            return {"choices": [{"message": {"content": json.dumps({"verdicts": verdicts})}}]}

        o6dp = build_synthetic_o6dp_walk_fixture(num_frames=30)
        kin = decode_o6dp_to_kinematics(o6dp)
        judge = HttpVlmSsaeJudge(judge_model="gemini-4-hydrogen", transport=_fake_transport)

        res = evaluate_t2m_roundtrip_clip(
            "Walk forward and wave left hand",
            "locomotion",
            kin,
            reextracted_v2m_kinematics=kin,
            judge=judge,
            allow_cpu_preview=True,
        )
        assert captured["url"] == "https://vlm.example.invalid/v1/chat"
        assert "Authorization" in captured["headers"]
        assert res["tier"] == "tier_h_t2m_roundtrip"
        assert res["source_type"] == "text_to_motion"
        assert res["license"] == "Tencent-HY-Motion-1.0-Community"
        assert res["commercial_allowed"] is False
        assert res["ssae"]["is_measured"] is True
        assert res["ssae"]["score_0_100"] == 100.0
        assert res["report"].ssae_score == 100.0
        assert res["report"].pa_mpjpe_mm is not None and res["report"].pa_mpjpe_mm <= 0.1

        # Unmeasured run leaves ssae_score=None (never fabricated)
        res_unm = evaluate_t2m_roundtrip_clip(
            "Walk forward",
            "locomotion",
            kin,
            judge=None,
            require_ssae=False,
            allow_cpu_preview=True,
        )
        assert res_unm["ssae"]["is_measured"] is False
        assert res_unm["ssae"]["score_0_100"] is None
        assert res_unm["report"].ssae_score is None

    def test_motion_report_html_renders_na_vs_measured_ssae(self) -> None:
        unm_report = MotionFidelityReport(
            frame_count=30,
            pa_mpjpe_mm=35.0,
            foot_sliding_cm=0.12,
            composite_score=91.0,
            ssae_score=None,
        )
        sc_unm = MotionBenchScorecard(
            manifest_version="1.1.0",
            suite_mode="fast",
            backend="hy_motion_1_0_lite",
            renderer="fulgur",
            git_sha="deadbeef",
            timestamp_utc="2026-12-09T00:00:00Z",
            outcomes=[
                ClipEvalOutcome(
                    clip_id="hm_01",
                    clip_name="Walk forward",
                    tier="tier_h_t2m_roundtrip",
                    report=unm_report,
                )
            ],
        )
        sc_unm.recompute_aggregates()
        html_unm = render_motion_bench_html(sc_unm)
        assert "5-Pillar Radar" in html_unm
        assert "Semantic (SSAE) (N/A)" in html_unm

        meas_report = MotionFidelityReport(
            frame_count=30,
            pa_mpjpe_mm=35.0,
            foot_sliding_cm=0.12,
            composite_score=91.0,
            ssae_score=92.5,
        )
        sc_meas = MotionBenchScorecard(
            manifest_version="1.1.0",
            suite_mode="fast",
            backend="hy_motion_1_0_lite",
            renderer="fulgur",
            git_sha="deadbeef",
            timestamp_utc="2026-12-09T00:00:00Z",
            outcomes=[
                ClipEvalOutcome(
                    clip_id="hm_01",
                    clip_name="Walk forward",
                    tier="tier_h_t2m_roundtrip",
                    report=meas_report,
                )
            ],
        )
        sc_meas.recompute_aggregates()
        assert sc_meas.aggregate_metrics["ssae_score"] == 92.5
        html_meas = render_motion_bench_html(sc_meas)
        assert "Semantic (SSAE) (92)" in html_meas or "Semantic (SSAE) (93)" in html_meas
        assert "92.5" in html_meas

    def test_motion_bench_commercial_only_excludes_hymotion_clips(self) -> None:
        assert "ssae_score" in TRACKED_MOTION_METRICS
        assert is_commercial_motion_license("Tencent-HY-Motion-1.0-Community") is False

        # Attempting to mark HY-Motion clip commercial_allowed=True fails closed (ExitCode 10)
        with pytest.raises(ContractValidationError) as exc_comm:
            MotionBenchClip(
                clip_id="hm_illegal",
                name="Illegal commercial claim",
                tier="tier_h_t2m_roundtrip",
                source_type="text_to_motion",
                character_rig="humanoid_65",
                camera_mode="static",
                frame_count=60,
                fps=30.0,
                license="Tencent-HY-Motion-1.0-Community",
                commercial_allowed=True,
            )
        assert int(exc_comm.value.exit_code) == int(ExitCode.CONTRACT_ERROR)

        manifest = MotionBenchManifest(
            version="1.1.0",
            drive_root="gdrive:dervgen/data/benchmarks/motion_bench_v1",
            default_renderer="fulgur",
            clips=(
                MotionBenchClip(
                    clip_id="comm_walk",
                    name="Commercial procedural walk",
                    tier="tier_a_gt",
                    source_type="3d_render_gt",
                    character_rig="humanoid_65",
                    camera_mode="static",
                    frame_count=60,
                    fps=30.0,
                    suites=("fast",),
                    license="Apache-2.0",
                    commercial_allowed=True,
                ),
                MotionBenchClip(
                    clip_id="hm_t2m_walk",
                    name="HY-Motion T2M walk",
                    tier="tier_h_t2m_roundtrip",
                    source_type="text_to_motion",
                    character_rig="humanoid_65",
                    camera_mode="static",
                    frame_count=60,
                    fps=30.0,
                    suites=("fast",),
                    license="Tencent-HY-Motion-1.0-Community",
                    commercial_allowed=False,
                ),
            ),
        )
        all_fast = manifest.select_clips(suite_mode="fast", commercial_only=False)
        assert {c.clip_id for c in all_fast} == {"comm_walk", "hm_t2m_walk"}

        comm_fast = manifest.select_clips(suite_mode="fast", commercial_only=True)
        assert [c.clip_id for c in comm_fast] == ["comm_walk"]
