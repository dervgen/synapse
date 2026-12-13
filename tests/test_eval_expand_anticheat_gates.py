"""Comprehensive anti-cheat & negative gate matrix for SYN-RFC-0076 (PR-EV09).

Solidifies:
- ``NEG-EV01``: Cross-family vs same-family VLM judge firewall (``MODEL_FAMILY_MAP``).
- ``NEG-EV02``: Strict 14/14 4-track metric coverage fail-closed gate (ExitCode 40).
- ``NEG-EV03`` / ``NEG-WEB05``: Unconditional ToS anti-distillation training block
  (``nano_banana_3_web`` / ``ai_generated_web`` / ``HY-Motion`` -> ExitCode 10).
- ``NEG-EV04`` / ``NEG-WEB04``: Dual-space ``SimHash64`` (``geometry_3d`` vs
  ``image_perceptual_2d``) ``dist < 6`` collision guard (ExitCode 60).
- ``NEG-EV05`` / ``NEG-WEB01`` / ``NEG-WEB02`` / ``NEG-WEB03``: AI web spoofing
  ``track_b_real_capture`` (ExitCode 10), resolution tier enforcement, fake alpha
  checkerboard rejection (ExitCode 10), and 0% FP on solid ``#808080`` / ``#181818``.
- ``RSI-Flywheel-Eval``: Multi-round monotonic promotion (ExitCode 0), single-scenario
  regression rollback + ``quarantine_manifest.json`` (ExitCode 40), ``< 20%`` golden
  anchor ratio rejection (ExitCode 10), and NaN reward hacking (ExitCode 60).
- ``justfile`` unified ``--json`` recipes presence check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from synapse.adapters.mock import MockVideoAdapter
from synapse.bench.web_data_ingest import (
    WebSynthSampleV1,
    decode_png_strict,
    detect_fake_alpha_checkerboard,
    encode_png_stdlib,
)
from synapse.errors import (
    AntiDistillationViolationError,
    ContractValidationError,
    ExitCode,
    QualityGateError,
    RewardHackingError,
)
from synapse.models.decontam import (
    MODEL_FAMILY_MAP,
    WEB_ANTI_DISTILLATION_PROVENANCE,
    DecontamLock,
    DecontamLockEntry,
    assert_no_decontam_collision,
    assert_no_same_family_judge,
    resolve_model_family,
)
from synapse.models.spdx import (
    assert_anti_distillation_policy,
    assert_commercial_training_license,
)
from synapse.rl.orchestrator import RLRSIClosedLoopOrchestrator, RLRSILoopConfig
from synapse.rl.schemas import RLRolloutSample
from synapse.rsi.promotion_gate import BenchReport, BenchScenarioScore

from scripts.run_4track_baseline import _AdapterSpec, generate_four_track_baseline
from scripts.run_rsi_flywheel_eval import main as rsi_eval_main
from scripts.run_rsi_flywheel_eval import run_rsi_flywheel_eval

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# NEG-EV01: MODEL_FAMILY_MAP cross-family vs same-family VLM judge firewall
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("generator_model", "judge_model"),
    [
        ("nano_banana_3_web", "gemini-4-pro"),
        ("nano_banana_3_web", "gemini-4-hydrogen"),
        ("veo", "gemini-4-neon"),
        ("wan4_open", "qwen2.5-vl"),
        ("wan21", "qwen3-vl"),
        ("hy_motion_1_0", "hunyuan3d"),
    ],
)
def test_neg_ev01_blocks_same_family_vlm_judging_exit_40(
    generator_model: str, judge_model: str
) -> None:
    """Same-family generator/judge pairs fail closed with QualityGateError (Exit 40)."""
    assert resolve_model_family(generator_model) == resolve_model_family(judge_model)
    with pytest.raises(QualityGateError) as exc_info:
        assert_no_same_family_judge(generator_model, judge_model, has_physical_anchor=False)
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER


@pytest.mark.parametrize(
    ("generator_model", "judge_model"),
    [
        ("nano_banana_3_web", "qwen2.5-vl"),
        ("nano_banana_3_web", "claude"),
        ("wan4_open", "gemini-4-pro"),
        ("flux", "claude"),
        ("hy_motion_1_0", "qwen2.5-vl"),
    ],
)
def test_neg_ev01_allows_cross_family_vlm_judging(generator_model: str, judge_model: str) -> None:
    """Cross-family generator/judge pairs pass cleanly without raising."""
    assert "nano_banana_3_web" in MODEL_FAMILY_MAP
    assert "wan4_open" in MODEL_FAMILY_MAP
    assert_no_same_family_judge(generator_model, judge_model, has_physical_anchor=False)


# ---------------------------------------------------------------------------
# NEG-EV02: Strict 14/14 4-track metric coverage gate (ExitCode 40)
# ---------------------------------------------------------------------------


def test_neg_ev02_missing_metric_under_strict_coverage_exits_40(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing any of the 14 required metrics under strict_coverage fails closed (Exit 40)."""
    import scripts.run_4track_baseline as mod

    orig_builder = mod._build_adapter_spec

    def _patched_builder(
        raw_name: str,
        *,
        wan_model_path: str | Path | None = None,
        serving_url: str | None = None,
    ) -> _AdapterSpec:
        if raw_name == "incomplete_real_probe":
            return _AdapterSpec(
                label="incomplete_real_probe",
                adapter=MockVideoAdapter(),
                is_mock=False,
                geom_noise_m=None,
            )
        return orig_builder(
            raw_name,
            wan_model_path=wan_model_path,
            serving_url=serving_url,
        )

    monkeypatch.setattr(mod, "_build_adapter_spec", _patched_builder)

    with pytest.raises(QualityGateError) as exc_info:
        generate_four_track_baseline(
            output_dir=tmp_path / "strict_fail",
            limit=2,
            adapters=["mock_clean", "incomplete_real_probe"],
            strict_coverage=True,
        )
    assert exc_info.value.exit_code == ExitCode.CIRCUIT_BREAKER

    partial_res: dict[str, Any] = generate_four_track_baseline(
        output_dir=tmp_path / "partial_ok",
        limit=2,
        adapters=["mock_clean", "incomplete_real_probe"],
        strict_coverage=False,
    )
    assert partial_res["incomplete"] is True
    assert float(partial_res["coverage_ratio"]) < 1.0


# ---------------------------------------------------------------------------
# NEG-EV03 / NEG-WEB05: Unconditional ToS anti-distillation training block
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "provenance",
    [*sorted(WEB_ANTI_DISTILLATION_PROVENANCE), "hy_motion_1_0", "hy_motion_1_0_lite"],
)
def test_neg_ev03_and_web05_unconditional_training_block_exit_10(provenance: str) -> None:
    """Web AI / HY-Motion sources are unconditionally blocked from training (Exit 42 for closed-API NB3, Exit 10 for web/HY-Motion)."""
    is_closed_nb3 = provenance.startswith("gemini_nano_banana")
    expected_exc: type[Exception] = (
        AntiDistillationViolationError if is_closed_nb3 else ContractValidationError
    )
    expected_code = (
        ExitCode.ANTI_DISTILLATION_VIOLATION if is_closed_nb3 else ExitCode.CONTRACT_ERROR
    )

    with pytest.raises(expected_exc) as exc_info:
        assert_anti_distillation_policy(
            source_model_id=provenance,
            context="test_neg_ev03_training_block",
        )
    assert getattr(exc_info.value, "exit_code", None) == expected_code

    with pytest.raises(expected_exc) as exc_comm:
        assert_commercial_training_license(
            license_spdx="Apache-2.0",
            source_model_id=provenance,
            commercial_only=False,
            context="test_neg_ev03_non_commercial_still_blocked",
        )
    assert getattr(exc_comm.value, "exit_code", None) == expected_code


def test_neg_ev03_rsi_orchestrator_rejects_web_ai_rollout_metadata() -> None:
    """RLRSIClosedLoopOrchestrator rejects ai_generated_web rollout samples with Exit 10."""
    scenarios = [
        BenchScenarioScore(
            scenario_id=f"S{i:02d}",
            overall=0.7,
            geom=0.7,
            temporal=0.7,
            style=0.7,
            fgpp_fidelity=0.7,
        )
        for i in range(30)
    ]
    base = BenchReport(
        overall_score=0.7,
        geom_score=0.7,
        temporal_score=0.7,
        style_score=0.7,
        fgpp_fidelity_score=0.7,
        scenarios=scenarios,
    )
    orch = RLRSIClosedLoopOrchestrator(
        RLRSILoopConfig(min_scenarios=30),
        baseline_report=base,
    )
    tainted_groups = [
        [
            RLRolloutSample(
                sample_id="tainted_nb3",
                prompt="studio portrait",
                seed=1,
                reward=0.9,
                layer0_passed=True,
                metadata={"provenance": "nano_banana_3_web"},
            )
        ]
    ]
    with pytest.raises(ContractValidationError) as exc_info:
        orch.run_round(
            round_idx=1,
            mode="dpo",
            candidate_weights_id="v1_tainted",
            candidate_report=base,
            rollout_groups=tainted_groups,
        )
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR


# ---------------------------------------------------------------------------
# NEG-EV04 / NEG-WEB04: Dual-space SimHash64 dist < 6 collision guard
# ---------------------------------------------------------------------------


def test_neg_ev04_and_web04_dual_space_simhash_isolation_and_exit_60() -> None:
    """Same-space dist < 6 raises RewardHackingError (Exit 60); cross-space does not collide."""
    lock = DecontamLock(
        hamming_threshold=6,
        entries=[
            DecontamLockEntry(
                benchmark="recon-bench-v1",
                task_id="R01_cube",
                sha256="a" * 64,
                geometry_simhash64="0x0000000000000000",
                hash_space="geometry_3d",
            ),
            DecontamLockEntry(
                benchmark="web-nb3-v1",
                task_id="nb3_face_01",
                sha256="b" * 64,
                geometry_simhash64="0x0000000000000000",
                hash_space="image_perceptual_2d",
            ),
        ],
    )

    # dist = 5 bits (0x1f = 0b11111) -> MUST collide in image_perceptual_2d (Exit 60)
    with pytest.raises(RewardHackingError) as exc_info:
        assert_no_decontam_collision(
            lock,
            simhash64="0x000000000000001f",
            hash_space="image_perceptual_2d",
            candidate_id="near_dup_2d",
        )
    assert exc_info.value.exit_code == ExitCode.REWARD_HACKING

    # dist = 6 bits (0x3f = 0b111111) -> MUST pass
    assert_no_decontam_collision(
        lock,
        simhash64="0x000000000000003f",
        hash_space="image_perceptual_2d",
        candidate_id="distinct_2d",
    )

    # Cross-space isolation: lock with ONLY geometry_3d entry must NOT collide with image_perceptual_2d
    geom_only_lock = DecontamLock(hamming_threshold=6, entries=[lock.entries[0]])
    assert_no_decontam_collision(
        geom_only_lock,
        simhash64="0x0000000000000000",
        hash_space="image_perceptual_2d",
        candidate_id="cross_space_ok",
    )


# ---------------------------------------------------------------------------
# NEG-EV05 / NEG-WEB01..03: Track B spoofing, resolution tier, checkerboard
# ---------------------------------------------------------------------------


def test_neg_ev05_and_web01_rejects_ai_web_spoofing_track_b_and_training() -> None:
    """AI web assets cannot spoof track_b_real_capture or set training_allowed=True."""
    with pytest.raises(ValidationError):
        WebSynthSampleV1(
            sample_id="spoof_track_b",
            target_benchmark="track_b_real_capture",
            category="face",
            paired_files={"input": "face.png"},
        )

    with pytest.raises(ValidationError):
        WebSynthSampleV1.model_validate(
            {
                "sample_id": "illegal_train",
                "target_benchmark": "gen_tex_bench",
                "category": "face",
                "training_allowed": True,
                "paired_files": {"input": "face.png"},
            }
        )


def test_neg_web02_and_web03_resolution_and_checkerboard_zero_fp(tmp_path: Path) -> None:
    """Low-res PNG and fake checkerboard fail closed (Exit 10); solid #808080/#181818 pass."""
    # NEG-WEB02: low resolution (64x64) rejected for 2k tier (requires >= 1536)
    small_png = tmp_path / "small.png"
    small_png.write_bytes(encode_png_stdlib(np.full((64, 64, 3), 128, dtype=np.uint8)))
    with pytest.raises(ContractValidationError) as exc_res:
        decode_png_strict(small_png, resolution_tier="2k", force_stdlib=True)
    assert exc_res.value.exit_code == ExitCode.CONTRACT_ERROR

    # NEG-WEB03: fake 8px dual-grey checkerboard screenshot rejected when require_alpha=True
    h, w = 96, 96
    yy, xx = np.mgrid[0:h, 0:w]
    cb = (((yy // 8) + (xx // 8)) % 2 == 0).astype(np.uint8)
    cb_rgb = np.where(cb[..., np.newaxis] == 1, 204, 153).astype(np.uint8)
    cb_rgb = np.repeat(cb_rgb, 3, axis=-1)
    with pytest.raises(ContractValidationError) as exc_cb:
        detect_fake_alpha_checkerboard(cb_rgb, require_alpha=True)
    assert exc_cb.value.exit_code == ExitCode.CONTRACT_ERROR

    # 0% False Positive on solid #808080 (128,128,128) and #181818 (24,24,24) studio backdrops
    for gray_val in (0x80, 0x18):
        solid = np.full((64, 64, 3), gray_val, dtype=np.uint8)
        res = detect_fake_alpha_checkerboard(solid, require_alpha=False)
        assert res.passed is True


# ---------------------------------------------------------------------------
# RSI-Flywheel-Eval closed-loop & negative gates (ExitCode 0/10/40/60)
# ---------------------------------------------------------------------------


def test_rsi_flywheel_eval_fast_passes_and_verifies_rollback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fast RSI flywheel passes monotonically, audits >=20% golden anchors, and verifies rollback."""
    out_dir = tmp_path / "rsi_out"
    rc = rsi_eval_main(["--mode", "fast", "--output-dir", str(out_dir), "--json"])
    assert rc == int(ExitCode.OK)

    payload = json.loads(capsys.readouterr().out)
    assert payload["schema_version"] == "rsi_flywheel_eval.v1"
    assert payload["passed"] is True
    assert payload["defect_pool"]["strictly_monotonic_severity"] is True
    assert payload["defect_pool"]["mean_l1_recovery_gain"] > 0.0
    assert payload["golden_anchor_audit"]["passed"] is True
    assert payload["golden_anchor_audit"]["round_1_ratio"] >= 0.20

    curve = payload["monotonic_score_curve"]
    assert len(curve) == 3
    assert curve[0] < curve[1] < curve[2]
    assert payload["active_weights_id"] == "v2_dpo"

    # Round 3 rollback probe verified automatic rollback + quarantine manifest
    r3 = payload["rounds"][2]
    assert r3["promoted"] is False
    assert r3["rolled_back"] is True
    assert r3["quarantine_manifest_written"] is True
    assert r3["quarantine_entry_count"] >= 1


def test_rsi_flywheel_eval_negative_gates_exit_10_40_60(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Golden ratio < 20% -> Exit 10; injected regression -> Exit 40; NaN hacking -> Exit 60."""
    # < 20% golden anchor ratio -> Exit 10
    rc_10 = rsi_eval_main(["--mode", "fast", "--golden-ratio", "0.10", "--json"])
    assert rc_10 == int(ExitCode.CONTRACT_ERROR)
    err_10 = json.loads(capsys.readouterr().out)
    assert err_10["ok"] is False
    assert err_10["agent_fix_hint"]

    # Single-scenario regression -> Exit 40 + quarantine manifest persisted
    reg_dir = tmp_path / "reg"
    rc_40 = rsi_eval_main(
        ["--mode", "fast", "--output-dir", str(reg_dir), "--inject-regression", "--json"]
    )
    assert rc_40 == int(ExitCode.CIRCUIT_BREAKER)
    err_40 = json.loads(capsys.readouterr().out)
    assert err_40["ok"] is False
    assert "agent_fix_hint" in err_40
    assert (reg_dir / "quarantine" / "quarantine_round_0001.json").is_file()

    # NaN reward hacking -> Exit 60
    rc_60 = rsi_eval_main(["--mode", "fast", "--inject-nan-hacking", "--json"])
    assert rc_60 == int(ExitCode.REWARD_HACKING)
    err_60 = json.loads(capsys.readouterr().out)
    assert err_60["ok"] is False
    assert err_60["agent_fix_hint"]

    # Direct Python API also works cleanly in replay mode (50 scenarios)
    replay_rep = run_rsi_flywheel_eval(mode="replay")
    assert replay_rep["scenario_count"] == 50
    assert replay_rep["passed"] is True


def test_justfile_contains_five_unified_eval_expand_json_recipes() -> None:
    """All 5 PR-EV09 unified --json recipes exist in justfile."""
    just_text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
    expected_recipes = (
        "web-eval-ingest *args:",
        "gen-tex-bench-fast *args:",
        "couture-e2e-bench *args:",
        "dynamic-4d-bench *args:",
        "rsi-flywheel-eval *args:",
    )
    for recipe in expected_recipes:
        assert recipe in just_text, f"Missing justfile recipe: {recipe}"
