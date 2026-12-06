"""Tests for RFC 0098 v1.1 / PR-135-19 UI Causal Distillation pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from synapse.training.ui_causal_distillation import (
    COLAB_EPHEMERAL_WORKDIR,
    DRIVE_UI_DISTILLATION_ROOT,
    SCHEMA_VERSION_V3,
    CausalRationaleRecord,
    HumanAuditDecision,
    UiCausalGroupRecord,
    UiDistillationPackager,
    VlmCausalBacktranslator,
    apply_human_audit_promotions,
    build_colab_distillation_plan,
)


def test_vlm_backtranslation_always_emits_unverified_and_blocks_sft_until_audited(
    tmp_path: Path,
) -> None:
    unlabeled = UiCausalGroupRecord(
        group_id="grp-vlm-1",
        schema_version=SCHEMA_VERSION_V3,
        mcp_calls=({"tool": "mesh_recalculate_normals", "args": {"target": "chest"}},),
        pre_action_screenshot_ref="cas://sha256/pre512.webp",
        post_action_screenshot_ref="cas://sha256/post512.webp",
    )
    backtranslator = VlmCausalBacktranslator(
        infer_fn=lambda _g: (
            "visual_defect_fix",
            "Fix inverted normals on /Users/alice/chest.glb",
            0.88,
        )
    )
    candidates = backtranslator.backtranslate_unlabeled([unlabeled])
    assert len(candidates) == 1
    assert candidates[0].causal_rationale is not None
    assert candidates[0].causal_rationale.provenance == "vlm_backtranslated_unverified"
    assert "/Users/alice" not in candidates[0].causal_rationale.purpose

    # NEG-098-10: unverified VLM candidate MUST be rejected from golden_sft.jsonl
    packager = UiDistillationPackager()
    stats_before = packager.package_to_dir(candidates, tmp_path / "before")
    assert stats_before.golden_sft_count == 0
    assert stats_before.rejected_missing_rationale == 1
    assert stats_before.rejected_unverified_vlm == 1
    assert (tmp_path / "before" / "golden_sft.jsonl").read_text(encoding="utf-8") == ""

    # After explicit human audit promotion -> enters golden_sft.jsonl cleanly
    promoted, count = apply_human_audit_promotions(
        candidates,
        [
            HumanAuditDecision(
                group_id="grp-vlm-1",
                reviewer_id="reviewer-01",
                approved=True,
                edited_purpose="Recalculate inverted chest normals spotted in normals view",
            )
        ],
    )
    assert count == 1
    assert promoted[0].causal_rationale is not None
    assert promoted[0].causal_rationale.provenance == "vlm_backtranslated_verified"

    stats_after = packager.package_to_dir(promoted, tmp_path / "after")
    assert stats_after.golden_sft_count == 1
    assert stats_after.rejected_missing_rationale == 0
    row = json.loads((tmp_path / "after" / "golden_sft.jsonl").read_text(encoding="utf-8").strip())
    assert row["schema_version"] == "3.0"
    assert row["path_sanitized"] is True
    assert row["provenance"] == "vlm_backtranslated_verified"


def test_four_stream_packager_dpo_prm_critic_and_colab_plan(tmp_path: Path) -> None:
    undo_group = UiCausalGroupRecord(
        group_id="grp-dpo-1",
        schema_version=SCHEMA_VERSION_V3,
        prompt="Bevel sword guard using key sk-proj-1234567890abcdefghij",
        mcp_calls=({"tool": "mesh_bevel", "args": {"width": 0.002}},),
        rejected_undo_calls=({"tool": "mesh_bevel", "args": {"width": 0.08}},),
        causal_rationale=CausalRationaleRecord(
            causal_trigger="undo_correction",
            purpose="Revert oversized bevel and use 2mm edge chamfer",
            provenance="undo_prompt",
            confidence=0.99,
        ),
        perceptual_actions=({"seq": 1, "kind": "orbit_camera", "payload": {"yawDeg": 30}},),
        step_annotations=({"commandId": "cmd-1", "correctness": "+"},),
    )
    empty_purpose = UiCausalGroupRecord(
        group_id="grp-empty",
        schema_version=SCHEMA_VERSION_V3,
        mcp_calls=({"tool": "mesh_create_box", "args": {}},),
        causal_rationale=CausalRationaleRecord(
            causal_trigger="user_request",
            purpose="   ",
            provenance="user_explicit",
            confidence=1.0,
        ),
    )

    packager = UiDistillationPackager()
    stats = packager.package_to_dir([undo_group, empty_purpose], tmp_path / "distill")
    assert stats.golden_sft_count == 1
    assert stats.dpo_pair_count == 1
    assert stats.prm_step_count == 1
    assert stats.visual_critic_count == 1
    assert stats.rejected_missing_rationale == 1
    assert "golden_sft.jsonl" in stats.file_sha256

    dpo_text = (tmp_path / "distill" / "dpo_pairs.jsonl").read_text(encoding="utf-8")
    assert "sk-proj-" not in dpo_text

    plan = build_colab_distillation_plan("run-20261202")
    assert plan["compute_workdir"].startswith(COLAB_EPHEMERAL_WORKDIR)
    assert plan["drive_dataset_root"] == DRIVE_UI_DISTILLATION_ROOT
    assert plan["cleanup_rclone_conf_immediately"] is True
