# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & anti-cheat tests for BlueprintBench-v1 metrics, NEG-BP09 & ablation runner (PR-BP13B)."""

from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from synapse.bench.blueprint_bench import (
    load_blueprint_bench_manifest,
    run_blueprint_bench_ablation,
)
from synapse.bench.blueprint_curator import RUBRIC_ITEMS, approve_slot
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.blueprint_fidelity import (
    compute_blueprint_fidelity_metrics,
    compute_finger_separation_score,
    compute_ortho_silhouette_iou,
    compute_slice_section_iou,
)


def _cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    v = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float32,
    )
    f = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int32,
    )
    return v, f


def test_tier1_blueprint_fidelity_metrics_exact_and_gates() -> None:
    verts, faces = _cube_mesh()
    full_mask = np.ones((48, 48), dtype=bool)
    mean_iou, per_view = compute_ortho_silhouette_iou(
        verts, faces, {"front": full_mask, "right": full_mask, "top": full_mask}
    )
    assert mean_iou >= 0.95
    assert set(per_view.keys()) == {"front", "right", "top"}

    # Slice section IoU on synthetic SDF volume
    sdf = np.ones((16, 16, 16), dtype=np.float32)
    sdf[4:12, :, 4:12] = -1.0
    target_masks = np.zeros((4, 16, 16), dtype=bool)
    target_masks[:, 4:12, 4:12] = True
    s_iou = compute_slice_section_iou(sdf, target_masks, np.linspace(0.1, 0.9, 4), axis="Y")
    assert s_iou == pytest.approx(1.0)

    # 5 separated finger islands
    hand_slice = np.zeros((32, 64), dtype=bool)
    for cx in (6, 18, 30, 42, 54):
        hand_slice[12:18, cx : cx + 4] = True
    f_score, f_count = compute_finger_separation_score(
        hand_slice, expected_components=5, min_component_px=4
    )
    assert f_count == 5
    assert f_score == pytest.approx(1.0)

    sc_ok = compute_blueprint_fidelity_metrics(
        ortho_silhouette_iou=mean_iou,
        slice_section_iou=s_iou,
        is_manifold=True,
        finger_separation_score=f_score,
        detected_micro_components=f_count,
        hair_penetration_ratio=0.0,
    )
    assert sc_ok.passed_gates is True

    sc_fail = compute_blueprint_fidelity_metrics(
        ortho_silhouette_iou=0.70,
        slice_section_iou=0.95,
        is_manifold=True,
    )
    assert sc_fail.passed_gates is False


def test_neg_bp09_manifest_guard_blocks_unreviewed_or_tampered_gold_claims(tmp_path: Path) -> None:
    repo_manifest = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "blueprint_bench" / "manifest_v1.json"
    )
    # 1. Clean repo manifest loads with 0 approved slots in non-strict mode, exits 20 in curated mode
    loaded = load_blueprint_bench_manifest(repo_manifest, require_approved_only=False)
    assert len(loaded.slots) == 10
    assert len(loaded.approved_slots) == 0
    with pytest.raises(AssetNotFoundError, match="approved_gold_count=0"):
        load_blueprint_bench_manifest(repo_manifest, require_approved_only=True)

    # 2. NEG-BP09: Forged 'approved' without human_review -> ContractValidationError (exit 10)
    m_forged = tmp_path / "forged_no_hr.json"
    shutil.copyfile(repo_manifest, m_forged)
    raw = json.loads(m_forged.read_text(encoding="utf-8"))
    raw["slots"][0]["review_status"] = "approved"
    m_forged.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ContractValidationError, match="NEG-BP09"):
        load_blueprint_bench_manifest(m_forged)

    # 3. NEG-BP09: Forged raw 'curated_gold' status -> ContractValidationError
    m_gold = tmp_path / "forged_gold.json"
    shutil.copyfile(repo_manifest, m_gold)
    raw_g = json.loads(m_gold.read_text(encoding="utf-8"))
    raw_g["slots"][0]["review_status"] = "curated_gold"
    m_gold.write_text(json.dumps(raw_g), encoding="utf-8")
    with pytest.raises(ContractValidationError, match="NEG-BP09"):
        load_blueprint_bench_manifest(m_gold)

    # 4. NEG-BP03: training_allowed=True -> ContractValidationError
    m_train = tmp_path / "forged_train.json"
    shutil.copyfile(repo_manifest, m_train)
    raw_t = json.loads(m_train.read_text(encoding="utf-8"))
    raw_t["slots"][0]["training_allowed"] = True
    m_train.write_text(json.dumps(raw_t), encoding="utf-8")
    with pytest.raises(ContractValidationError, match="NEG-BP03"):
        load_blueprint_bench_manifest(m_train)

    # 5. Properly signed-off slot via approve_slot passes curated mode!
    m_ok = tmp_path / "approved_ok.json"
    shutil.copyfile(repo_manifest, m_ok)
    ok_rubric = {
        **dict.fromkeys(RUBRIC_ITEMS, "pass"),
        "R6_hair_and_slot_isolation": "not_applicable",
    }
    approve_slot(
        m_ok,
        "BP01_ceramic_mug_hollow",
        reviewer="yanglei",
        rubric=ok_rubric,
        input_pack_sha256="a" * 64,
        reference_mesh_sha256="b" * 64,
        simhash64_2d="0123456789abcdef",
    )
    loaded_ok = load_blueprint_bench_manifest(m_ok, require_approved_only=True)
    assert len(loaded_ok.approved_slots) == 1
    assert loaded_ok.approved_slots[0].slot_id == "BP01_ceramic_mug_hollow"


def test_run_blueprint_bench_fast_ablation_and_script_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_dir = tmp_path / "bench_out"
    report = run_blueprint_bench_ablation(mode="fast", output_dir=out_dir)

    assert report.all_passed is True
    assert len(report.recipes) == 4
    by_id = {r.recipe_id: r for r in report.recipes}
    assert by_id["R1_single_axis_hollow_sdf"].passed is True
    assert by_id["R2_triplanar_5finger_hand"].finger_separation_score == pytest.approx(1.0)
    assert by_id["R3_quad_loft_and_assembly"].quad_ratio == pytest.approx(1.0)
    assert by_id["R3_quad_loft_and_assembly"].hair_penetration_ratio == 0.0

    # Antigravity-native Markdown, Zero-CDN HTML & JSON readback
    assert report.report_md_path is not None and report.report_md_path.is_file()
    md_text = report.report_md_path.read_text(encoding="utf-8")
    assert "BlueprintBench-v1 Ablation Report" in md_text
    assert "`R1_single_axis_hollow_sdf`" in md_text
    assert report.report_html_path is not None and report.report_html_path.is_file()
    assert report.report_json_path is not None and report.report_json_path.is_file()
    html_text = report.report_html_path.read_text(encoding="utf-8")
    assert "http://" not in html_text and "https://" not in html_text
    assert "ALL GATES PASSED" in html_text

    # Standalone script runner JSON contract (matching `just blueprint-bench-fast`)
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_blueprint_bench.py"
    spec = importlib.util.spec_from_file_location("run_bp_bench", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rc = mod.main(["--mode", "fast", "--json", "-o", str(tmp_path / "cli_out")])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["all_passed"] is True
    assert len(payload["recipes"]) == 4

    # Curated mode fails closed (exit 20) on repo manifest with 0 approved gold slots
    rc_cur = mod.main(["--mode", "curated", "--json"])
    assert rc_cur == 20
    err_payload = json.loads(capsys.readouterr().out)
    assert "agent_fix_hint" in err_payload
