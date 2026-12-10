# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for WGP-RoundTrip-Bench v1 24-slot GDrive manifest, GT slicer, and 3-Gate evaluator."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from synapse.bench.wgp_roundtrip_bench import (
    evaluate_gate_b_inverse_parsing,
    load_wgp_roundtrip_manifest,
    run_wgp_roundtrip_pilot_suite,
)
from synapse.bench.wgp_roundtrip_gt import min_holdout_separation_from_ortho_deg
from synapse.errors import ContractValidationError
from synapse.recon.wgp_geo import WgpGeoBlueprint


def test_24_slot_gdrive_manifest_loads_and_enforces_neg_wg06_spdx_firewall(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    m_path = repo_root / "benchmarks" / "wgp_roundtrip_bench" / "manifest_v1.json"
    manifest = load_wgp_roundtrip_manifest(m_path)
    assert len(manifest.slots) == 24
    assert manifest.commercial_slot_count >= 16
    assert min_holdout_separation_from_ortho_deg() >= 23.0

    raw = json.loads(m_path.read_text(encoding="utf-8"))

    # NEG-WG06: training_allowed=true must be rejected on evaluation benchmark assets
    bad_train = copy.deepcopy(raw)
    bad_train["slots"][0]["training_allowed"] = True
    p_train = tmp_path / "bad_train.json"
    p_train.write_text(json.dumps(bad_train), encoding="utf-8")
    with pytest.raises(ContractValidationError) as exc1:
        load_wgp_roundtrip_manifest(p_train)
    assert exc1.value.exit_code == 10

    # NEG-WG06: ASWF / Pixar non-commercial license claiming commercial_allowed=true rejected
    bad_spdx = copy.deepcopy(raw)
    bad_spdx["slots"][5]["commercial_allowed"] = True  # RT06 Pixar Research-NC
    p_spdx = tmp_path / "bad_spdx.json"
    p_spdx.write_text(json.dumps(bad_spdx), encoding="utf-8")
    with pytest.raises(ContractValidationError) as exc2:
        load_wgp_roundtrip_manifest(p_spdx)
    assert "NEG-WG06" in str(exc2.value)


def test_gate_b_non_uniqueness_invariance_and_monolithic_blob_penalty() -> None:
    # 1. Non-uniqueness invariance: hollow tube built via @revolve vs @boolean(difference)
    w_revolve = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "tube_revolve",
            "category": "prop.tube",
            "metric_bbox_m": [0.12, 0.10, 0.12],
            "parts": [
                {
                    "part_id": "ring_wall",
                    "operator": {
                        "op": "revolve",
                        "axis": "Y",
                        "radial_segments": 32,
                        "profile_rz": [
                            [0.032, -0.04],
                            [0.050, -0.04],
                            [0.050, 0.04],
                            [0.032, 0.04],
                        ],
                    },
                }
            ],
        }
    )
    w_boolean = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "tube_csg",
            "category": "prop.tube",
            "metric_bbox_m": [0.12, 0.10, 0.12],
            "parts": [
                {
                    "part_id": "csg_sleeve",
                    "operator": {
                        "op": "boolean",
                        "mode": "difference",
                        "left": {
                            "op": "prim",
                            "kind": "cylinder",
                            "radius_m": 0.050,
                            "height_m": 0.08,
                            "radial_segments": 32,
                        },
                        "right": {
                            "op": "prim",
                            "kind": "cylinder",
                            "radius_m": 0.032,
                            "height_m": 0.10,
                            "radial_segments": 32,
                        },
                    },
                }
            ],
        }
    )
    gb_equiv = evaluate_gate_b_inverse_parsing(w_boolean, w_revolve)
    assert gb_equiv.part_graph_f1 == 1.0
    assert gb_equiv.passed is True

    # 2. Monolithic blob penalty: collapsing a 3-part table into 1 unsplit box drops Part-Graph F1 <= 0.5
    w_3part = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "table_3part",
            "category": "furniture.table",
            "metric_bbox_m": [0.50, 0.45, 0.50],
            "parts": [
                {
                    "part_id": "top_disc",
                    "local_offset_m": [0.0, 0.20, 0.0],
                    "operator": {
                        "op": "prim",
                        "kind": "cylinder",
                        "radius_m": 0.22,
                        "height_m": 0.03,
                    },
                },
                {
                    "part_id": "center_pedestal",
                    "operator": {
                        "op": "prim",
                        "kind": "cylinder",
                        "radius_m": 0.035,
                        "height_m": 0.38,
                    },
                },
                {
                    "part_id": "base_foot",
                    "local_offset_m": [0.0, -0.20, 0.0],
                    "operator": {
                        "op": "prim",
                        "kind": "cylinder",
                        "radius_m": 0.15,
                        "height_m": 0.03,
                    },
                },
            ],
        }
    )
    w_monolith = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "table_blob",
            "category": "furniture.table",
            "metric_bbox_m": [0.50, 0.45, 0.50],
            "parts": [
                {
                    "part_id": "single_blob",
                    "operator": {"op": "prim", "kind": "box", "size_m": [0.44, 0.43, 0.44]},
                }
            ],
        }
    )
    gb_blob = evaluate_gate_b_inverse_parsing(w_monolith, w_3part)
    assert gb_blob.part_graph_f1 <= 0.50
    assert gb_blob.passed is False


def test_full_g1_to_g4_3gate_pilot_suite_and_closed_loop_recovery(tmp_path: Path) -> None:
    report = run_wgp_roundtrip_pilot_suite(output_dir=tmp_path)
    assert report.all_passed is True
    assert report.manifest_slot_count == 24
    assert len(report.pilot_results) == 4
    assert report.report_html_path is not None and report.report_html_path.is_file()
    assert report.report_json_path is not None and report.report_json_path.is_file()

    # Verify Gate A hollow cavity recall on RT01 mug & Gate C closed-loop Chamfer reduction
    mug_row = report.pilot_results[0]
    assert mug_row["slot_id"] == "RT01_ceramic_mug_hollow"
    assert mug_row["gate_a"]["max_vertex_drift_m"] == 0.0
    assert mug_row["gate_a"]["cavity_recall"] == 1.0
    assert mug_row["gate_a"]["holdout_8view_ssim"] >= 0.99
    assert mug_row["gate_c"]["refined_chamfer_mm"] < mug_row["gate_c"]["init_chamfer_mm"] * 0.45
