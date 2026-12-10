# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for PR-WG07 2D contour snapping & PR-WG08 inverse decomposer + CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from synapse.bench.wgp_roundtrip_bench import evaluate_gate_b_inverse_parsing
from synapse.bench.wgp_roundtrip_gt import extract_gt_quartet
from synapse.cli import main as cli_main
from synapse.io.png import encode_png_stdlib
from synapse.metrics.blueprint_fidelity import rasterize_mesh_ortho_mask
from synapse.recon.wgp_geo import (
    AnalyticalVisionDecomposer,
    PartVisualObservation,
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    decompose_views_to_wgp_geo,
    detect_rotational_symmetry_and_profile,
    extract_extrude_loops_from_ortho,
    extract_tubular_spine_and_radii,
    format_wgp_geo_dsl,
    refine_blueprint_closed_loop,
)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    uni = int(np.sum(a | b))
    return float(np.sum(a & b)) / float(uni) if uni > 0 else 1.0


def test_contour_snap_revolve_extrude_and_quad_loft_hit_high_silhouette_iou() -> None:
    # 1. Hollow ceramic vase (Revolve)
    vase_bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "snap_vase",
            "category": "prop.vessel",
            "metric_bbox_m": [0.10, 0.14, 0.10],
            "parts": [
                {
                    "part_id": "vase_body",
                    "operator": {
                        "op": "revolve",
                        "radial_segments": 36,
                        "profile_rz": [
                            [0.0, 0.0],
                            [0.048, 0.0],
                            [0.048, 0.14],
                            [0.036, 0.14],
                            [0.036, 0.014],
                            [0.0, 0.014],
                        ],
                    },
                }
            ],
        }
    )
    vase_mesh = compile_wgp_geo_blueprint(vase_bp)
    bmin = np.min(vase_mesh.merged_vertices, axis=0)
    bmax = np.max(vase_mesh.merged_vertices, axis=0)
    bbox_m = tuple(float(x) for x in (bmax - bmin))
    pad = 0.20 * np.maximum(bmax - bmin, 1e-4)
    front = rasterize_mesh_ortho_mask(
        vase_mesh.merged_vertices,
        vase_mesh.merged_faces,
        view="front",
        grid_size=96,
        bbox_min=bmin - pad,
        bbox_max=bmax + pad,
    )
    side = rasterize_mesh_ortho_mask(
        vase_mesh.merged_vertices,
        vase_mesh.merged_faces,
        view="right",
        grid_size=96,
        bbox_min=bmin - pad,
        bbox_max=bmax + pad,
    )
    # Build synthetic top-ring cavity mask matching r_in=0.036, r_out=0.048
    yy, xx = np.ogrid[:96, :96]
    r2 = (yy - 48) ** 2 + (xx - 48) ** 2
    top_ring = (r2 <= 32**2) & (r2 >= 24**2)

    rev_snap = detect_rotational_symmetry_and_profile(
        front, side_mask=side, top_mask=top_ring, metric_bbox_m=(bbox_m[0], bbox_m[1], bbox_m[2])
    )
    assert rev_snap.is_rotationally_symmetric is True
    assert rev_snap.symmetry_score >= 0.90
    assert rev_snap.has_interior_cavity is True

    snapped_vase_bp = WgpGeoBlueprint(
        blueprint_id="snapped_vase",
        category="prop.vessel",
        metric_bbox_m=(bbox_m[0], bbox_m[1], bbox_m[2]),
        parts=[{"part_id": "vase_body", "operator": rev_snap.operator}],  # type: ignore[list-item]
    )
    snapped_mesh = compile_wgp_geo_blueprint(snapped_vase_bp)
    assert snapped_mesh.all_manifold is True
    sbmin = np.min(snapped_mesh.merged_vertices, axis=0)
    sbmax = np.max(snapped_mesh.merged_vertices, axis=0)
    ren_front = rasterize_mesh_ortho_mask(
        snapped_mesh.merged_vertices,
        snapped_mesh.merged_faces,
        view="front",
        grid_size=96,
        bbox_min=sbmin - 0.20 * (sbmax - sbmin),
        bbox_max=sbmax + 0.20 * (sbmax - sbmin),
    )
    assert _iou(front, ren_front) >= 0.94

    # 2. Multi-hole bracket plate (Extrude)
    plan_mask = np.zeros((96, 96), dtype=bool)
    plan_mask[16:80, 12:84] = True
    plan_mask[36:60, 22:40] = False  # left hole
    plan_mask[36:60, 56:74] = False  # right hole
    ext_snap = extract_extrude_loops_from_ortho(
        plan_mask, metric_bbox_m=(0.20, 0.03, 0.14), axis="Y"
    )
    assert ext_snap.hole_count == 2
    ext_bp = WgpGeoBlueprint(
        blueprint_id="snapped_bracket",
        category="industrial.hardware",
        metric_bbox_m=(0.20, 0.03, 0.14),
        parts=[{"part_id": "plate", "operator": ext_snap.operator}],  # type: ignore[list-item]
    )
    ext_mesh = compile_wgp_geo_blueprint(ext_bp)
    assert ext_mesh.all_manifold is True
    ebmin = np.min(ext_mesh.merged_vertices, axis=0)
    ebmax = np.max(ext_mesh.merged_vertices, axis=0)
    # Match exact pixel framing of plan_mask ([12..84], [16..80] inside [0..96])
    span_x = ebmax[0] - ebmin[0]
    span_z = ebmax[2] - ebmin[2]
    frame_min = np.array(
        [ebmin[0] - span_x * (12.0 / 72.0), ebmin[1], ebmin[2] - span_z * (16.0 / 64.0)]
    )
    frame_max = np.array(
        [ebmax[0] + span_x * (12.0 / 72.0), ebmax[1], ebmax[2] + span_z * (16.0 / 64.0)]
    )
    ren_top = rasterize_mesh_ortho_mask(
        ext_mesh.merged_vertices,
        ext_mesh.merged_faces,
        view="top",
        grid_size=96,
        bbox_min=frame_min,
        bbox_max=frame_max,
    )
    assert _iou(plan_mask, ren_top) >= 0.94

    # 3. Curved tubular handle (QuadLoft)
    ql_snap = extract_tubular_spine_and_radii(
        front, side_mask=side, metric_bbox_m=(0.08, 0.16, 0.08)
    )
    assert ql_snap.spine_sample_count == 7
    ql_bp = WgpGeoBlueprint(
        blueprint_id="snapped_tube",
        category="prop.tube",
        metric_bbox_m=(0.08, 0.16, 0.08),
        parts=[{"part_id": "tube", "operator": ql_snap.operator}],  # type: ignore[list-item]
    )
    assert compile_wgp_geo_blueprint(ql_bp).all_manifold is True


def test_analytical_inverse_decomposer_gate_b_and_3round_closed_loop() -> None:
    gt_bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "gt_pedestal_lamp",
            "category": "prop.lighting",
            "metric_bbox_m": [0.16, 0.24, 0.16],
            "params": [
                {
                    "name": "body_r_scale",
                    "default_value": 1.0,
                    "min_value": 0.65,
                    "max_value": 1.40,
                },
                {
                    "name": "body_h_scale",
                    "default_value": 1.0,
                    "min_value": 0.65,
                    "max_value": 1.40,
                },
            ],
            "parts": [
                {
                    "part_id": "body",
                    "operator": {
                        "op": "revolve",
                        "radial_segments": 32,
                        "radial_scale_param": "body_r_scale",
                        "height_scale_param": "body_h_scale",
                        "profile_rz": [
                            [0.0, 0.0],
                            [0.075, 0.0],
                            [0.075, 0.04],
                            [0.028, 0.08],
                            [0.032, 0.22],
                            [0.0, 0.22],
                        ],
                    },
                }
            ],
        }
    )
    gt_mesh = compile_wgp_geo_blueprint(gt_bp)
    gt_quartet = extract_gt_quartet(
        "gt_pedestal_lamp",
        gt_mesh.merged_vertices,
        gt_mesh.merged_faces,
        num_slices=8,
        grid_size=64,
    )

    # 1. Full inverse decomposition from ortho masks
    decomp = decompose_views_to_wgp_geo(
        blueprint_id="pred_pedestal_lamp",
        category="prop.lighting",
        metric_bbox_m=(0.15, 0.22, 0.15),
        ortho_masks=gt_quartet.ortho_input_masks,
        bbox_min=gt_quartet.ortho_frame_min,
        bbox_max=gt_quartet.ortho_frame_max,
        backend=AnalyticalVisionDecomposer(),
        max_rounds=3,
    )
    assert decomp.compiled.all_manifold is True
    assert len(decomp.rounds) == 4  # round 0 + 3 refinement rounds
    assert decomp.final_ortho_iou >= decomp.initial_ortho_iou

    gate_b = evaluate_gate_b_inverse_parsing(decomp.blueprint, gt_bp)
    assert gate_b.compile_valid is True
    assert gate_b.part_graph_f1 >= 0.80

    # 2. Verify 3-round closed-loop strictly improves a perturbed initialization
    refined = refine_blueprint_closed_loop(
        gt_bp,
        gt_quartet.ortho_input_masks,
        bbox_min=gt_quartet.ortho_frame_min,
        bbox_max=gt_quartet.ortho_frame_max,
        init_overrides={"body_r_scale": 0.72, "body_h_scale": 1.25},
        max_rounds=3,
    )
    assert refined.final_ortho_iou > refined.initial_ortho_iou + 0.05

    # 3. Verify multi-part organic routing respects NEG-WG02 & NEG-WG04
    decomposer = AnalyticalVisionDecomposer()
    char_bp = decomposer.propose_blueprint(
        blueprint_id="char_routing_check",
        category="character.hero",
        metric_bbox_m=(0.40, 0.50, 0.30),
        ortho_masks=gt_quartet.ortho_input_masks,
        part_observations=[
            PartVisualObservation(
                part_id="head_main",
                ortho_masks=gt_quartet.ortho_input_masks,
                metric_bbox_m=(0.20, 0.25, 0.22),
                domain_category="head_detail",
            ),
            PartVisualObservation(
                part_id="hair_main",
                ortho_masks=gt_quartet.ortho_input_masks,
                metric_bbox_m=(0.22, 0.28, 0.24),
                domain_category="hair_groom",
                field_leaf_pack_relpath="parts/hair/part_manifest.v1.json",
            ),
        ],
    )
    assert char_bp.parts[0].operator.op == "template_prior"
    assert char_bp.parts[1].operator.op == "field_leaf"
    assert char_bp.connections[0].connector_mode == "scalp_surface_attach"


def test_cli_recon_wgp_geo_subcommands_json_and_exit_codes(tmp_path: Path, capsys: object) -> None:
    bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "cli_mug",
            "category": "prop.tableware",
            "metric_bbox_m": [0.10, 0.10, 0.10],
            "params": [
                {"name": "r_scale", "default_value": 1.0, "min_value": 0.7, "max_value": 1.3}
            ],
            "parts": [
                {
                    "part_id": "cup",
                    "operator": {
                        "op": "revolve",
                        "radial_segments": 24,
                        "radial_scale_param": "r_scale",
                        "profile_rz": [[0.0, 0.0], [0.045, 0.0], [0.045, 0.095], [0.0, 0.095]],
                    },
                }
            ],
        }
    )
    wgp_file = tmp_path / "cli_mug.wgp"
    wgp_file.write_text(format_wgp_geo_dsl(bp), encoding="utf-8")

    # verify -> 0
    rc = cli_main(["--json", "recon", "wgp-geo", "verify", str(wgp_file), "--param", "r_scale=1.1"])
    assert rc == 0
    out_v = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out_v["valid"] is True
    assert out_v["resolved_params"]["r_scale"] == 1.1

    # verify out-of-range param -> 10 (CONTRACT_ERROR)
    rc_bad = cli_main(
        ["--json", "recon", "wgp-geo", "verify", str(wgp_file), "--param", "r_scale=5.0"]
    )
    assert rc_bad == 10
    err_v = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert "agent_fix_hint" in err_v

    # compile -> 0 + writes GLB
    out_dir = tmp_path / "compiled"
    rc_c = cli_main(
        [
            "--json",
            "recon",
            "wgp-geo",
            "compile",
            str(wgp_file),
            "--output",
            str(out_dir),
            "--strict-determinism",
        ]
    )
    assert rc_c == 0
    out_c = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out_c["all_manifold"] is True
    assert (out_dir / "cli_mug.glb").is_file()

    # snap-contour & decompose -> 0
    views_dir = tmp_path / "views"
    views_dir.mkdir()
    front_img = np.full((64, 64, 3), 255, dtype=np.uint8)
    front_img[10:54, 18:46] = 0
    (views_dir / "front.png").write_bytes(encode_png_stdlib(front_img))
    (views_dir / "right.png").write_bytes(encode_png_stdlib(front_img))

    rc_s = cli_main(
        [
            "--json",
            "recon",
            "wgp-geo",
            "snap-contour",
            "--mask",
            str(views_dir / "front.png"),
            "--mode",
            "revolve",
        ]
    )
    assert rc_s == 0
    out_s = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out_s["is_rotationally_symmetric"] is True

    dec_out = tmp_path / "dec_out"
    rc_d = cli_main(
        [
            "--json",
            "recon",
            "wgp-geo",
            "decompose",
            "--views-dir",
            str(views_dir),
            "--blueprint-id",
            "cli_dec_cyl",
            "--output",
            str(dec_out),
            "--max-rounds",
            "2",
        ]
    )
    assert rc_d == 0
    out_d = json.loads(capsys.readouterr().out)  # type: ignore[attr-defined]
    assert out_d["all_manifold"] is True
    assert (dec_out / "cli_dec_cyl.wgp").is_file()

    # missing file -> 20 (ASSET_NOT_FOUND)
    rc_miss = cli_main(["--json", "recon", "wgp-geo", "verify", str(tmp_path / "missing.wgp")])
    assert rc_miss == 20
