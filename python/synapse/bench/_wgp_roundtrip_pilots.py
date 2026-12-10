# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Representative G1-G4 pilot reference blueprints & HTML dashboard for WGP-RoundTrip-Bench v1."""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.io.png import encode_png_stdlib
from synapse.recon.wgp_geo.schema import WgpGeoBlueprint


@dataclass(frozen=True)
class PilotRoundTripCase:
    """Self-contained pilot Ground-Truth & perturbed prediction pair across Tiers G1-G4."""

    slot_id: str
    tier: str
    gt_blueprint: WgpGeoBlueprint
    perturbed_init_overrides: dict[str, float]


def build_pilot_cases(work_dir: Path) -> list[PilotRoundTripCase]:
    """Construct 4 representative G1-G4 pilot cases with parameterized WGP-Geo blueprints."""
    hair_dir = work_dir / "parts" / "hair_main"
    hair_dir.mkdir(parents=True, exist_ok=True)
    if not (hair_dir / "front.png").is_file():
        (hair_dir / "front.png").write_bytes(
            encode_png_stdlib(np.full((32, 32, 3), 255, dtype=np.uint8))
        )
    (hair_dir / "part_manifest.v1.json").write_text(
        '{"schema_version":"wireframe_blueprint_pack.v1","part_id":"hair_main",'
        '"domain_category":"hair_groom","topology_policy":"curve_bundle",'
        '"growth_engine":"hair_groom_pack","metric_bbox_m":[0.21,0.25,0.23],'
        '"ortho_views":[{"view_id":"front","relpath":"front.png"}]}',
        encoding="utf-8",
    )

    # G1: Hollow ceramic mug with ear handle (revolve + quad_loft)
    g1_mug = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "RT01_ceramic_mug_hollow",
            "category": "prop.tableware",
            "metric_bbox_m": [0.130, 0.110, 0.096],
            "params": [
                {"name": "r_scale", "default_value": 1.0, "min_value": 0.70, "max_value": 1.35},
                {"name": "h_scale", "default_value": 1.0, "min_value": 0.70, "max_value": 1.35},
            ],
            "constraints": [{"expression": "r_scale >= 0.72 && h_scale >= 0.72"}],
            "parts": [
                {
                    "part_id": "cup_body",
                    "domain_category": "generic_rigid",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "revolve",
                        "axis": "Y",
                        "radial_segments": 32,
                        "min_wall_mm": 3.5,
                        "radial_scale_param": "r_scale",
                        "height_scale_param": "h_scale",
                        "profile_rz": [
                            [0.000, 0.000],
                            [0.045, 0.000],
                            [0.045, 0.100],
                            [0.0405, 0.100],
                            [0.0405, 0.008],
                            [0.000, 0.008],
                        ],
                    },
                },
                {
                    "part_id": "ear_handle",
                    "domain_category": "generic_rigid",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 12,
                        "spine_3d": [
                            [0.043, 0.080, 0.0],
                            [0.070, 0.078, 0.0],
                            [0.074, 0.052, 0.0],
                            [0.068, 0.026, 0.0],
                            [0.043, 0.025, 0.0],
                        ],
                        "radii_profile_m": [
                            [0.006, 0.005],
                            [0.006, 0.005],
                            [0.006, 0.005],
                            [0.006, 0.005],
                            [0.006, 0.005],
                        ],
                    },
                },
            ],
        }
    )

    # G2: Multi-part alloy wheel hub + spoke array + brake caliper
    g2_wheel = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "RT12_bmw_alloy_wheel_caliper",
            "category": "vehicle.wheel_assembly",
            "metric_bbox_m": [0.46, 0.24, 0.46],
            "params": [
                {"name": "rim_scale", "default_value": 1.0, "min_value": 0.75, "max_value": 1.30},
            ],
            "parts": [
                {
                    "part_id": "outer_rim_barrel",
                    "domain_category": "rigid_prop",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "revolve",
                        "axis": "Y",
                        "radial_segments": 36,
                        "radial_scale_param": "rim_scale",
                        "profile_rz": [
                            [0.175, -0.095],
                            [0.210, -0.095],
                            [0.210, 0.095],
                            [0.175, 0.095],
                        ],
                    },
                },
                {
                    "part_id": "center_hub",
                    "domain_category": "rigid_prop",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "prim",
                        "kind": "cylinder",
                        "radius_m": 0.058,
                        "height_m": 0.11,
                        "radial_segments": 24,
                    },
                },
                {
                    "part_id": "radial_spokes_5x",
                    "domain_category": "rigid_prop",
                    "topology_policy": "strict",
                    "operator": {
                        "op": "modifier",
                        "kind": "circular_array",
                        "axis": "Y",
                        "count": 5,
                        "radius_m": 0.115,
                        "child": {
                            "op": "prim",
                            "kind": "box",
                            "size_m": [0.115, 0.028, 0.026],
                        },
                    },
                },
            ],
        }
    )

    # G3: Open-collar & open-hem garment shell (NEG-BP05 open_surface_allowed)
    g3_jacket = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "RT13_garmentcode_tailored_jacket",
            "category": "apparel.outerwear",
            "metric_bbox_m": [0.96, 0.68, 0.34],
            "params": [
                {
                    "name": "torso_depth",
                    "default_value": 0.56,
                    "min_value": 0.38,
                    "max_value": 0.74,
                },
            ],
            "parts": [
                {
                    "part_id": "bodice_open_shell",
                    "domain_category": "apparel",
                    "topology_policy": "open_surface_allowed",
                    "operator": {
                        "op": "extrude",
                        "axis": "Y",
                        "depth_m": 0.56,
                        "depth_param": "torso_depth",
                        "taper_deg": 4.5,
                        "open_start_cap": True,
                        "open_end_cap": True,
                        "outer_loop_2d": [
                            [-0.21, -0.13],
                            [0.21, -0.13],
                            [0.23, 0.0],
                            [0.21, 0.13],
                            [-0.21, 0.13],
                            [-0.23, 0.0],
                        ],
                    },
                },
                {
                    "part_id": "sleeve_l",
                    "domain_category": "apparel",
                    "topology_policy": "open_surface_allowed",
                    "local_offset_m": [0.22, 0.16, 0.0],
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 16,
                        "open_start_ring": True,
                        "open_end_ring": True,
                        "spine_3d": [[0.0, 0.0, 0.0], [0.16, -0.14, 0.0], [0.30, -0.30, 0.0]],
                        "radii_profile_m": [[0.075, 0.070], [0.064, 0.060], [0.054, 0.050]],
                    },
                },
                {
                    "part_id": "sleeve_r",
                    "domain_category": "apparel",
                    "topology_policy": "open_surface_allowed",
                    "local_offset_m": [-0.22, 0.16, 0.0],
                    "operator": {
                        "op": "modifier",
                        "kind": "mirror",
                        "axis": "X",
                        "source_part_id": "sleeve_l",
                    },
                },
            ],
        }
    )

    # G4: Modular hero character upper-body (GNM-v3 head prior + QuadLoft limbs + mirror + hair)
    g4_hero = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "RT21_blender_cc0_modular_female_body",
            "category": "character.humanoid",
            "metric_bbox_m": [1.30, 0.90, 0.40],
            "params": [
                {
                    "name": "trunk_r_scale",
                    "default_value": 1.0,
                    "min_value": 0.75,
                    "max_value": 1.25,
                },
            ],
            "parts": [
                {
                    "part_id": "torso_trunk",
                    "domain_category": "body_skin",
                    "topology_policy": "strict",
                    "local_offset_m": [0.0, -0.28, 0.0],
                    "operator": {
                        "op": "revolve",
                        "axis": "Y",
                        "radial_segments": 24,
                        "radial_scale_param": "trunk_r_scale",
                        "profile_rz": [
                            [0.0, -0.24],
                            [0.13, -0.24],
                            [0.11, -0.04],
                            [0.15, 0.18],
                            [0.055, 0.25],
                            [0.0, 0.25],
                        ],
                    },
                },
                {
                    "part_id": "head_main",
                    "domain_category": "head_detail",
                    "topology_policy": "open_surface_allowed",
                    "local_offset_m": [0.0, 0.08, 0.0],
                    "operator": {
                        "op": "template_prior",
                        "family": "gnm_v3_head",
                        "shape_coeffs": [0.12, -0.08],
                    },
                },
                {
                    "part_id": "arm_l",
                    "domain_category": "limb_organic",
                    "topology_policy": "strict",
                    "local_offset_m": [0.16, -0.12, 0.0],
                    "operator": {
                        "op": "quad_loft",
                        "ring_vertex_count": 16,
                        "spine_3d": [[0.0, 0.0, 0.0], [0.22, -0.05, 0.0], [0.44, -0.10, 0.0]],
                        "radii_profile_m": [[0.046, 0.044], [0.038, 0.036], [0.027, 0.024]],
                    },
                },
                {
                    "part_id": "arm_r",
                    "domain_category": "limb_organic",
                    "topology_policy": "strict",
                    "local_offset_m": [-0.16, -0.12, 0.0],
                    "operator": {
                        "op": "modifier",
                        "kind": "mirror",
                        "axis": "X",
                        "source_part_id": "arm_l",
                    },
                },
                {
                    "part_id": "hair_main",
                    "domain_category": "hair_groom",
                    "topology_policy": "curve_bundle",
                    "local_offset_m": [0.0, 0.12, 0.0],
                    "operator": {
                        "op": "field_leaf",
                        "engine": "hair_groom_pack",
                        "pack_relpath": "parts/hair_main/part_manifest.v1.json",
                    },
                },
            ],
            "connections": [
                {
                    "parent_part_id": "head_main",
                    "child_part_id": "hair_main",
                    "connector_mode": "scalp_surface_attach",
                }
            ],
        }
    )

    return [
        PilotRoundTripCase(
            slot_id="RT01_ceramic_mug_hollow",
            tier="G1_analytic_hardsurface",
            gt_blueprint=g1_mug,
            perturbed_init_overrides={"r_scale": 0.80, "h_scale": 1.22},
        ),
        PilotRoundTripCase(
            slot_id="RT12_bmw_alloy_wheel_caliper",
            tier="G2_articulated_assembly",
            gt_blueprint=g2_wheel,
            perturbed_init_overrides={"rim_scale": 0.82},
        ),
        PilotRoundTripCase(
            slot_id="RT13_garmentcode_tailored_jacket",
            tier="G3_open_shell_hybrid",
            gt_blueprint=g3_jacket,
            perturbed_init_overrides={"torso_depth": 0.42},
        ),
        PilotRoundTripCase(
            slot_id="RT21_blender_cc0_modular_female_body",
            tier="G4_cinema_organic_hero",
            gt_blueprint=g4_hero,
            perturbed_init_overrides={"trunk_r_scale": 0.80},
        ),
    ]


def render_wgp_roundtrip_html(summary: dict[str, Any]) -> str:
    """Render a zero-CDN self-contained HTML scorecard for WGP-RoundTrip-Bench v1."""
    rows_html: list[str] = []
    for row in summary.get("pilot_results", []):
        ga = row["gate_a"]
        gb = row["gate_b"]
        gc = row["gate_c"]
        badge = "PASS" if row["passed"] else "FAIL"
        color = "#10b981" if row["passed"] else "#ef4444"
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(str(row['slot_id']))}</code></td>"
            f"<td>{html.escape(str(row['tier']))}</td>"
            f"<td>{ga['max_vertex_drift_m']:.1e} m / {ga['f1_at_2mm']:.3f}</td>"
            f"<td>{gb['part_graph_f1']:.3f} ({gb['matched_parts']}/{gb['gt_parts']})</td>"
            f"<td>{gc['init_chamfer_mm']:.2f} &rarr; <b>{gc['refined_chamfer_mm']:.2f} mm</b></td>"
            f"<td>{gc['init_holdout_ssim']:.3f} &rarr; <b>{gc['refined_holdout_ssim']:.3f}</b></td>"
            f"<td style='color:{color};font-weight:700'>{badge}</td>"
            "</tr>"
        )
    table_body = "\n".join(rows_html)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>WGP-RoundTrip-Bench v1 (SYN-RFC-0078)</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px}"
        "table{border-collapse:collapse;width:100%;margin-top:16px}"
        "th,td{border:1px solid #334155;padding:10px;text-align:left}"
        "th{background:#1e293b}code{color:#93c5fd}</style></head><body>"
        "<h1>WGP-RoundTrip-Bench v1 &mdash; 3-Gate Ground-Truth Attribution Report</h1>"
        f"<p>Provenance Tier: <code>{html.escape(str(summary.get('provenance_tier', 'Tier-S')))}</code> | "
        f"Tautological Self-Check: <b>{bool(summary.get('tautological_self_check', True))}</b> | "
        f"Manifest slots: <b>{summary.get('manifest_slot_count', 0)}</b> | "
        f"Holdout camera separation: <b>{summary.get('min_holdout_separation_deg', 0.0):.1f}&deg;</b></p>"
        "<table><thead><tr><th>Slot ID</th><th>Tier</th><th>Gate A (Drift / F1@2mm)</th>"
        "<th>Gate B (Part-Graph F1)</th><th>Gate C Chamfer (1-Shot &rarr; Loop)</th>"
        "<th>Gate C 8-View Holdout SSIM</th><th>Status</th></tr></thead>"
        f"<tbody>{table_body}</tbody></table></body></html>\n"
    )
