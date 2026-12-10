# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Wave 1 regression tests for WGP-Geo compiler, verifier, wireframe ingest & JobBundle stages."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.cli._recon_wgp_geo import _load_mask_array
from synapse.errors import ContractValidationError
from synapse.io.png import encode_png_stdlib
from synapse.pipeline.bundle_worker import BundleManifest
from synapse.pipeline.stages.blueprint import handle_wgp_geo_compile, handle_wgp_geo_decompose
from synapse.recon.wgp_geo import (
    BooleanOp,
    GeoConnection,
    GeoPart,
    GeoSocket,
    ModifierOp,
    PrimOp,
    QuadLoftOp,
    RevolveOp,
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    decompose_views_to_wgp_geo,
    format_wgp_geo_dsl,
    verify_wgp_geo_blueprint,
)
from synapse.recon.wgp_geo.inverse_decomposer import split_rotational_core_and_protrusion


def test_wgp_compiler_multi_hop_chain_preserves_grandchild() -> None:
    """Chained A -> B -> C merges MUST redirect via part_owner and never drop grandchild C."""
    bp = WgpGeoBlueprint(
        blueprint_id="chain_abc",
        category="character.limb",
        metric_bbox_m=(0.20, 0.60, 0.20),
        parts=[
            GeoPart(
                part_id="part_a",
                wearable_slot="BodySkin",
                operator=PrimOp(kind="cylinder", radius_m=0.04, height_m=0.20, radial_segments=16),
                sockets=[
                    GeoSocket(
                        socket_name="socket_a_top",
                        kind="rigid_mount",
                        local_position_m=(0.0, 0.10, 0.0),
                        local_normal=(0.0, 1.0, 0.0),
                        radius_m=0.04,
                    )
                ],
            ),
            GeoPart(
                part_id="part_b",
                operator=PrimOp(kind="cylinder", radius_m=0.035, height_m=0.18, radial_segments=16),
                sockets=[
                    GeoSocket(
                        socket_name="socket_b_bot",
                        kind="rigid_mount",
                        local_position_m=(0.0, -0.09, 0.0),
                        local_normal=(0.0, -1.0, 0.0),
                        radius_m=0.035,
                    ),
                    GeoSocket(
                        socket_name="socket_b_top",
                        kind="rigid_mount",
                        local_position_m=(0.0, 0.09, 0.0),
                        local_normal=(0.0, 1.0, 0.0),
                        radius_m=0.035,
                    ),
                ],
            ),
            GeoPart(
                part_id="part_c",
                wearable_slot="PropSlot",
                local_offset_m=(0.0, 0.28, 0.0),
                operator=PrimOp(kind="sphere", radius_m=0.04, radial_segments=16, rings=12),
                sockets=[
                    GeoSocket(
                        socket_name="socket_c_bot",
                        kind="rigid_mount",
                        local_position_m=(0.0, 0.24, 0.0),
                        local_normal=(0.0, -1.0, 0.0),
                        radius_m=0.03,
                    )
                ],
            ),
        ],
        connections=[
            GeoConnection(
                parent_part_id="part_a",
                parent_socket="socket_a_top",
                child_part_id="part_b",
                child_socket="socket_b_bot",
                connector_mode="sdf_smooth_union",
                blend_radius_mm=4.0,
            ),
            GeoConnection(
                parent_part_id="part_b",
                parent_socket="socket_b_top",
                child_part_id="part_c",
                child_socket="socket_c_bot",
                connector_mode="sdf_smooth_union",
                blend_radius_mm=4.0,
            ),
        ],
    )
    compiled = compile_wgp_geo_blueprint(bp)
    assert len(compiled.parts) == 1
    # Grandchild sphere at y ~ 0.28 MUST be fused into part_a, extending Y well above part_b alone
    max_y = float(np.max(compiled.merged_vertices[:, 1]))
    assert max_y > 0.22, f"Grandchild part_c was dropped! max_y={max_y}"


def test_wgp_boolean_passes_parts_cache_and_bevel_modifier() -> None:
    """BooleanOp containing a mirrored source_part_id and ModifierOp(kind='bevel') both compile."""
    bp = WgpGeoBlueprint(
        blueprint_id="bool_mirror_bevel",
        category="prop.mechanical",
        metric_bbox_m=(0.20, 0.12, 0.12),
        parts=[
            GeoPart(
                part_id="left_lug",
                wearable_slot="PropSlot",
                local_offset_m=(-0.03, 0.0, 0.0),
                operator=ModifierOp(
                    kind="bevel",
                    bevel_width_mm=2.0,
                    bevel_angle_deg=35.0,
                    child=PrimOp(kind="box", size_m=(0.04, 0.04, 0.04)),
                ),
            ),
            GeoPart(
                part_id="symmetric_brace",
                wearable_slot="PropSlot",
                attach_to="left_lug",
                operator=BooleanOp(
                    mode="union",
                    voxel_res=32,
                    left=PrimOp(kind="box", size_m=(0.08, 0.02, 0.02)),
                    right=ModifierOp(kind="mirror", axis="X", source_part_id="left_lug"),
                ),
            ),
        ],
    )
    compiled = compile_wgp_geo_blueprint(bp)
    assert compiled.parts[0].wearable_slot == "PropSlot"
    assert len(compiled.merged_vertices) > 20


def test_revolve_tapered_thin_wall_rejected_by_paired_min_wall_mm() -> None:
    """A tapered hollow cup with 0.5 mm actual wall MUST fail min_wall_mm=3.5 (no max-min bypass)."""
    # Outer wall tapers 0.045 -> 0.030; inner wall tapers 0.0445 -> 0.0295 (0.5 mm everywhere!)
    tapered_thin_profile = [
        (0.0, 0.0),
        (0.030, 0.0),
        (0.045, 0.10),
        (0.0445, 0.10),
        (0.0295, 0.005),
        (0.0, 0.005),
    ]
    bp = WgpGeoBlueprint(
        blueprint_id="thin_tapered_cup",
        category="prop.vessel",
        metric_bbox_m=(0.10, 0.10, 0.10),
        parts=[
            GeoPart(
                part_id="cup",
                operator=RevolveOp(profile_rz=tapered_thin_profile, min_wall_mm=3.5),
            )
        ],
    )
    with pytest.raises(ContractValidationError, match="NEG-WG04"):
        verify_wgp_geo_blueprint(bp)


def test_wgp_provenance_enforces_neg_bp03() -> None:
    """WgpGeoBlueprint carrying Nano Banana provenance MUST reject training_allowed=True."""
    with pytest.raises(ValueError, match="NEG-BP03"):
        WgpGeoBlueprint(
            blueprint_id="illegal_distill",
            category="prop.vessel",
            metric_bbox_m=(0.1, 0.1, 0.1),
            provenance={"source": "nano_banana_3_web", "training_allowed": True},  # type: ignore[arg-type]
            parts=[GeoPart(part_id="p0", operator=PrimOp(kind="box", size_m=(0.05, 0.05, 0.05)))],
        )


def test_load_mask_array_crops_frame_and_fills_wireframe_and_splits_mug(tmp_path: Path) -> None:
    """Wireframe PNG with #CCCCCC border is cropped, flood-filled, and split into core + handle."""
    img = np.full((256, 256, 3), 255, dtype=np.uint8)
    # 2px #CCCCCC outer calibration border
    m = 20
    img[m : m + 2, m : 256 - m] = (204, 204, 204)
    img[256 - m - 2 : 256 - m, m : 256 - m] = (204, 204, 204)
    img[m : 256 - m, m : m + 2] = (204, 204, 204)
    img[m : 256 - m, 256 - m - 2 : 256 - m] = (204, 204, 204)

    # Draw hollow black wireframe mug rectangle [60:200, 60:150] + right handle loop [90:170, 150:195]
    img[60:63, 60:150] = (0, 0, 0)
    img[197:200, 60:150] = (0, 0, 0)
    img[60:200, 60:63] = (0, 0, 0)
    img[60:200, 148:151] = (0, 0, 0)
    # Handle outer arc
    img[90:93, 150:195] = (0, 0, 0)
    img[167:170, 150:195] = (0, 0, 0)
    img[90:170, 192:195] = (0, 0, 0)

    png_path = tmp_path / "ortho_front.png"
    png_path.write_bytes(encode_png_stdlib(img))
    mask = _load_mask_array(png_path)

    # Interior of mug body must be filled True (not empty wireframe!)
    assert bool(mask[mask.shape[0] // 2, int(mask.shape[1] * 0.40)]) is True
    # Exterior margin outside border must be False
    assert bool(mask[2, 2]) is False

    # Asymmetric mug + handle splits into revolve core + quad_loft lateral protrusion
    split = split_rotational_core_and_protrusion(mask, metric_bbox_m=(0.12, 0.10, 0.09))
    assert split is not None
    obs_list, conns = split
    assert len(obs_list) == 2
    assert obs_list[0].prefer_op == "revolve"
    assert obs_list[1].prefer_op == "quad_loft"
    assert conns[0].connector_mode == "sdf_smooth_union"

    dec = decompose_views_to_wgp_geo(
        blueprint_id="bp01_synth_mug",
        category="prop.vessel",
        metric_bbox_m=(0.12, 0.10, 0.09),
        ortho_masks={"front": mask},
        max_rounds=1,
    )
    assert len(dec.blueprint.parts) == 2
    assert isinstance(dec.blueprint.parts[0].operator, RevolveOp)
    assert isinstance(dec.blueprint.parts[1].operator, QuadLoftOp)


def test_wgp_job_bundle_stages_compile_and_decompose(tmp_path: Path) -> None:
    """Registered JobBundle stages wgp_geo_compile & wgp_geo_decompose run end-to-end."""
    bp = WgpGeoBlueprint(
        blueprint_id="stage_cyl",
        category="prop.vessel",
        metric_bbox_m=(0.10, 0.12, 0.10),
        parts=[
            GeoPart(part_id="body", operator=PrimOp(kind="cylinder", radius_m=0.04, height_m=0.10))
        ],
    )
    wgp_p = tmp_path / "stage_cyl.wgp"
    wgp_p.write_text(format_wgp_geo_dsl(bp), encoding="utf-8")

    out_compile = tmp_path / "out_compile"
    res_c = handle_wgp_geo_compile(
        BundleManifest(
            job_id="j1",
            stage="wgp_geo_compile",
            inputs={"blueprint_path": str(wgp_p)},
            outputs={"output_dir": str(out_compile)},
            params={"strict_determinism": True},
        )
    )
    assert res_c["all_manifold"] is True
    assert (out_compile / "stage_cyl.glb").is_file()

    views_dir = tmp_path / "views"
    views_dir.mkdir()
    m = np.zeros((64, 64), dtype=bool)
    m[12:52, 18:46] = True
    np.save(views_dir / "front.npy", m)
    out_dec = tmp_path / "out_dec"
    res_d = handle_wgp_geo_decompose(
        BundleManifest(
            job_id="j2",
            stage="wgp_geo_decompose",
            inputs={"views_dir": str(views_dir)},
            outputs={"output_dir": str(out_dec)},
            params={"blueprint_id": "stage_dec", "max_rounds": 1},
        )
    )
    assert Path(str(res_d["wgp_path"])).is_file()
    assert Path(str(res_d["glb_path"])).is_file()
    assert json.dumps(res_d)
