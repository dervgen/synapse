# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & negative-guard tests for PR-BP01 (SYN-RFC-0077 blueprint schema, ingest & CLI)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from synapse.cli import main_synapse as cli_main
from synapse.errors import AssetNotFoundError, ContractValidationError, RewardHackingError
from synapse.io.png import encode_png_stdlib
from synapse.models.decontam import DecontamLock, DecontamLockEntry, save_decontam_lock
from synapse.recon.blueprint import (
    AssemblyBlueprintV1,
    BlueprintPartManifestV1,
    ColorLegendSpec,
    normalize_socket_name,
    separate_semantic_guide_channels,
    validate_blueprint_pack,
    validate_blueprint_part,
)


def _draw_alignment_frame(img: np.ndarray, margin: int = 12) -> None:
    """Draw a 2px #CCCCCC square alignment frame around the image."""
    h, w, _ = img.shape
    img[margin : margin + 2, margin : w - margin] = (204, 204, 204)
    img[h - margin - 2 : h - margin, margin : w - margin] = (204, 204, 204)
    img[margin : h - margin, margin : margin + 2] = (204, 204, 204)
    img[margin : h - margin, w - margin - 2 : w - margin] = (204, 204, 204)


def _make_ortho_wireframe_png(
    size: int = 256,
    *,
    box_x0: float = 0.25,
    box_x1: float = 0.75,
    box_y0: float = 0.15,
    box_y1: float = 0.85,
    margin: int = 12,
    haze_fill: bool = False,
) -> bytes:
    """Synthesize a clean orthographic hidden-line wireframe PNG with alignment frame."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    _draw_alignment_frame(img, margin=margin)
    inner_0 = margin + 4
    inner_1 = size - margin - 4
    span = inner_1 - inner_0
    x0 = inner_0 + round(box_x0 * span)
    x1 = inner_0 + round(box_x1 * span)
    y0 = inner_0 + round(box_y0 * span)
    y1 = inner_0 + round(box_y1 * span)

    if haze_fill:
        # Simulate see-through back-line gray haze (violates NEG-BP02)
        img[y0:y1, x0:x1] = (155, 155, 155)

    # Draw crisp black rectangle outline + sparse quad grid lines
    img[y0 : y0 + 2, x0:x1] = (0, 0, 0)
    img[y1 - 2 : y1, x0:x1] = (0, 0, 0)
    img[y0:y1, x0 : x0 + 2] = (0, 0, 0)
    img[y0:y1, x1 - 2 : x1] = (0, 0, 0)
    mid_x = (x0 + x1) // 2
    mid_y = (y0 + y1) // 2
    img[y0:y1, mid_x : mid_x + 1] = (0, 0, 0)
    img[mid_y : mid_y + 1, x0:x1] = (0, 0, 0)
    return encode_png_stdlib(img)


def _make_contact_sheet_png(
    grid: int = 4,
    cell_size: int = 64,
    *,
    width_frac: float = 0.50,
    hollow: bool = True,
    corrupt_cell: tuple[int, int] | None = None,
) -> bytes:
    """Synthesize a clean 4x4 Contact Sheet with #404040 solid fill and optional hollow cavity."""
    total = grid * cell_size
    img = np.full((total, total, 3), 255, dtype=np.uint8)
    # Draw 4px #CCCCCC dividers
    for k in range(1, grid):
        pos = k * cell_size
        img[pos - 2 : pos + 2, :] = (204, 204, 204)
        img[:, pos - 2 : pos + 2] = (204, 204, 204)

    inset = 6
    inner = cell_size - 2 * inset
    for r in range(grid):
        for c in range(grid):
            y_base = r * cell_size + inset
            x_base = c * cell_size + inset
            cx = 0.50
            w_f = width_frac
            if corrupt_cell == (r, c):
                # Inject > 20% horizontal shift drift (NEG-BP01)
                cx = 0.72
                w_f = 0.22
            x0 = x_base + round((cx - 0.5 * w_f) * inner)
            x1 = x_base + round((cx + 0.5 * w_f) * inner)
            y0 = y_base + round(0.25 * inner)
            y1 = y_base + round(0.75 * inner)
            img[y0:y1, x0:x1] = (64, 64, 64)
            img[y0 : y0 + 2, x0:x1] = (0, 0, 0)
            img[y1 - 2 : y1, x0:x1] = (0, 0, 0)
            img[y0:y1, x0 : x0 + 2] = (0, 0, 0)
            img[y0:y1, x1 - 2 : x1] = (0, 0, 0)
            if hollow and (x1 - x0) >= 12 and (y1 - y0) >= 12:
                # Carve hollow white interior cavity
                img[y0 + 5 : y1 - 5, x0 + 5 : x1 - 5] = (255, 255, 255)
    return encode_png_stdlib(img)


def _make_4color_guide_png(
    size: int = 256,
    *,
    box_x0: float = 0.25,
    box_x1: float = 0.75,
    box_y0: float = 0.15,
    box_y1: float = 0.85,
    margin: int = 12,
) -> bytes:
    """Synthesize a crisp 4-color semantic topology guide PNG aligned to the ortho silhouette."""
    img = np.full((size, size, 3), 255, dtype=np.uint8)
    _draw_alignment_frame(img, margin=margin)
    inner_0 = margin + 4
    inner_1 = size - margin - 4
    span = inner_1 - inner_0
    x0 = inner_0 + round(box_x0 * span)
    x1 = inner_0 + round(box_x1 * span)
    y0 = inner_0 + round(box_y0 * span)
    y1 = inner_0 + round(box_y1 * span)
    w_box = x1 - x0
    h_box = y1 - y0
    mid_x = (x0 + x1) // 2

    # Black outer silhouette border
    img[y0 : y0 + 2, x0:x1] = (0, 0, 0)
    img[y1 - 2 : y1, x0:x1] = (0, 0, 0)
    img[y0:y1, x0 : x0 + 2] = (0, 0, 0)
    img[y0:y1, x1 - 2 : x1] = (0, 0, 0)
    # Red sharp crease bar + anti-aliased fringe
    r_y0 = y0 + round(0.12 * h_box)
    img[r_y0 : r_y0 + 6, x0 + 4 : x1 - 4] = (255, 0, 0)
    img[r_y0 + 6 : r_y0 + 7, x0 + 4 : x1 - 4] = (220, 120, 120)
    # Blue primary edge loop bar
    b_y0 = y0 + round(0.42 * h_box)
    img[b_y0 : b_y0 + 6, x0 + 4 : x1 - 4] = (0, 102, 255)
    # Green symmetry / UV seam vertical bar
    img[y0 + 4 : y1 - 4, mid_x - 2 : mid_x + 2] = (0, 184, 76)
    # Black base interior horizontal quad line
    k_y0 = y0 + round(0.72 * h_box)
    img[k_y0 : k_y0 + 4, x0 + 4 : x1 - 4] = (0, 0, 0)
    assert w_box > 10 and h_box > 10
    return encode_png_stdlib(img)


def _write_valid_part(
    part_dir: Path,
    *,
    part_id: str = "mug_body",
    domain_category: str = "generic_rigid",
    topology_policy: str = "strict",
    corrupt_slice_cell: tuple[int, int] | None = None,
    side_height_drift: float = 0.0,
    haze_front: bool = False,
) -> Path:
    part_dir.mkdir(parents=True, exist_ok=True)
    (part_dir / "ortho_front.png").write_bytes(_make_ortho_wireframe_png(haze_fill=haze_front))
    (part_dir / "ortho_side.png").write_bytes(
        _make_ortho_wireframe_png(
            box_y0=0.15 + side_height_drift,
            box_y1=0.85,
        )
    )
    (part_dir / "ortho_top.png").write_bytes(_make_ortho_wireframe_png(box_y0=0.25, box_y1=0.75))
    (part_dir / "slices_y_4x4.png").write_bytes(
        _make_contact_sheet_png(corrupt_cell=corrupt_slice_cell)
    )
    (part_dir / "guides_front.png").write_bytes(_make_4color_guide_png())

    manifest = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": part_id,
        "domain_category": domain_category,
        "topology_policy": topology_policy,
        "growth_engine": "slice_sdf_512",
        "local_axis": "Y",
        "metric_bbox_m": [0.12, 0.10, 0.09],
        "ortho_views": [
            {"view_id": "front", "relpath": "ortho_front.png"},
            {"view_id": "side", "relpath": "ortho_side.png"},
            {"view_id": "top", "relpath": "ortho_top.png"},
        ],
        "slice_sheets": [
            {
                "relpath": "slices_y_4x4.png",
                "axis": "Y",
                "grid_rows": 4,
                "grid_cols": 4,
                "divider_px": 4,
                "cell_margin_px": 6,
            }
        ],
        "guides": [{"view_id": "front", "relpath": "guides_front.png"}],
        "sockets": [
            {"socket_name": "wrist_l_socket", "kind": "open_boundary_ring", "ring_vertex_count": 16}
        ],
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
    }
    manifest_path = part_dir / "part_manifest.v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return part_dir


def test_normalize_socket_name_matches_forgekit_convention() -> None:
    assert normalize_socket_name("grip_socket") == "socket_grip"
    assert normalize_socket_name("socket_wrist_l") == "socket_wrist_l"
    assert normalize_socket_name("neck_top") == "socket_neck_top"


def test_validate_single_part_happy_path_and_hollow_cavity_preserved(tmp_path: Path) -> None:
    part_dir = _write_valid_part(tmp_path / "mug")
    report = validate_blueprint_part(part_dir)
    assert report.passed is True
    assert report.part_id == "mug_body"
    assert len(report.ortho_envelopes) == 3
    assert all(e.calibration_box.frame_detected for e in report.ortho_envelopes)
    assert report.cross_view.passed is True
    assert report.cross_view.max_drift_ratio <= 0.02
    assert len(report.slice_stacks) == 1
    stack = report.slice_stacks[0]
    assert stack.masks.shape[0] == 16
    # Verify interior hollow white cavity stayed False (not filled solid)
    center_y = stack.masks.shape[1] // 2
    center_x = stack.masks.shape[2] // 2
    assert bool(stack.masks[8, center_y, center_x]) is False
    # Verify 4-color guide channels extracted
    counts = report.guide_pixel_counts["front"]
    assert counts["sharp_crease"] > 300
    assert counts["edge_loop"] > 300
    assert counts["uv_seam"] > 200
    assert counts["base_wire"] > 200


def test_neg_bp01_rejects_cross_view_height_drift(tmp_path: Path) -> None:
    # 0.14 shift on 0.70 height -> 20% height drift (> 8% threshold)
    part_dir = _write_valid_part(tmp_path / "drifted_view", side_height_drift=0.14)
    with pytest.raises(ContractValidationError) as exc_info:
        validate_blueprint_part(part_dir, max_view_drift=0.08)
    assert "NEG-BP01" in str(exc_info.value)
    assert "side" in str(exc_info.value)


def test_neg_bp01_rejects_contact_sheet_cell_drift_with_row_col_hint(tmp_path: Path) -> None:
    part_dir = _write_valid_part(tmp_path / "drifted_cell", corrupt_slice_cell=(2, 3))
    with pytest.raises(ContractValidationError) as exc_info:
        validate_blueprint_part(part_dir, max_slice_drift=0.10)
    msg = str(exc_info.value)
    assert "NEG-BP01" in msg
    assert "row=2, col=3" in msg
    assert "row=2, col=3" in exc_info.value.agent_fix_hint


def test_neg_bp02_rejects_see_through_gray_haze_contamination(tmp_path: Path) -> None:
    part_dir = _write_valid_part(tmp_path / "hazy_view", haze_front=True)
    with pytest.raises(ContractValidationError) as exc_info:
        validate_blueprint_part(part_dir)
    assert "NEG-BP02" in str(exc_info.value)


def test_neg_bp03_rejects_training_allowed_and_simhash_collision(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NEG-BP03"):
        BlueprintPartManifestV1(
            part_id="bad_tos",
            provenance={"source": "nano_banana_3_web", "training_allowed": True},  # type: ignore[arg-type]
        )

    part_dir = _write_valid_part(tmp_path / "colliding_part")
    baseline = validate_blueprint_part(part_dir)
    lock_path = tmp_path / "decontam.lock.json"
    lock = DecontamLock(
        entries=[
            DecontamLockEntry(
                benchmark="blueprint-gold-v1",
                task_id="locked_mug",
                sha256=baseline.ortho_envelopes[0].sha256,
                geometry_simhash64=baseline.part_simhash64,
                hash_space="image_perceptual_2d",
            )
        ]
    )
    save_decontam_lock(lock, lock_path)

    with pytest.raises(RewardHackingError) as exc_info:
        validate_blueprint_pack(part_dir, decontam_lock_path=lock_path)
    assert exc_info.value.exit_code == 60


def test_neg_bp06_blocks_boolean_skin_merge_on_hair_assembly(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NEG-BP06"):
        AssemblyBlueprintV1.model_validate(
            {
                "assembly_id": "bad_hair_merge",
                "parts": [
                    {
                        "part_id": "head_main",
                        "manifest_relpath": "parts/head/part_manifest.v1.json",
                        "domain_category": "head_detail",
                        "wearable_slot": "BodySkin",
                    },
                    {
                        "part_id": "hair_main",
                        "manifest_relpath": "parts/hair/part_manifest.v1.json",
                        "domain_category": "hair_groom",
                        "growth_engine": "hair_groom_pack",
                        "wearable_slot": "HairScalp",
                    },
                ],
                "connections": [
                    {
                        "connector_id": "illegal_hair_weld",
                        "parent_part_id": "head_main",
                        "parent_socket": "scalp_crown",
                        "child_part_id": "hair_main",
                        "child_socket": "hair_root",
                        "mode": "sdf_smooth_union",
                    }
                ],
            }
        )


def test_validate_multi_part_assembly_with_mirror_and_hair_and_cli_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asm_dir = tmp_path / "pilot_human"
    _write_valid_part(asm_dir / "parts" / "arm_l", part_id="arm_l", domain_category="limb_organic")
    _write_valid_part(
        asm_dir / "parts" / "hair_main",
        part_id="hair_main",
        domain_category="hair_clumps",
        topology_policy="open_surface_allowed",
    )
    asm_manifest = {
        "schema_version": "assembly_blueprint.v1",
        "assembly_id": "pilot_human_mini",
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
        "parts": [
            {
                "part_id": "arm_l",
                "manifest_relpath": "parts/arm_l/part_manifest.v1.json",
                "domain_category": "limb_organic",
                "growth_engine": "slice_sdf_512",
                "wearable_slot": "BodySkin",
            },
            {
                "part_id": "arm_r",
                "domain_category": "limb_organic",
                "growth_engine": "mirror_clone",
                "mirror_source_part_id": "arm_l",
                "wearable_slot": "BodySkin",
            },
            {
                "part_id": "hair_main",
                "manifest_relpath": "parts/hair_main/part_manifest.v1.json",
                "domain_category": "hair_clumps",
                "growth_engine": "slice_sdf_512",
                "wearable_slot": "HairScalp",
            },
        ],
        "connections": [
            {
                "connector_id": "hair_attach",
                "parent_part_id": "arm_l",
                "parent_socket": "scalp_crown",
                "child_part_id": "hair_main",
                "child_socket": "hair_root",
                "mode": "scalp_surface_attach",
            }
        ],
    }
    (asm_dir / "assembly_blueprint.v1.json").write_text(
        json.dumps(asm_manifest, indent=2), encoding="utf-8"
    )

    rc = cli_main(["recon", "blueprint", "validate", str(asm_dir), "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["assembly_id"] == "pilot_human_mini"
    assert payload["part_count"] == 3
    assert payload["mirrored_parts"] == ["arm_r"]
    assert payload["connection_count"] == 1


def test_cli_validate_missing_path_exits_20(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = cli_main(["recon", "blueprint", "validate", str(tmp_path / "does_not_exist"), "--json"])
    assert rc == 20
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 20
    assert "agent_fix_hint" in payload


def test_separate_semantic_guide_channels_precision() -> None:
    from synapse.io.png import decode_png_strict

    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    img[10:14, 10:54] = (255, 0, 0)  # red: 4 * 44 = 176
    img[22:26, 10:54] = (0, 102, 255)  # blue: 176
    img[34:38, 10:54] = (0, 184, 76)  # green: 176
    img[46:50, 10:54] = (0, 0, 0)  # black: 176
    masks = separate_semantic_guide_channels(img, ColorLegendSpec())
    counts = masks.pixel_counts()
    assert counts["sharp_crease"] == 176
    assert counts["edge_loop"] == 176
    assert counts["uv_seam"] == 176
    assert counts["base_wire"] == 176
    # Verify missing file raises AssetNotFoundError via Tier-1 png codec
    with pytest.raises(AssetNotFoundError):
        decode_png_strict(Path("/nonexistent/blueprint_test.png"))


def test_contact_sheet_crops_outer_calibration_frame_before_slicing() -> None:
    """Verify outer #CCCCCC border on a 4x4 Contact Sheet is cropped before grid cell splitting."""
    from synapse.recon.blueprint._vision import split_contact_sheet_and_align
    from synapse.recon.blueprint.schema import CalibrationFrameSpec, SliceSheetSpec

    # Create a 512x512 canvas with a 10% white margin + 2px #CCCCCC outer border around a 4x4 grid
    img = np.full((512, 512, 3), 255, dtype=np.uint8)
    m = 52
    img[m : m + 2, m : 512 - m] = (204, 204, 204)
    img[512 - m - 2 : 512 - m, m : 512 - m] = (204, 204, 204)
    img[m : 512 - m, m : m + 2] = (204, 204, 204)
    img[m : 512 - m, 512 - m - 2 : 512 - m] = (204, 204, 204)

    inner_start = m + 4
    inner_end = 512 - m - 4
    grid_span = inner_end - inner_start
    cell = grid_span // 4
    for r in range(4):
        for c in range(4):
            cy = inner_start + r * cell + cell // 2
            cx = inner_start + c * cell + cell // 2
            yy, xx = np.ogrid[:512, :512]
            disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= (cell // 4) ** 2
            img[disk] = (64, 64, 64)

    stack = split_contact_sheet_and_align(
        img,
        SliceSheetSpec(relpath="sheet.png", axis="Y", grid_rows=4, grid_cols=4),
        sha256="0" * 64,
        calibration_spec=CalibrationFrameSpec(present=True, margin_ratio=0.10),
    )
    # Every cell's disk centroid should be centered near (0.5, 0.5) across all 4 rows & 4 cols
    for cell_rep in stack.cells:
        assert cell_rep.bbox_norm is not None
        cx_n = 0.5 * (cell_rep.bbox_norm[0] + cell_rep.bbox_norm[2])
        cy_n = 0.5 * (cell_rep.bbox_norm[1] + cell_rep.bbox_norm[3])
        assert abs(cx_n - 0.5) < 0.04, (
            f"cell ({cell_rep.row},{cell_rep.col}) x-center drifted: {cx_n}"
        )
        assert abs(cy_n - 0.5) < 0.04, (
            f"cell ({cell_rep.row},{cell_rep.col}) y-center drifted: {cy_n}"
        )


def test_guide_alignment_auto_corrects_small_drift_and_rejects_large_drift(tmp_path: Path) -> None:
    """NB3-FIX-01 / RQ-02: guide drift <= 5% auto-aligns to ortho_envelopes; > 5% fails closed (10)."""
    # 1) Small 2% X-center shift (within <= 0.05 threshold) -> passes and records affine correction
    small_dir = _write_valid_part(tmp_path / "small_guide_drift")
    (small_dir / "guides_front.png").write_bytes(
        _make_4color_guide_png(box_x0=0.26, box_x1=0.76, box_y0=0.15, box_y1=0.85)
    )
    rep = validate_blueprint_part(small_dir, max_guide_drift=0.05)
    assert rep.passed is True
    assert "front" in rep.guide_alignments
    g_rep = rep.guide_alignments["front"]
    assert g_rep.passed is True
    assert 0.005 < g_rep.drift_ratio <= 0.05
    assert abs(g_rep.applied_shift_x) > 0.005

    # 2) Severe 16% X-center shift (> 0.05 threshold) -> NEG-BP01 ContractValidationError (ExitCode 10)
    bad_dir = _write_valid_part(tmp_path / "severe_guide_drift")
    (bad_dir / "guides_front.png").write_bytes(
        _make_4color_guide_png(box_x0=0.33, box_x1=0.83, box_y0=0.15, box_y1=0.85)
    )
    with pytest.raises(ContractValidationError) as exc_info:
        validate_blueprint_part(bad_dir, max_guide_drift=0.05)
    assert "NEG-BP01" in str(exc_info.value)
    assert "front" in str(exc_info.value)


def test_nb3_workflow_helpers_template_2x2_patch_and_toroidal_roll() -> None:
    """NB3-OPT-01..04: verify Contact Sheet Ref-3 template, 2x2 split, neighbor mask, and toroidal roll."""
    from synapse.recon.blueprint import (
        build_toroidal_roll_seam_mask,
        extract_2x2_neighbor_patch_and_mask,
        generate_contact_sheet_template,
        split_2x2_grid_image,
        unroll_toroidal_image,
    )

    # 1. Blank 4x4 #CCCCCC + #E8E8E8 crosshair template (NB3-OPT-02)
    tpl = generate_contact_sheet_template(4, 4, size_px=256, divider_px=4, draw_crosshair=True)
    assert tpl.shape == (256, 256, 3)
    assert tuple(int(c) for c in tpl[64, 32]) == (204, 204, 204)  # #CCCCCC horizontal divider
    assert tuple(int(c) for c in tpl[32, 32]) == (232, 232, 232)  # #E8E8E8 center crosshair

    # 2. 2x2 single-pass grid splitter (NB3-OPT-01 / RQ-04)
    grid2 = np.zeros((128, 128, 3), dtype=np.uint8)
    grid2[:62, :62] = (10, 20, 30)
    grid2[:62, 66:] = (40, 50, 60)
    grid2[66:, :62] = (70, 80, 90)
    grid2[66:, 66:] = (100, 110, 120)
    quads = split_2x2_grid_image(grid2, divider_px=4)
    assert set(quads.keys()) == {"top_left", "top_right", "bottom_left", "bottom_right"}
    assert tuple(int(c) for c in quads["top_left"][10, 10]) == (10, 20, 30)
    assert tuple(int(c) for c in quads["bottom_right"][10, 10]) == (100, 110, 120)

    # 3. 2x2 neighbor 2K-style Hard-Mask extraction on 4x4 sheet (NB3-OPT-03)
    patch, mask, bbox = extract_2x2_neighbor_patch_and_mask(
        tpl, grid_rows=4, grid_cols=4, bad_row=3, bad_col=3, divider_px=4
    )
    assert patch.shape == (128, 128, 3)
    assert mask.shape == (128, 128)
    assert bbox == (128, 256, 128, 256)
    # Only the bottom-right quadrant of the 2x2 patch (cell 3,3) is white (255)
    assert int(mask[96, 96]) == 255
    assert int(mask[32, 32]) == 0
    assert int(mask[32, 96]) == 0
    assert int(mask[96, 32]) == 0

    # 4. 50% toroidal roll + cross seam mask + exact inverse unroll (NB3-OPT-04)
    tex = np.arange(64 * 64 * 3, dtype=np.uint8).reshape(64, 64, 3)
    rolled, seam_mask = build_toroidal_roll_seam_mask(tex, seam_band_px=8)
    assert seam_mask.shape == (64, 64)
    assert int(seam_mask[32, 5]) == 255  # horizontal center band
    assert int(seam_mask[5, 32]) == 255  # vertical center band
    assert int(seam_mask[5, 5]) == 0  # corner untouched
    assert np.array_equal(unroll_toroidal_image(rolled), tex)


def test_8x8_contact_sheet_template_and_borderless_8x8_preserve_all_64_cells() -> None:
    """P1-3 fix: 8x8 sheets (with outer border OR borderless) never crop away outer ring of cells."""
    from synapse.recon.blueprint import generate_contact_sheet_template
    from synapse.recon.blueprint._vision import split_contact_sheet_and_align
    from synapse.recon.blueprint.schema import CalibrationFrameSpec, SliceSheetSpec

    for include_outer_border in (True, False):
        sheet = generate_contact_sheet_template(
            8, 8, size_px=512, divider_px=4, draw_crosshair=True
        )
        if not include_outer_border:
            sheet[:3, :] = 255
            sheet[-3:, :] = 255
            sheet[:, :3] = 255
            sheet[:, -3:] = 255

        cell = 512 // 8
        yy, xx = np.ogrid[:512, :512]
        for r in range(8):
            for c in range(8):
                cy = r * cell + cell // 2
                cx = c * cell + cell // 2
                disk = (yy - cy) ** 2 + (xx - cx) ** 2 <= (cell // 4) ** 2
                sheet[disk] = (64, 64, 64)

        stack = split_contact_sheet_and_align(
            sheet,
            SliceSheetSpec(relpath="sheet_8x8.png", axis="Y", grid_rows=8, grid_cols=8),
            sha256="1" * 64,
            calibration_spec=CalibrationFrameSpec(present=True, margin_ratio=0.10),
        )
        assert stack.masks.shape[0] == 64
        for cell_rep in stack.cells:
            assert cell_rep.bbox_norm is not None
            cx_n = 0.5 * (cell_rep.bbox_norm[0] + cell_rep.bbox_norm[2])
            cy_n = 0.5 * (cell_rep.bbox_norm[1] + cell_rep.bbox_norm[3])
            assert abs(cx_n - 0.5) < 0.08, (
                f"8x8 cell ({cell_rep.row},{cell_rep.col}) x drifted: {cx_n}"
            )
            assert abs(cy_n - 0.5) < 0.08, (
                f"8x8 cell ({cell_rep.row},{cell_rep.col}) y drifted: {cy_n}"
            )
