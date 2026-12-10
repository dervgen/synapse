# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit & CLI tests for BlueprintBench-v1 testset curation and human sign-off (PR-BP13A)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.bench.blueprint_curator import (
    RUBRIC_ITEMS,
    approve_slot,
    build_review_bundle,
    reject_slot,
    validate_rubric_for_approval,
)
from synapse.cli import main_synapse as cli_main
from synapse.errors import ContractValidationError
from synapse.io.glb import parse_glb_chunks
from synapse.io.png import encode_png_stdlib


def _write_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_png_stdlib(rgb))


def _make_ortho_rect(w: int, h: int, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    ix0, ix1 = int(w * x0), int(w * x1)
    iy0, iy1 = int(h * y0), int(h * y1)
    # Crisp hidden-line wireframe outline + interior quad lines (opaque white fill)
    img[iy0 : iy0 + 2, ix0:ix1] = (15, 15, 15)
    img[iy1 - 2 : iy1, ix0:ix1] = (15, 15, 15)
    img[iy0:iy1, ix0 : ix0 + 2] = (15, 15, 15)
    img[iy0:iy1, ix1 - 2 : ix1] = (15, 15, 15)
    mid_y = (iy0 + iy1) // 2
    mid_x = (ix0 + ix1) // 2
    img[mid_y : mid_y + 1, ix0:ix1] = (20, 20, 20)
    img[iy0:iy1, mid_x : mid_x + 1] = (20, 20, 20)
    return img


def _make_hollow_sheet(rows: int = 4, cols: int = 4, cell: int = 48) -> np.ndarray:
    img = np.full((rows * cell, cols * cell, 3), 255, dtype=np.uint8)
    yy, xx = np.mgrid[0:cell, 0:cell]
    cy = cx = cell / 2.0
    inner = cell - 8  # matches default divider/cell_margin inset=4px on each side
    outer_r = 0.30 * inner  # diameter = 0.60 * inner matching ortho x0=0.20..0.80
    inner_r = 0.14 * inner
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        mask = rr <= outer_r
        if idx >= 3:
            mask &= rr >= inner_r
        tile = np.full((cell, cell, 3), 255, dtype=np.uint8)
        tile[mask] = (18, 18, 18)
        img[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = tile
    return img


def _make_single_part_pack(root: Path, part_id: str = "mug_bp01") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_png(root / "front.png", _make_ortho_rect(128, 128, 0.20, 0.80, 0.15, 0.85))
    _write_png(root / "right.png", _make_ortho_rect(128, 128, 0.20, 0.80, 0.15, 0.85))
    _write_png(root / "slices_y.png", _make_hollow_sheet(4, 4, 48))
    manifest: dict[str, Any] = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": part_id,
        "domain_category": "generic_rigid",
        "wearable_slot": "PropSlot",
        "growth_engine": "slice_sdf_512",
        "metric_bbox_m": [0.10, 0.12, 0.10],
        "ortho_views": [
            {"view_id": "front", "relpath": "front.png", "resolution_tier": "2k"},
            {"view_id": "right", "relpath": "right.png", "resolution_tier": "2k"},
        ],
        "slice_sheets": [
            {
                "axis": "Y",
                "relpath": "slices_y.png",
                "rows": 4,
                "cols": 4,
                "slice_count": 16,
                "range_m": [0.0, 0.12],
                "resolution_tier": "4k",
            }
        ],
        "training_allowed": False,
    }
    (root / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _copy_repo_manifest(tmp_path: Path) -> Path:
    src = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "blueprint_bench" / "manifest_v1.json"
    )
    dst = tmp_path / "manifest_v1.json"
    shutil.copyfile(src, dst)
    return dst


def test_build_review_bundle_renders_zero_cdn_html_and_locks_hashes(tmp_path: Path) -> None:
    pack_dir = _make_single_part_pack(tmp_path / "staging" / "BP01_ceramic_mug_hollow")
    manifest_copy = _copy_repo_manifest(tmp_path)
    out_dir = tmp_path / "review_bp01"

    bundle = build_review_bundle(
        "BP01_ceramic_mug_hollow",
        pack_dir,
        out_dir,
        manifest_path=manifest_copy,
        target_layers=48,
        lateral_resolution=32,
        update_manifest_status=True,
    )

    assert bundle.slot_id == "BP01_ceramic_mug_hollow"
    assert bundle.is_assembly is False
    assert bundle.review_status == "mesh_generated_pending_review"
    assert len(bundle.input_pack_sha256) == 64
    assert len(bundle.reference_mesh_sha256) == 64
    assert len(bundle.simhash64_2d) == 16
    assert bundle.glb_path.is_file()
    assert bundle.bundle_json_path.is_file()
    assert bundle.dashboard_html_path.is_file()

    # Verify GLB is valid and non-empty
    doc, _ = parse_glb_chunks(bundle.glb_path)
    assert len(doc["meshes"]) == 1

    # Verify zero-CDN self-contained HTML dashboard
    html_text = bundle.dashboard_html_path.read_text(encoding="utf-8")
    assert "http://" not in html_text
    assert "https://" not in html_text
    assert html_text.count("data:image/png;base64,") == 7  # 6 views + 1 slice montage
    for item in RUBRIC_ITEMS:
        assert item in html_text

    # Manifest must remain pending human review (NEVER auto-approved!)
    mdata = json.loads(manifest_copy.read_text(encoding="utf-8"))
    assert mdata["approved_gold_count"] == 0
    slot0 = next(s for s in mdata["slots"] if s["slot_id"] == "BP01_ceramic_mug_hollow")
    assert slot0["review_status"] == "mesh_generated_pending_review"
    assert slot0["training_allowed"] is False


def test_approve_and_reject_slot_enforce_neg_bp09_rubric_gate(tmp_path: Path) -> None:
    pack_dir = _make_single_part_pack(tmp_path / "staging" / "BP01")
    manifest_copy = _copy_repo_manifest(tmp_path)
    out_dir = tmp_path / "review_bp01"
    build_review_bundle(
        "BP01_ceramic_mug_hollow",
        pack_dir,
        out_dir,
        manifest_path=manifest_copy,
        target_layers=48,
        lateral_resolution=32,
    )

    # Failing R3 blocks approval (NEG-BP09)
    bad_rubric = dict.fromkeys(RUBRIC_ITEMS, "pass")
    bad_rubric["R3_cavity_and_micro_separation"] = "fail"
    with pytest.raises(ContractValidationError, match="NEG-BP09"):
        approve_slot(
            manifest_copy,
            "BP01_ceramic_mug_hollow",
            reviewer="yanglei",
            rubric=bad_rubric,
            bundle_dir=out_dir,
        )

    # Mandatory R2 cannot be not_applicable
    bad_na = dict.fromkeys(RUBRIC_ITEMS, "pass")
    bad_na["R2_silhouette_and_proportion"] = "not_applicable"
    with pytest.raises(ContractValidationError, match="NEG-BP09"):
        validate_rubric_for_approval(bad_na)

    # Valid approval (R1..R5 pass, R6 not_applicable for ceramic mug)
    ok_rubric = dict.fromkeys(RUBRIC_ITEMS, "pass")
    ok_rubric["R6_hair_and_slot_isolation"] = "not_applicable"
    res = approve_slot(
        manifest_copy,
        "BP01_ceramic_mug_hollow",
        reviewer="yanglei",
        rubric=ok_rubric,
        bundle_dir=out_dir,
        notes="Hollow mug cavity crisp, zero stair-stepping.",
    )
    assert res["review_status"] == "approved"
    assert res["approved_gold_count"] == 1
    assert res["training_allowed"] is False
    assert (out_dir / "human_review.json").is_file()

    mdata = json.loads(manifest_copy.read_text(encoding="utf-8"))
    assert mdata["approved_gold_count"] == 1
    slot0 = next(s for s in mdata["slots"] if s["slot_id"] == "BP01_ceramic_mug_hollow")
    assert slot0["review_status"] == "approved"
    assert slot0["human_review"]["reviewer"] == "yanglei"
    assert slot0["human_review"]["rubric"]["R6_hair_and_slot_isolation"] == "not_applicable"

    # Rejecting returns slot to needs_regen and decrements approved_gold_count
    rej = reject_slot(
        manifest_copy,
        "BP01_ceramic_mug_hollow",
        reviewer="yanglei",
        status="needs_regen",
        notes="Re-generate handle at higher contrast.",
    )
    assert rej["review_status"] == "needs_regen"
    assert rej["approved_gold_count"] == 0


def test_cli_curate_build_approve_reject_and_script_wrapper(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    pack_dir = _make_single_part_pack(tmp_path / "staging" / "BP01")
    manifest_copy = _copy_repo_manifest(tmp_path)
    out_dir = tmp_path / "cli_review"

    rc_build = cli_main(
        [
            "recon",
            "blueprint",
            "curate",
            "build-review",
            "BP01_ceramic_mug_hollow",
            str(pack_dir),
            "-o",
            str(out_dir),
            "--manifest",
            str(manifest_copy),
            "--update-manifest",
            "--layers",
            "48",
            "--grid-res",
            "32",
            "--json",
        ]
    )
    assert rc_build == 0
    build_payload = json.loads(capsys.readouterr().out)
    assert build_payload["status"] == "ok"
    assert Path(build_payload["dashboard_html_path"]).is_file()

    # CLI approve with --pass-all --r6-na
    rc_app = cli_main(
        [
            "recon",
            "blueprint",
            "curate",
            "approve",
            "BP01_ceramic_mug_hollow",
            "--manifest",
            str(manifest_copy),
            "--reviewer",
            "yanglei",
            "--bundle-dir",
            str(out_dir),
            "--pass-all",
            "--r6-na",
            "--notes",
            "CLI approved",
            "--json",
        ]
    )
    assert rc_app == 0
    app_payload = json.loads(capsys.readouterr().out)
    assert app_payload["approved_gold_count"] == 1

    # CLI approve fails with exit 10 if any rubric item is fail
    fail_rubric = json.dumps(
        {**dict.fromkeys(RUBRIC_ITEMS, "pass"), "R1_blueprint_fidelity": "fail"}
    )
    rc_bad = cli_main(
        [
            "recon",
            "blueprint",
            "curate",
            "approve",
            "BP01_ceramic_mug_hollow",
            "--manifest",
            str(manifest_copy),
            "--reviewer",
            "yanglei",
            "--bundle-dir",
            str(out_dir),
            "--rubric-json",
            fail_rubric,
            "--json",
        ]
    )
    assert rc_bad == 10
    err_payload = json.loads(capsys.readouterr().out)
    assert "agent_fix_hint" in err_payload

    # CLI reject via standalone script entry point
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "curate_blueprint_testset.py"
    spec = importlib.util.spec_from_file_location("curate_script", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rc_rej = mod.main(
        [
            "reject",
            "BP01_ceramic_mug_hollow",
            "--manifest",
            str(manifest_copy),
            "--reviewer",
            "yanglei",
            "--status",
            "rejected",
            "--notes",
            "script wrapper test",
            "--json",
        ]
    )
    assert rc_rej == 0
    rej_payload = json.loads(capsys.readouterr().out)
    assert rej_payload["review_status"] == "rejected"
    assert rej_payload["approved_gold_count"] == 0


def test_build_review_bundle_supports_multipart_assembly(tmp_path: Path) -> None:
    asm_dir = tmp_path / "staging" / "BP09_humanoid_modular_assembly"
    _make_single_part_pack(asm_dir / "parts" / "torso", part_id="torso_base")
    _make_single_part_pack(asm_dir / "parts" / "hair", part_id="hair_main")
    # Update hair part manifest to hair_clumps + HairScalp
    hair_mpath = asm_dir / "parts" / "hair" / "part_manifest.v1.json"
    hm = json.loads(hair_mpath.read_text(encoding="utf-8"))
    hm["domain_category"] = "hair_clumps"
    hm["wearable_slot"] = "HairScalp"
    hm["sockets"] = [
        {
            "socket_name": "socket_hair_root",
            "kind": "surface_patch",
            "local_position": [0.0, 0.0, 0.0],
            "local_normal": [0.0, -1.0, 0.0],
            "radius_m": 0.04,
        }
    ]
    hair_mpath.write_text(json.dumps(hm), encoding="utf-8")

    torso_mpath = asm_dir / "parts" / "torso" / "part_manifest.v1.json"
    tm = json.loads(torso_mpath.read_text(encoding="utf-8"))
    tm["domain_category"] = "body_skin"
    tm["wearable_slot"] = "BodySkin"
    tm["sockets"] = [
        {
            "socket_name": "socket_scalp_crown",
            "kind": "surface_patch",
            "local_position": [0.0, 0.12, 0.0],
            "local_normal": [0.0, 1.0, 0.0],
            "radius_m": 0.04,
        }
    ]
    torso_mpath.write_text(json.dumps(tm), encoding="utf-8")

    asm_manifest: dict[str, Any] = {
        "schema_version": "assembly_blueprint.v1",
        "assembly_id": "bp09_mini",
        "training_allowed": False,
        "parts": [
            {
                "part_id": "torso_base",
                "manifest_relpath": "parts/torso/part_manifest.v1.json",
                "wearable_slot": "BodySkin",
                "domain_category": "body_skin",
                "growth_engine": "slice_sdf_512",
            },
            {
                "part_id": "hair_main",
                "manifest_relpath": "parts/hair/part_manifest.v1.json",
                "wearable_slot": "HairScalp",
                "domain_category": "hair_clumps",
                "growth_engine": "slice_sdf_512",
            },
        ],
        "connections": [
            {
                "connector_id": "attach_hair",
                "parent_part_id": "torso_base",
                "parent_socket": "socket_scalp_crown",
                "child_part_id": "hair_main",
                "child_socket": "socket_hair_root",
                "mode": "scalp_surface_attach",
            }
        ],
    }
    (asm_dir / "assembly_blueprint.v1.json").write_text(json.dumps(asm_manifest), encoding="utf-8")

    out_dir = tmp_path / "review_bp09"
    bundle = build_review_bundle(
        "BP09_humanoid_modular_assembly",
        asm_dir,
        out_dir,
        target_layers=24,
        lateral_resolution=18,
    )
    assert bundle.is_assembly is True
    assert bundle.auto_metrics["node_count"] == 2
    assert bundle.auto_metrics["max_hair_penetration_ratio"] == 0.0
    assert bundle.dashboard_md_path.is_file()
    md_text = bundle.dashboard_md_path.read_text(encoding="utf-8")
    assert "MULTI-PART ASSEMBLY" in md_text
    assert "![front](previews/mesh_front.png)" in md_text
    assert "![iso](previews/mesh_iso.png)" in md_text
    assert (out_dir / "previews" / "mesh_front.png").is_file()
    assert (out_dir / "previews" / "slice_montage.png").is_file()
    assert bundle.dashboard_html_path.is_file()
    html_text = bundle.dashboard_html_path.read_text(encoding="utf-8")
    assert "MULTI-PART ASSEMBLY" in html_text
    assert "http://" not in html_text and "https://" not in html_text


def test_preview_rasterizer_zero_pinholes_on_dense_quad_sheet(tmp_path: Path) -> None:
    """Verify interleaved 10-point barycentric rasterizer leaves zero interior background pinholes."""
    from synapse.bench._blueprint_review_html import render_mesh_ortho_preview_png
    from synapse.io.png import decode_png_strict

    # Dense 40x40 triangulated plane facing +Z (triangles span ~4px each on 200x200 canvas)
    n = 40
    xs = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    verts = np.stack([gx.ravel(), gy.ravel(), np.zeros(n * n, dtype=np.float32)], axis=1)
    faces: list[list[int]] = []
    for r in range(n - 1):
        for c in range(n - 1):
            v0 = r * n + c
            faces.append([v0, v0 + 1, v0 + n + 1])
            faces.append([v0, v0 + n + 1, v0 + n])
    png_bytes = render_mesh_ortho_preview_png(
        verts, np.asarray(faces, dtype=np.int32), view="front", size=200
    )
    png_path = tmp_path / "dense_preview.png"
    png_path.write_bytes(png_bytes)
    decoded = decode_png_strict(png_path, enforce_min_resolution=False)
    rgb = decoded.pixels[..., :3]
    # Interior region [40:160, 40:160] should be 100% shaded blue-gray, zero dark bg (24, 26, 32)
    interior = rgb[40:160, 40:160]
    bg_mask = (interior[..., 0] < 40) & (interior[..., 1] < 45) & (interior[..., 2] < 60)
    assert int(np.sum(bg_mask)) == 0, f"Found {int(np.sum(bg_mask))} interior pinhole pixels"
