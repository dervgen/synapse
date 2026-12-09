# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Real end-to-end tests for RFC 0124 live photo-to-model morphing (no hardcoded step plans).

Covers:
1. ``dervgen_serving`` RFC-0124 adapters (``face_landmark_ba``, ``dinov2_embed``, ``arcface_r100``)
   including ``NEG-FT01`` commercial fail-closed enforcement.
2. Real binary ``.glb`` I/O + real ``ReferenceSanitizer`` mesh/photo inspection.
3. Live stdio JSON-RPC ``forgekit-mcp`` execution across 3 distinct multi-angle photo-to-model flows:
   - Glassware ``M1-A``: Bordeaux approximate ``.glb`` + Champagne Flute target photos -> monotonic
     ``profile_warp`` -> real exported ``.glb`` & contact sheet PNG.
   - General 3D Multi-View Prop ``M1-A``/``FFD``: approximate cube ``.glb`` + 4-angle target photos
     (0/35/70/90 deg) -> 3D FFD optimization -> real exported ``.glb``.
   - 3-View Rigged Face Expression ``M1-C``: neutral rigged head ``.glb`` with morph targets +
     3-angle smiling photos -> ``asset_rig_test_pose(blendshape_weights)`` with ``rest_disp === 0 mm``.
4. CLI fail-closed check: ``synapse morph --spec`` without ``--simulate`` returns ``ExitCode 30``
   when ``forgekit-mcp`` is unavailable (never silently falls back to simulated green).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import (
    ArcfaceR100Adapter,
    Dinov2EmbedAdapter,
    FaceLandmarkBaAdapter,
    ServiceWeightsUnavailableError,
)
from dervgen_serving.studio_adapters import CommercialLicenseViolationError
from PIL import Image
from synapse.cli import main_synapse as synapse_cli_main
from synapse.metrics.fgpp_fidelity import silhouette_iou
from synapse.morph.controller import OmniMorphController
from synapse.morph.glb_io import (
    GlbMeshData,
    make_revolve_glass_mesh,
    read_glb,
    write_glb,
)
from synapse.morph.mcp_executor import (
    LiveForgeKitMcpExecutor,
    resolve_forgekit_mcp_command,
)
from synapse.morph.perception import (
    inspect_glb_for_sanitizer,
    inspect_photos_for_sanitizer,
    load_photo_view,
)
from synapse.morph.renderer import build_canonical_camera_pose, render_mesh_view
from synapse.morph.schemas import (
    EXIT_BACKEND_UNAVAILABLE,
    ImageReference,
    MorphTargetSpec,
    TextDeltaConstraint,
)


def _has_live_forgekit_mcp(tmp_path: Path) -> bool:
    try:
        resolve_forgekit_mcp_command(safe_root=tmp_path)
        return True
    except Exception:
        return False


_VIEW_YAW = {
    "front": 0.0,
    "three_quarter": 35.0,
    "side_70": 70.0,
    "profile_90": 90.0,
    "back": 180.0,
}


def _pose_for_view(mesh: GlbMeshData, view_hint: str, *, fill_ratio: float = 0.72) -> Any:
    return build_canonical_camera_pose(
        mesh.positions,
        yaw_deg=_VIEW_YAW.get(view_hint, 0.0),
        pitch_deg=0.0,
        fill_ratio=fill_ratio,
        view_name=view_hint,
    )


def _save_rendered_photo(mesh: GlbMeshData, view_hint: str, out_png: Path, size: int = 160) -> None:
    pose = _pose_for_view(mesh, view_hint)
    frame = render_mesh_view(mesh, pose, width=size, height=size)
    arr = (np.clip(frame.rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(out_png, format="PNG")


def _build_subdivided_box_mesh(
    sx: float = 0.20,
    sy: float = 0.20,
    sz: float = 0.20,
    taper_top_x: float = 1.0,
    taper_top_z: float = 1.0,
    subdiv: int = 4,
) -> GlbMeshData:
    """Build a watertight subdivided box (optionally tapered) for 3D multi-view FFD testing."""
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    vert_map: dict[tuple[int, int, int], int] = {}

    def _get_v(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        if key not in vert_map:
            u = ix / subdiv - 0.5
            v = iy / subdiv - 0.5
            w = iz / subdiv - 0.5
            t = v + 0.5
            rx = 1.0 * (1.0 - t) + taper_top_x * t
            rz = 1.0 * (1.0 - t) + taper_top_z * t
            vert_map[key] = len(verts)
            verts.append((u * sx * rx, v * sy, w * sz * rz))
        return vert_map[key]

    n = subdiv
    # +Z and -Z faces
    for iy in range(n):
        for ix in range(n):
            a, b, c, d = (
                _get_v(ix, iy, n),
                _get_v(ix + 1, iy, n),
                _get_v(ix + 1, iy + 1, n),
                _get_v(ix, iy + 1, n),
            )
            faces.extend([(a, b, c), (a, c, d)])
            a, b, c, d = (
                _get_v(ix + 1, iy, 0),
                _get_v(ix, iy, 0),
                _get_v(ix, iy + 1, 0),
                _get_v(ix + 1, iy + 1, 0),
            )
            faces.extend([(a, b, c), (a, c, d)])
    # +X and -X faces
    for iy in range(n):
        for iz in range(n):
            a, b, c, d = (
                _get_v(n, iy, iz + 1),
                _get_v(n, iy, iz),
                _get_v(n, iy + 1, iz),
                _get_v(n, iy + 1, iz + 1),
            )
            faces.extend([(a, b, c), (a, c, d)])
            a, b, c, d = (
                _get_v(0, iy, iz),
                _get_v(0, iy, iz + 1),
                _get_v(0, iy + 1, iz + 1),
                _get_v(0, iy + 1, iz),
            )
            faces.extend([(a, b, c), (a, c, d)])
    # +Y and -Y faces
    for iz in range(n):
        for ix in range(n):
            a, b, c, d = (
                _get_v(ix, n, iz + 1),
                _get_v(ix + 1, n, iz + 1),
                _get_v(ix + 1, n, iz),
                _get_v(ix, n, iz),
            )
            faces.extend([(a, b, c), (a, c, d)])
            a, b, c, d = (
                _get_v(ix, 0, iz),
                _get_v(ix + 1, 0, iz),
                _get_v(ix + 1, 0, iz + 1),
                _get_v(ix, 0, iz + 1),
            )
            faces.extend([(a, b, c), (a, c, d)])

    return GlbMeshData(
        positions=np.asarray(verts, dtype=np.float32),
        indices=np.asarray(faces, dtype=np.uint32),
        base_color_factor=(0.68, 0.72, 0.76, 1.0),
        roughness_factor=0.35,
    )


def _build_rigged_head_mesh_with_morph_targets() -> GlbMeshData:
    """Build a watertight ovoid head mesh with lower-face expression morph targets (upper face frozen)."""
    lat_n = 16
    lon_n = 24
    verts: list[tuple[float, float, float]] = [(0.0, 0.12, 0.0)]
    for i in range(1, lat_n):
        theta = np.pi * i / lat_n
        y = 0.12 * np.cos(theta)
        r = np.sin(theta)
        for j in range(lon_n):
            phi = 2.0 * np.pi * j / lon_n
            x = 0.085 * r * np.cos(phi)
            z = 0.095 * r * np.sin(phi)
            verts.append((float(x), float(y), float(z)))
    verts.append((0.0, -0.12, 0.0))

    pos = np.asarray(verts, dtype=np.float32)
    faces: list[tuple[int, int, int]] = []
    # Top cap
    for j in range(lon_n):
        j_next = (j + 1) % lon_n
        faces.append((0, 1 + j, 1 + j_next))
    # Middle bands
    for i in range(lat_n - 2):
        row0 = 1 + i * lon_n
        row1 = 1 + (i + 1) * lon_n
        for j in range(lon_n):
            j_next = (j + 1) % lon_n
            faces.append((row0 + j, row1 + j, row1 + j_next))
            faces.append((row0 + j, row1 + j_next, row0 + j_next))
    # Bottom cap
    south = len(verts) - 1
    last_row = 1 + (lat_n - 2) * lon_n
    for j in range(lon_n):
        j_next = (j + 1) % lon_n
        faces.append((last_row + j, south, last_row + j_next))

    # Build morph targets affecting ONLY lower face (y < -0.01) so upper face has strictly 0.0 delta
    smile_l = np.zeros_like(pos)
    smile_r = np.zeros_like(pos)
    jaw_open = np.zeros_like(pos)
    for idx, (vx, vy, vz) in enumerate(pos):
        if vy < -0.01 and vz > 0.0:
            w_lower = float(np.clip((-vy - 0.01) / 0.11, 0.0, 1.0))
            if vx >= 0.0:
                smile_l[idx] = [0.018 * w_lower, 0.012 * w_lower, 0.010 * w_lower]
            if vx <= 0.0:
                smile_r[idx] = [-0.018 * w_lower, 0.012 * w_lower, 0.010 * w_lower]
            jaw_open[idx] = [0.0, -0.025 * w_lower, 0.006 * w_lower]

    return GlbMeshData(
        positions=pos,
        indices=np.asarray(faces, dtype=np.uint32),
        base_color_factor=(0.82, 0.68, 0.60, 1.0),
        roughness_factor=0.45,
        morph_targets={
            "mouthSmileLeft": smile_l,
            "mouthSmileRight": smile_r,
            "jawOpen": jaw_open,
        },
    )


def test_serving_adapters_face_landmark_dinov2_arcface() -> None:
    """Verify RFC-0124 Foundary serving adapters & NEG-FT01 commercial gate."""
    fl_adapter = FaceLandmarkBaAdapter(allow_mock=True)
    fl_res = fl_adapter.infer({"image_uri": "front.png"}, {"view_hint": "front"})
    assert fl_res["license_id"] == "Apache-2.0"
    assert fl_res["commercial_allowed"] is True
    assert len(fl_res["landmarks_478"]) == 68

    # Without allow_mock and without CAS weights, must fail closed
    fl_strict = FaceLandmarkBaAdapter(allow_mock=False)
    with pytest.raises(ServiceWeightsUnavailableError):
        fl_strict.infer({"image_uri": "front.png"}, {})

    dino = Dinov2EmbedAdapter(allow_mock=True)
    d_res = dino.infer({"image_uri": "a.png"}, {})
    assert len(d_res["embedding_768"]) == 768
    assert pytest.approx(float(np.linalg.norm(d_res["embedding_768"])), rel=1e-3) == 1.0

    arc = ArcfaceR100Adapter(allow_mock=True)
    with pytest.raises(CommercialLicenseViolationError, match="NEG-FT01"):
        arc.infer({"image_uri": "face.png"}, {"commercial_only": True})

    a_res = arc.infer({"image_uri": "face.png"}, {"commercial_only": False})
    assert len(a_res["embedding_512"]) == 512
    assert a_res["commercial_allowed"] is False


def _build_glass_from_knots(
    height_m: float,
    profile_radii_m: list[tuple[float, float]],
    wall_thickness_mm: float = 2.4,
) -> GlbMeshData:
    ys_k = np.asarray([p[0] for p in profile_radii_m], dtype=np.float64)
    rs_k = np.asarray([p[1] / height_m for p in profile_radii_m], dtype=np.float64)
    y_grid = np.linspace(0.0, 1.0, 24, dtype=np.float64)
    r_grid = np.interp(y_grid, ys_k, rs_k)
    return make_revolve_glass_mesh(
        y_grid,
        r_grid,
        height_m=height_m,
        wall_thickness_mm=wall_thickness_mm,
        radial_segments=24,
    )


def test_glb_io_and_real_sanitizer_inspection(tmp_path: Path) -> None:
    """Verify binary .glb write/read and real file-backed ReferenceSanitizer signals."""
    glass = _build_glass_from_knots(
        height_m=0.22,
        profile_radii_m=[
            (0.00, 0.036),
            (0.05, 0.036),
            (0.08, 0.007),
            (0.42, 0.007),
            (0.55, 0.044),
            (0.75, 0.047),
            (1.00, 0.038),
        ],
        wall_thickness_mm=2.4,
    )
    glb_path = tmp_path / "bordeaux.glb"
    write_glb(glb_path, glass)
    reloaded = read_glb(glb_path)
    assert reloaded.positions.shape == glass.positions.shape
    assert reloaded.indices.shape == glass.indices.shape

    mesh_sig = inspect_glb_for_sanitizer(glb_path)
    assert mesh_sig.is_manifold is True
    assert mesh_sig.has_inner_wall is True
    assert mesh_sig.min_dual_wall_clearance_mm >= 1.2

    png_path = tmp_path / "glass_front.png"
    _save_rendered_photo(glass, "front", png_path)
    view = load_photo_view(
        ImageReference(image_uri=str(png_path), view_hint="front", provenance="real_photo")
    )
    assert int(np.sum(view.foreground_mask)) > 100
    assert len(view.contour_xy) >= 12
    img_sigs = inspect_photos_for_sanitizer([view])
    assert str(png_path) in img_sigs
    assert img_sigs[str(png_path)].image_uri == str(png_path)


def test_live_mcp_e2e_glassware_bordeaux_to_champagne_flute(tmp_path: Path) -> None:
    """Real end-to-end M1-A glassware morph: Bordeaux .glb + Flute photos -> live forgekit-mcp."""
    if not _has_live_forgekit_mcp(tmp_path):
        pytest.skip("forgekit-mcp dist/cli.js not built in this environment")

    bordeaux = _build_glass_from_knots(
        height_m=0.22,
        profile_radii_m=[
            (0.00, 0.038),
            (0.05, 0.038),
            (0.08, 0.008),
            (0.40, 0.008),
            (0.55, 0.046),
            (0.75, 0.048),
            (1.00, 0.038),
        ],
        wall_thickness_mm=2.6,
    )
    flute_target = _build_glass_from_knots(
        height_m=0.22,
        profile_radii_m=[
            (0.00, 0.034),
            (0.05, 0.034),
            (0.08, 0.0065),
            (0.42, 0.0065),
            (0.55, 0.025),
            (0.78, 0.028),
            (1.00, 0.024),
        ],
        wall_thickness_mm=2.4,
    )

    base_glb = tmp_path / "bordeaux_base.glb"
    write_glb(base_glb, bordeaux)

    # Render target photos ONLY (pipeline never sees flute_target mesh!)
    photo_front = tmp_path / "flute_front.png"
    photo_3q = tmp_path / "flute_3q.png"
    _save_rendered_photo(flute_target, "front", photo_front)
    _save_rendered_photo(flute_target, "three_quarter", photo_3q)

    # Measure real BEFORE IoU between approximate Bordeaux mesh and Flute target photo
    pose_front = _pose_for_view(bordeaux, "front")
    before_frame = render_mesh_view(bordeaux, pose_front, width=160, height=160)
    target_view = load_photo_view(
        ImageReference(image_uri=str(photo_front), view_hint="front"), target_size=160
    )
    before_iou = float(silhouette_iou(before_frame.silhouette, target_view.foreground_mask))

    out_glb = tmp_path / "morphed_flute.glb"
    out_sheet = tmp_path / "flute_comparison.png"

    spec = MorphTargetSpec(
        task_id="live_glassware_flute",
        category="axisymmetric_prop",
        base_asset_uri=str(base_glb),
        image_refs=(
            ImageReference(image_uri=str(photo_front), view_hint="front", provenance="real_photo"),
            ImageReference(
                image_uri=str(photo_3q), view_hint="three_quarter", provenance="real_photo"
            ),
        ),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Morph Bordeaux wine glass into slender Champagne flute",
            intent_layer="rest_shape",
        ),
    )

    executor = LiveForgeKitMcpExecutor(
        spec_base_dir=tmp_path,
        output_glb_path=out_glb,
        output_contact_sheet_path=out_sheet,
        work_dir=tmp_path / "work",
    )
    try:
        mesh_sig = {str(base_glb): inspect_glb_for_sanitizer(base_glb)}
        img_sig = inspect_photos_for_sanitizer(
            [load_photo_view(iref, base_dir=tmp_path, target_size=160) for iref in spec.image_refs]
        )
        ctrl = OmniMorphController(executor=executor, max_iterations=4, allow_preview_tier2=True)
        res = ctrl.run(spec, mesh_signals=mesh_sig, image_signals=img_sig)
    finally:
        executor.close()

    assert res.final_route == "M1-A"
    assert executor.last_renderer_backend == "cpu_preview_rasterizer"
    assert res.final_diff_report is not None
    after_iou = res.final_diff_report.silhouette_iou
    assert after_iou > before_iou + 0.10, (
        f"Expected real IoU gain: before={before_iou}, after={after_iou}"
    )
    assert after_iou >= 0.90
    assert out_sheet.is_file() and out_sheet.stat().st_size > 1024
    assert executor.last_exported_glb is not None and executor.last_exported_glb.is_file()
    exported_sig = inspect_glb_for_sanitizer(executor.last_exported_glb)
    assert exported_sig.is_manifold is True
    assert exported_sig.min_dual_wall_clearance_mm >= 1.2


def test_live_mcp_e2e_general_3d_multiview_prop_ffd(tmp_path: Path) -> None:
    """Real end-to-end multi-view 3D prop morph via live forgekit-mcp FFD across 4 camera angles."""
    if not _has_live_forgekit_mcp(tmp_path):
        pytest.skip("forgekit-mcp dist/cli.js not built in this environment")

    approx_prop = _build_subdivided_box_mesh(
        sx=0.20, sy=0.20, sz=0.20, taper_top_x=1.0, taper_top_z=1.0
    )
    target_prop = _build_subdivided_box_mesh(
        sx=0.26, sy=0.30, sz=0.14, taper_top_x=0.68, taper_top_z=0.75
    )

    base_glb = tmp_path / "approx_prop.glb"
    write_glb(base_glb, approx_prop)

    view_hints = ("front", "three_quarter", "side_70", "profile_90")
    image_refs: list[ImageReference] = []
    before_ious: list[float] = []
    for vh in view_hints:
        png = tmp_path / f"target_{vh}.png"
        # Render target prop from canonical camera framed around approximate prop bounds
        pose = _pose_for_view(approx_prop, vh, fill_ratio=0.58)
        frame_t = render_mesh_view(target_prop, pose, width=160, height=160)
        Image.fromarray((np.clip(frame_t.rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(png)
        frame_b = render_mesh_view(approx_prop, pose, width=160, height=160)
        before_ious.append(float(silhouette_iou(frame_b.silhouette, frame_t.silhouette)))
        image_refs.append(ImageReference(image_uri=str(png), view_hint=vh, provenance="real_photo"))

    mean_before_iou = float(np.mean(before_ious))
    out_glb = tmp_path / "morphed_prop.glb"
    out_sheet = tmp_path / "prop_comparison.png"

    spec = MorphTargetSpec(
        task_id="live_multiview_prop_ffd",
        category="rigid_prop",
        base_asset_uri=str(base_glb),
        image_refs=tuple(image_refs),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Morph approximate cube into taller tapered asymmetric prop from 4 photos",
            intent_layer="rest_shape",
        ),
    )

    executor = LiveForgeKitMcpExecutor(
        spec_base_dir=tmp_path,
        output_glb_path=out_glb,
        output_contact_sheet_path=out_sheet,
        work_dir=tmp_path / "work_prop",
        render_size=128,
    )
    try:
        ctrl = OmniMorphController(executor=executor, max_iterations=3, allow_preview_tier2=True)
        res = ctrl.run(spec, mesh_signals={str(base_glb): inspect_glb_for_sanitizer(base_glb)})
    finally:
        executor.close()

    assert executor.last_renderer_backend == "cpu_preview_rasterizer"
    assert res.final_diff_report is not None
    after_iou = res.final_diff_report.silhouette_iou
    assert after_iou > mean_before_iou + 0.12, (
        f"Expected multi-view FFD gain: before={mean_before_iou}, after={after_iou}"
    )
    assert after_iou >= 0.88
    assert out_sheet.is_file() and out_sheet.stat().st_size > 1024
    assert executor.last_exported_glb is not None and executor.last_exported_glb.is_file()


def test_live_mcp_e2e_face_3view_expression_nondestructive(tmp_path: Path) -> None:
    """Real end-to-end 3-view M1-C facial expression morph via live forgekit-mcp asset_rig_test_pose."""
    if not _has_live_forgekit_mcp(tmp_path):
        pytest.skip("forgekit-mcp dist/cli.js not built in this environment")

    neutral_head = _build_rigged_head_mesh_with_morph_targets()
    base_glb = tmp_path / "neutral_head.glb"
    write_glb(base_glb, neutral_head)

    # Create target smiling mesh for rendering target 3-view photos ONLY
    gt_weights = {"mouthSmileLeft": 0.65, "mouthSmileRight": 0.65, "jawOpen": 0.25}
    posed_pos = neutral_head.positions.copy()
    for name, w in gt_weights.items():
        posed_pos = posed_pos + np.float32(w) * neutral_head.morph_targets[name]
    smiling_head = GlbMeshData(
        positions=posed_pos,
        indices=neutral_head.indices,
        base_color_factor=neutral_head.base_color_factor,
        roughness_factor=neutral_head.roughness_factor,
    )

    image_refs: list[ImageReference] = []
    for vh in ("front", "three_quarter", "side_70"):
        png = tmp_path / f"smile_{vh}.png"
        pose = _pose_for_view(neutral_head, vh)
        frame = render_mesh_view(smiling_head, pose, width=160, height=160)
        Image.fromarray((np.clip(frame.rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(png)
        image_refs.append(ImageReference(image_uri=str(png), view_hint=vh, provenance="real_photo"))

    out_glb = tmp_path / "posed_head.glb"
    spec = MorphTargetSpec(
        task_id="live_face_3view_smile",
        category="character_face",
        base_asset_uri=str(base_glb),
        image_refs=tuple(image_refs),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Keep eyes, brows, and identity frozen; only apply subtle smile expression",
            intent_layer="pose_expr",
            frozen_regions=("eyes_brows", "nose_bridge"),
            target_regions=("mouth_lips", "jaw"),
        ),
    )

    executor = LiveForgeKitMcpExecutor(
        spec_base_dir=tmp_path,
        output_glb_path=out_glb,
        work_dir=tmp_path / "work_face",
        render_size=128,
    )
    try:
        ctrl = OmniMorphController(executor=executor, max_iterations=2, allow_preview_tier2=True)
        res = ctrl.run(spec, mesh_signals={str(base_glb): inspect_glb_for_sanitizer(base_glb)})
    finally:
        executor.close()

    assert res.final_route == "M1-C"
    assert res.exit_code == 0
    assert executor.last_renderer_backend == "cpu_preview_rasterizer"
    assert res.final_diff_report is not None
    assert res.final_diff_report.frozen_vertex_max_disp_mm == 0.0
    assert executor.last_exported_glb is not None
    exported = read_glb(executor.last_exported_glb)
    # Verify rest mesh vertices were NOT mutated (NEG-124-06)
    max_rest_disp_mm = (
        float(np.max(np.linalg.norm(exported.positions - neutral_head.positions, axis=1))) * 1000.0
    )
    assert max_rest_disp_mm < 1e-3
    # Verify blendshape weights recovered positive expression activation
    assert sum(executor.last_blendshape_weights.values()) > 0.2


def test_cli_live_mode_fails_closed_without_forgekit_mcp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CLI without --simulate must fail closed with ExitCode 30 when forgekit-mcp is unavailable."""
    monkeypatch.delenv("FORGEKIT_MCP_CLI", raising=False)
    box = _build_subdivided_box_mesh()
    base_glb = tmp_path / "box.glb"
    write_glb(base_glb, box)
    photo = tmp_path / "front.png"
    _save_rendered_photo(box, "front", photo)

    spec_file = tmp_path / "real_spec.json"
    spec_data: dict[str, Any] = {
        "task_id": "cli_fail_closed_check",
        "category": "rigid_prop",
        "base_asset_uri": str(base_glb),
        "image_refs": [{"image_uri": str(photo), "view_hint": "front", "provenance": "real_photo"}],
    }
    spec_file.write_text(json.dumps(spec_data), encoding="utf-8")

    out_report = tmp_path / "report.json"
    rc = synapse_cli_main(
        [
            "morph",
            "--spec",
            str(spec_file),
            "--forgekit-mcp-cmd",
            "/nonexistent/path/to/forgekit-mcp",
            "--out",
            str(out_report),
            "--json",
        ]
    )
    assert rc == EXIT_BACKEND_UNAVAILABLE
    rep = json.loads(out_report.read_text(encoding="utf-8"))
    assert rep["exit_code"] == EXIT_BACKEND_UNAVAILABLE
    assert os.path.isfile(out_report)


def test_live_mcp_honest_neg124_02_rejects_cpu_preview_by_default(tmp_path: Path) -> None:
    """Production default (allow_preview_tier2=False) must reject cpu_preview_rasterizer (NEG-124-02)."""
    if not _has_live_forgekit_mcp(tmp_path):
        pytest.skip("forgekit-mcp dist/cli.js not built in this environment")

    neutral_head = _build_rigged_head_mesh_with_morph_targets()
    base_glb = tmp_path / "neutral_head_strict.glb"
    write_glb(base_glb, neutral_head)
    photo = tmp_path / "front_strict.png"
    _save_rendered_photo(neutral_head, "front", photo)

    spec = MorphTargetSpec(
        task_id="live_strict_neg124_02",
        category="character_face",
        base_asset_uri=str(base_glb),
        image_refs=(
            ImageReference(image_uri=str(photo), view_hint="front", provenance="real_photo"),
        ),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Strict Tier-2 honesty test",
            intent_layer="pose_expr",
        ),
    )
    executor = LiveForgeKitMcpExecutor(
        spec_base_dir=tmp_path,
        work_dir=tmp_path / "work_strict",
        render_size=96,
    )
    try:
        ctrl = OmniMorphController(executor=executor, max_iterations=1, allow_preview_tier2=False)
        res = ctrl.run(spec, mesh_signals={str(base_glb): inspect_glb_for_sanitizer(base_glb)})
    finally:
        executor.close()

    assert executor.last_renderer_backend == "cpu_preview_rasterizer"
    assert res.exit_code != 0
    assert res.final_gate_report is not None
    assert "NEG-124-02" in res.final_gate_report.negative_redline_hits


def test_live_mcp_e2e_m1b_arap_landmark_with_frozen_mask(tmp_path: Path) -> None:
    """Real M1-B ARAP landmark route via live forgekit-mcp with frozen_vertex_mask=0.0mm."""
    if not _has_live_forgekit_mcp(tmp_path):
        pytest.skip("forgekit-mcp dist/cli.js not built in this environment")

    approx = _build_subdivided_box_mesh(sx=0.18, sy=0.20, sz=0.18, taper_top_x=1.0, taper_top_z=1.0)
    target = _build_subdivided_box_mesh(
        sx=0.22, sy=0.24, sz=0.18, taper_top_x=0.80, taper_top_z=0.90
    )
    base_glb = tmp_path / "hand_base.glb"
    write_glb(base_glb, approx)

    image_refs: list[ImageReference] = []
    for vh in ("front", "three_quarter"):
        png = tmp_path / f"m1b_{vh}.png"
        pose = _pose_for_view(approx, vh, fill_ratio=0.62)
        frame = render_mesh_view(target, pose, width=128, height=128)
        Image.fromarray((np.clip(frame.rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).save(png)
        image_refs.append(ImageReference(image_uri=str(png), view_hint=vh, provenance="real_photo"))

    spec = MorphTargetSpec(
        task_id="live_m1b_arap",
        category="character_hand",
        base_asset_uri=str(base_glb),
        image_refs=tuple(image_refs),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Morph upper portion via ARAP while freezing base wrist region",
            intent_layer="rest_shape",
            frozen_regions=("wrist_base",),
            target_regions=("fingers_upper",),
        ),
    )
    executor = LiveForgeKitMcpExecutor(
        spec_base_dir=tmp_path,
        work_dir=tmp_path / "work_m1b",
        render_size=96,
    )
    try:
        ctrl = OmniMorphController(executor=executor, max_iterations=1, allow_preview_tier2=True)
        res = ctrl.run(spec, mesh_signals={str(base_glb): inspect_glb_for_sanitizer(base_glb)})
    finally:
        executor.close()

    assert res.final_route == "M1-B"
    assert res.final_diff_report is not None
    assert res.final_diff_report.frozen_vertex_max_disp_mm == 0.0
    assert executor.last_exported_glb is not None and executor.last_exported_glb.is_file()


def test_live_mcp_e2e_m1d_curve_groom_open_surface(tmp_path: Path) -> None:
    """Real M1-D curve_groom route via live forgekit-mcp with open-surface exemption (NEG-124-09)."""
    if not _has_live_forgekit_mcp(tmp_path):
        pytest.skip("forgekit-mcp dist/cli.js not built in this environment")

    head = _build_rigged_head_mesh_with_morph_targets()
    base_glb = tmp_path / "hair_cap.glb"
    write_glb(base_glb, head)
    photo = tmp_path / "hair_front.png"
    _save_rendered_photo(head, "front", photo, size=128)

    spec = MorphTargetSpec(
        task_id="live_m1d_groom",
        category="character_hair",
        base_asset_uri=str(base_glb),
        image_refs=(
            ImageReference(image_uri=str(photo), view_hint="front", provenance="real_photo"),
        ),
        text_constraint=TextDeltaConstraint(
            raw_prompt="Comb hair strands smoothly around head SDF clearance",
            intent_layer="rest_shape",
        ),
    )
    executor = LiveForgeKitMcpExecutor(
        spec_base_dir=tmp_path,
        work_dir=tmp_path / "work_m1d",
        render_size=96,
    )
    try:
        ctrl = OmniMorphController(executor=executor, max_iterations=1, allow_preview_tier2=True)
        res = ctrl.run(spec, mesh_signals={str(base_glb): inspect_glb_for_sanitizer(base_glb)})
    finally:
        executor.close()

    assert res.final_route == "M1-D"
    assert res.final_gate_report is not None
    assert res.final_gate_report.tier0_passed is True
    assert "NEG-124-09" not in res.final_gate_report.negative_redline_hits


def test_live_mcp_e2e_m2_geometry_script_sandbox(tmp_path: Path) -> None:
    """Real M2 QuickJS-NG sandbox script execution via live forgekit-mcp."""
    if not _has_live_forgekit_mcp(tmp_path):
        pytest.skip("forgekit-mcp dist/cli.js not built in this environment")

    glass = _build_glass_from_knots(
        height_m=0.22,
        profile_radii_m=[(0.0, 0.036), (0.5, 0.012), (1.0, 0.032)],
        wall_thickness_mm=2.4,
    )
    base_glb = tmp_path / "m2_base.glb"
    write_glb(base_glb, glass)
    photo = tmp_path / "m2_front.png"
    _save_rendered_photo(glass, "front", photo, size=128)

    spec = MorphTargetSpec(
        task_id="live_m2_script",
        category="axisymmetric_prop",
        base_asset_uri=str(base_glb),
        image_refs=(
            ImageReference(image_uri=str(photo), view_hint="front", provenance="real_photo"),
        ),
    )
    from synapse.morph.controller import DualLevelFreezeContract
    from synapse.morph.sanitizer import ReferenceSanitizer, compile_dual_level_freeze

    sanitizer = ReferenceSanitizer()
    pack = sanitizer.sanitize(
        spec, mesh_signals={str(base_glb): inspect_glb_for_sanitizer(base_glb)}
    )
    freeze_spec = compile_dual_level_freeze(spec.text_constraint, category=spec.category)
    freeze = DualLevelFreezeContract(
        group_label="m2_test",
        path_locks=freeze_spec.frozen_scope_paths,
        vertex_mask_locks={},
    )

    executor = LiveForgeKitMcpExecutor(
        spec_base_dir=tmp_path,
        work_dir=tmp_path / "work_m2",
        render_size=96,
    )
    try:
        tx_id = executor.tx_open_group("m2_test", freeze)
        outcome = executor.execute_route_step(
            tx_group_id=tx_id,
            route_id="M2",
            iteration=1,
            pack=pack,
            spec=spec,
            freeze_contract=freeze,
            prev_hotspots=(),
        )
        executor.tx_commit_group(tx_id, freeze, outcome)
    finally:
        executor.close()

    assert outcome.route_id == "M2"
    assert (
        "forge_run_geometry_script" in outcome.tools_invoked
        or "forge_call_profile_tool" in outcome.tools_invoked
    )
    assert executor.last_exported_glb is not None and executor.last_exported_glb.is_file()


def test_live_http_api_v1_morph_run_loopback_e2e(tmp_path: Path) -> None:
    """Real loopback HTTP server test for GET /api/v1/morph/health & POST /api/v1/morph/run."""
    if not _has_live_forgekit_mcp(tmp_path):
        pytest.skip("forgekit-mcp dist/cli.js not built in this environment")

    import threading
    import urllib.request

    from dervgen_serving.server import create_http_server

    # Build a rigged head + smiling photo with distinct PBR tint to test HTTP E2E + measured_metrics
    head = _build_rigged_head_mesh_with_morph_targets()
    base_glb = tmp_path / "http_head.glb"
    write_glb(base_glb, head)
    posed_pos = head.positions + np.float32(0.5) * head.morph_targets["mouthSmileLeft"]
    smiling = GlbMeshData(
        positions=posed_pos,
        indices=head.indices,
        base_color_factor=head.base_color_factor,
        roughness_factor=head.roughness_factor,
    )
    photo = tmp_path / "http_smile_front.png"
    _save_rendered_photo(smiling, "front", photo, size=128)

    server = create_http_server("127.0.0.1", 0, allow_mock=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. GET /api/v1/morph/health
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/v1/morph/health", timeout=10
        ) as r:
            assert r.status == 200
            health = json.loads(r.read().decode("utf-8"))
            assert health["forgekit_mcp_ready"] is True
            assert health["endpoint"] == "/api/v1/morph/run"

        # 2. POST /api/v1/morph/run (unified asset-forge + grand-studio payload)
        out_glb = tmp_path / "http_out.glb"
        req_body = json.dumps(
            {
                "task_id": "http_live_e2e_face",
                "profile": "character_face",
                "base_asset_uri": str(base_glb),
                "image_refs": [
                    {"image_uri": str(photo), "view_hint": "front", "provenance": "real_photo"}
                ],
                "prompt": "Apply subtle smile while freezing rest mesh",
                "intent_layer": "pose_expr",
                "output_glb": str(out_glb),
                "allow_preview_tier2": True,
                "max_iterations": 2,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/v1/morph/run",
            data=req_body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["exit_code"] == 0
            assert data["final_route"] == "M1-C"
            assert data["renderer_backend"] == "cpu_preview_rasterizer"
            assert data["is_preview_render"] is True
            assert data["final_diff_report"] is not None
            assert data["measured_metrics"]["caseId"] == "http_live_e2e_face"
            assert data["measured_metrics"]["isPreviewRender"] is True
            assert data["measured_metrics"]["netNewMcpTools"] == 0
            assert out_glb.is_file() and out_glb.stat().st_size > 100
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
