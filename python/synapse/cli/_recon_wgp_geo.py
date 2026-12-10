# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI subcommands for WGP-Geo v1.0 deterministic modeling & inverse decomposition (SYN-RFC-0078)."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np

from synapse.cli.common import (
    AssetNotFoundError,
    ContractValidationError,
    ExitCode,
    Path,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
)


def register_wgp_geo_subparser(
    recon_sub: argparse._SubParsersAction,  # type: ignore[type-arg]
    parents: list[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    """Register ``synapse recon wgp-geo {compile,verify,snap-contour,decompose}``."""
    wg_parser = recon_sub.add_parser(
        "wgp-geo",
        help="Deterministic WGP-Geo v1.0 3D compilation, verification, contour snapping & inverse decomposition",
        parents=parents,
    )
    wg_sub = wg_parser.add_subparsers(dest="wgp_geo_command")

    p_verify = wg_sub.add_parser(
        "verify",
        help="Run static formal verification (NEG-WG01..04) on a WGP-Geo .wgp/.json blueprint",
        parents=parents,
    )
    p_verify.add_argument("blueprint_path", help="Path to WGP-Geo .wgp DSL or .json blueprint")
    p_verify.add_argument(
        "--param",
        action="append",
        default=[],
        help="Parameter override in name=value form (repeatable)",
    )

    p_compile = wg_sub.add_parser(
        "compile",
        help="Deterministically compile a WGP-Geo .wgp/.json blueprint into multi-part 3D GLB",
        parents=parents,
    )
    p_compile.add_argument("blueprint_path", help="Path to WGP-Geo .wgp DSL or .json blueprint")
    p_compile.add_argument(
        "--param",
        action="append",
        default=[],
        help="Parameter override in name=value form (repeatable)",
    )
    p_compile.add_argument(
        "--output", "-o", default=None, help="Output directory for compiled .glb and summary JSON"
    )
    p_compile.add_argument(
        "--strict-determinism",
        action="store_true",
        default=False,
        help="Run double-compile NEG-WG05 zero-drift verification",
    )

    p_snap = wg_sub.add_parser(
        "snap-contour",
        help="Snap a 2D orthographic silhouette mask (.npy/.png) into a Revolve/Extrude/QuadLoft op",
        parents=parents,
    )
    p_snap.add_argument(
        "--mask", required=True, help="Path to primary boolean/grayscale .npy/.png mask"
    )
    p_snap.add_argument("--side-mask", default=None, help="Optional side-view .npy/.png mask")
    p_snap.add_argument("--top-mask", default=None, help="Optional top-view .npy/.png mask")
    p_snap.add_argument(
        "--mode",
        choices=["revolve", "extrude", "quad_loft"],
        default="revolve",
        help="Target WGP-Geo operator family (default: revolve)",
    )
    p_snap.add_argument(
        "--bbox",
        default="0.10,0.10,0.10",
        help="Physical metric bbox dx,dy,dz in meters (default: 0.10,0.10,0.10)",
    )

    p_dec = wg_sub.add_parser(
        "decompose",
        help="Decompose orthographic silhouette masks directory (.npy/.png) into a compiled WGP-Geo blueprint",
        parents=parents,
    )
    p_dec.add_argument(
        "--views-dir",
        required=True,
        help="Directory containing ortho masks (front/right/top .npy or .png)",
    )
    p_dec.add_argument("--blueprint-id", default="decomposed_asset", help="Output blueprint_id")
    p_dec.add_argument("--category", default="prop.generic", help="Semantic category string")
    p_dec.add_argument(
        "--bbox", default="0.12,0.12,0.12", help="Physical metric bbox dx,dy,dz in meters"
    )
    p_dec.add_argument(
        "--max-rounds", type=int, default=3, help="Closed-loop refinement rounds (default: 3)"
    )
    p_dec.add_argument(
        "--output", "-o", default=None, help="Optional output directory for .wgp/.json/.glb"
    )

    return cast(argparse.ArgumentParser, wg_parser)


def _parse_param_overrides(raw_items: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in raw_items:
        if "=" not in item:
            raise ContractValidationError(
                f"Invalid --param format {item!r}; expected name=value.",
                agent_fix_hint="Pass --param r_scale=1.05.",
            )
        k, _, v = item.partition("=")
        try:
            out[k.strip()] = float(v.strip())
        except ValueError as exc:
            raise ContractValidationError(
                f"Non-numeric --param value in {item!r}.",
                agent_fix_hint="Provide a finite float value after '='.",
            ) from exc
    return out


def _parse_bbox_csv(raw: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != 3:
        raise ContractValidationError(
            f"Invalid --bbox {raw!r}; expected 3 comma-separated meter floats.",
            agent_fix_hint="Pass --bbox 0.12,0.10,0.12.",
        )
    vals = tuple(float(x) for x in parts)
    return (vals[0], vals[1], vals[2])


def _fill_wireframe_exterior(ink_mask: np.ndarray) -> np.ndarray:
    """Convert a closed-contour black-on-white wireframe mask into a filled 2D silhouette.

    Uses 2 passes of 3x3 closing + 1px dilation + 4-connected exterior flood-fill from image
    borders so thin 1px wireframe contour gaps never leak into the object interior.
    """
    from collections import deque

    from synapse.recon.blueprint._vision import _binary_morph_close_3x3

    closed = _binary_morph_close_3x3(_binary_morph_close_3x3(ink_mask))
    h, w = closed.shape
    dil = closed.copy()
    if h >= 3 and w >= 3:
        dil[1:-1, 1:-1] = (
            closed[:-2, :-2]
            | closed[:-2, 1:-1]
            | closed[:-2, 2:]
            | closed[1:-1, :-2]
            | closed[1:-1, 1:-1]
            | closed[1:-1, 2:]
            | closed[2:, :-2]
            | closed[2:, 1:-1]
            | closed[2:, 2:]
        )
    bg = ~dil
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    for x in range(w):
        if bg[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if bg[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if bg[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and bg[ny, nx] and not visited[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    filled = ~visited
    return filled


def _load_mask_array(path: Path) -> np.ndarray:
    if not path.is_file():
        raise AssetNotFoundError(
            f"Mask file not found: {path}",
            agent_fix_hint="Provide an existing .npy or .png orthographic mask path.",
        )
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        return np.asarray(arr > 0, dtype=bool)
    from synapse.io.png import decode_png_strict
    from synapse.recon.blueprint._vision import detect_and_crop_calibration_frame
    from synapse.recon.blueprint.schema import CalibrationFrameSpec

    rgb = decode_png_strict(path, enforce_min_resolution=False).pixels
    if rgb.ndim == 3 and rgb.shape[2] >= 3:
        rgb3 = rgb[..., :3]
        cropped, _ = detect_and_crop_calibration_frame(rgb3, CalibrationFrameSpec(present=True))
        gray = np.mean(cropped.astype(np.float64), axis=-1)
    else:
        gray = rgb.astype(np.float64)

    border_mean = float(np.mean(np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])))
    is_dark_on_light = border_mean > 128.0

    # Downsample large 2K/4K blueprint sheets to <= 256px using block-min (dark-on-light) or
    # block-max (light-on-dark) pooling so 1px wireframe contour strokes are never dropped.
    max_dim = max(gray.shape[0], gray.shape[1])
    if max_dim > 256:
        step = max(1, math.ceil(max_dim / 256.0))
        h_trim = (gray.shape[0] // step) * step
        w_trim = (gray.shape[1] // step) * step
        if h_trim > 0 and w_trim > 0:
            blocks = gray[:h_trim, :w_trim].reshape(h_trim // step, step, w_trim // step, step)
            gray = blocks.min(axis=(1, 3)) if is_dark_on_light else blocks.max(axis=(1, 3))

    if is_dark_on_light:
        ink = np.asarray(gray < 175.0, dtype=bool)
        if not np.any(ink):
            return ink
        # Wireframe drawings have sparse ink inside their bbox -> flood-fill closed exterior
        ys, xs = np.nonzero(ink)
        bbox_area = max(
            1, (int(np.max(ys)) - int(np.min(ys)) + 1) * (int(np.max(xs)) - int(np.min(xs)) + 1)
        )
        ink_fill_ratio = float(np.sum(ink)) / float(bbox_area)
        if ink_fill_ratio < 0.55:
            return _fill_wireframe_exterior(ink)
        return ink
    return np.asarray(gray > 128.0, dtype=bool)


def _load_blueprint_file(path: Path) -> Any:
    from synapse.recon.wgp_geo import parse_wgp_geo_dsl

    if not path.is_file():
        raise AssetNotFoundError(
            f"WGP-Geo blueprint file not found: {path}",
            agent_fix_hint="Provide an existing .wgp or .json WGP-Geo blueprint path.",
        )
    return parse_wgp_geo_dsl(path.read_text(encoding="utf-8"))


def _cmd_wgp_geo_verify(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.wgp_geo import verify_wgp_geo_blueprint

    bp_path = Path(str(args.blueprint_path))
    bp = _load_blueprint_file(bp_path)
    overrides = _parse_param_overrides(list(getattr(args, "param", [])))
    resolved = verify_wgp_geo_blueprint(bp, param_overrides=overrides)
    return {
        "status": "ok",
        "valid": True,
        "blueprint_id": bp.blueprint_id,
        "part_count": len(bp.parts),
        "resolved_params": resolved,
    }


def _cmd_wgp_geo_compile(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.wgp_geo import compile_wgp_geo_blueprint

    bp_path = Path(str(args.blueprint_path))
    bp = _load_blueprint_file(bp_path)
    overrides = _parse_param_overrides(list(getattr(args, "param", [])))
    out_raw = getattr(args, "output", None)
    glb_path: Path | None = None
    if out_raw:
        out_dir = Path(str(out_raw))
        out_dir.mkdir(parents=True, exist_ok=True)
        glb_path = out_dir / f"{bp.blueprint_id}.glb"

    compiled = compile_wgp_geo_blueprint(
        bp,
        param_overrides=overrides,
        base_dir=bp_path.parent,
        export_glb_path=glb_path,
        strict_determinism_check=bool(getattr(args, "strict_determinism", False)),
    )
    payload = compiled.to_summary_dict()
    payload["status"] = "ok"
    if out_raw:
        summary_path = Path(str(out_raw)) / "compile_summary.json"
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        payload["summary_json"] = str(summary_path)
    return payload


def _cmd_wgp_geo_snap_contour(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.wgp_geo import (
        detect_rotational_symmetry_and_profile,
        extract_extrude_loops_from_ortho,
        extract_tubular_spine_and_radii,
    )

    main_m = _load_mask_array(Path(str(args.mask)))
    side_m = (
        _load_mask_array(Path(str(args.side_mask))) if getattr(args, "side_mask", None) else None
    )
    top_m = _load_mask_array(Path(str(args.top_mask))) if getattr(args, "top_mask", None) else None
    bbox = _parse_bbox_csv(str(getattr(args, "bbox", "0.10,0.10,0.10")))
    mode = str(getattr(args, "mode", "revolve"))

    if mode == "revolve":
        r = detect_rotational_symmetry_and_profile(
            main_m, side_mask=side_m, top_mask=top_m, metric_bbox_m=bbox
        )
        return {
            "status": "ok",
            "mode": "revolve",
            "is_rotationally_symmetric": r.is_rotationally_symmetric,
            "symmetry_score": round(r.symmetry_score, 4),
            "has_interior_cavity": r.has_interior_cavity,
            "operator": r.operator.model_dump(exclude_none=True),
        }
    if mode == "extrude":
        e = extract_extrude_loops_from_ortho(main_m, side_mask=side_m, metric_bbox_m=bbox)
        return {
            "status": "ok",
            "mode": "extrude",
            "outer_vertex_count": e.outer_vertex_count,
            "hole_count": e.hole_count,
            "operator": e.operator.model_dump(exclude_none=True),
        }
    q = extract_tubular_spine_and_radii(main_m, side_mask=side_m, metric_bbox_m=bbox)
    return {
        "status": "ok",
        "mode": "quad_loft",
        "spine_sample_count": q.spine_sample_count,
        "operator": q.operator.model_dump(exclude_none=True),
    }


def _cmd_wgp_geo_decompose(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.recon.wgp_geo import decompose_views_to_wgp_geo, format_wgp_geo_dsl

    vdir = Path(str(args.views_dir))
    if not vdir.is_dir():
        raise AssetNotFoundError(
            f"Ortho views directory not found: {vdir}",
            agent_fix_hint="Provide --views-dir pointing to a folder with front/right/top masks.",
        )
    masks: dict[str, np.ndarray] = {}
    for vid in ("front", "back", "left", "right", "top", "bottom"):
        for cand in (
            vdir / f"ortho_{vid}.png",
            vdir / f"ortho_{vid}.npy",
            vdir / f"{vid}.png",
            vdir / f"{vid}.npy",
        ):
            if cand.is_file():
                masks[vid] = _load_mask_array(cand)
                break
    # SYN-RFC-0077 packs commonly name the lateral elevation ortho_side.png / side.png
    if "right" not in masks and "left" not in masks:
        for cand in (
            vdir / "ortho_side.png",
            vdir / "ortho_side.npy",
            vdir / "side.png",
            vdir / "side.npy",
        ):
            if cand.is_file():
                masks["right"] = _load_mask_array(cand)
                break
    if not masks:
        raise AssetNotFoundError(
            f"No orthographic masks found under {vdir}.",
            agent_fix_hint="Place front.png/npy, side/right.png/npy, or top.png/npy inside --views-dir.",
        )

    bbox = _parse_bbox_csv(str(getattr(args, "bbox", "0.12,0.12,0.12")))
    res = decompose_views_to_wgp_geo(
        blueprint_id=str(getattr(args, "blueprint_id", "decomposed_asset")),
        category=str(getattr(args, "category", "prop.generic")),
        metric_bbox_m=bbox,
        ortho_masks=masks,
        max_rounds=int(getattr(args, "max_rounds", 3)),
    )
    payload = res.to_summary_dict()
    payload["status"] = "ok"
    out_raw = getattr(args, "output", None)
    if out_raw:
        from synapse.bench._blueprint_review_html import (
            render_blueprint_review_markdown,
            render_mesh_ortho_preview_png,
            render_slice_montage_png,
        )
        from synapse.recon.blueprint.assembler import export_assembled_glb

        out_dir = Path(str(out_raw))
        out_dir.mkdir(parents=True, exist_ok=True)
        wgp_file = out_dir / f"{res.blueprint.blueprint_id}.wgp"
        wgp_file.write_text(format_wgp_geo_dsl(res.blueprint), encoding="utf-8")
        json_file = out_dir / f"{res.blueprint.blueprint_id}.wgp.json"
        json_file.write_text(res.blueprint.model_dump_json(indent=2), encoding="utf-8")
        glb_file = out_dir / f"{res.blueprint.blueprint_id}.glb"
        export_assembled_glb(
            glb_file,
            res.compiled.parts,
            assembly_id=res.blueprint.blueprint_id,
        )

        # Emit Antigravity-native 6-view Markdown review dashboard alongside GLB
        prev_dir = out_dir / "previews"
        prev_dir.mkdir(parents=True, exist_ok=True)
        view_relpaths: dict[str, str] = {}
        for v in ("front", "back", "left", "right", "top", "iso"):
            p = prev_dir / f"mesh_{v}.png"
            p.write_bytes(
                render_mesh_ortho_preview_png(
                    res.compiled.merged_vertices, res.compiled.merged_faces, view=v, size=240
                )
            )
            view_relpaths[v] = p.relative_to(out_dir).as_posix()
        montage_p = prev_dir / "ortho_masks.png"
        montage_p.write_bytes(
            render_slice_montage_png(list(masks.values()), max_tiles=6, tile_size=104)
        )
        md_file = out_dir / "review_dashboard.md"
        md_file.write_text(
            render_blueprint_review_markdown(
                slot_id=res.blueprint.blueprint_id,
                is_assembly=len(res.compiled.parts) > 1,
                input_pack_sha256="wgp_decompose_input",
                reference_mesh_sha256=res.compiled.geometry_sha256,
                simhash64_2d="0000000000000000",
                glb_relpath=glb_file.relative_to(out_dir).as_posix(),
                auto_metrics=res.to_summary_dict(),
                view_relpaths=view_relpaths,
                slice_montage_relpath=montage_p.relative_to(out_dir).as_posix(),
            ),
            encoding="utf-8",
        )
        payload["wgp_path"] = str(wgp_file)
        payload["blueprint_json_path"] = str(json_file)
        payload["glb_path"] = str(glb_file)
        payload["dashboard_md_path"] = str(md_file)
    return payload


def dispatch_recon_wgp_geo(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int:
    """Dispatch ``synapse recon wgp-geo <sub-command>``."""
    sub = getattr(parsed, "wgp_geo_command", None)
    if sub == "verify":
        return _run_with_json_mode(_cmd_wgp_geo_verify, parsed, json_mode, trace_ctx)
    if sub == "compile":
        return _run_with_json_mode(_cmd_wgp_geo_compile, parsed, json_mode, trace_ctx)
    if sub == "snap-contour":
        return _run_with_json_mode(_cmd_wgp_geo_snap_contour, parsed, json_mode, trace_ctx)
    if sub == "decompose":
        return _run_with_json_mode(_cmd_wgp_geo_decompose, parsed, json_mode, trace_ctx)

    err = SynapseError(
        "Missing wgp-geo sub-command (verify|compile|snap-contour|decompose)",
        ExitCode.CONTRACT_ERROR,
        "Run 'synapse recon wgp-geo --help' to inspect sub-commands.",
    )
    if json_mode:
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
    else:
        print(f"Error: {err}", file=sys.stderr)
    return int(err.exit_code)
