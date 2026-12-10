# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Image-to-WGP-Geo Inverse Decomposer & 3-Round Render-Residual Closed-Loop Refiner.

Implements ``SYN-RFC-0078 PR-WG08`` (Tier 2, zero heavy runtime dependencies):
  - ``VlmWgpBackend`` protocol for pluggable VLM/API program synthesis & graph patching.
  - ``AnalyticalVisionDecomposer`` deterministic multi-view orthographic inverse parser
    routing parts across ``revolve``, ``extrude``, ``quad_loft``, ``mirror``,
    ``template_prior``, and ``field_leaf`` while obeying ``NEG-WG01..04``.
  - ``refine_blueprint_closed_loop`` 3-round render-residual coordinate/patch refinement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from synapse.errors import ContractValidationError
from synapse.metrics.blueprint_fidelity import rasterize_mesh_ortho_mask
from synapse.recon.blueprint.schema import BlueprintDomainCategory, BlueprintTopologyPolicy
from synapse.recon.wgp_geo.compiler import CompiledWgpAsset, WgpGeoCompiler
from synapse.recon.wgp_geo.contour_snap import (
    detect_rotational_symmetry_and_profile,
    extract_extrude_loops_from_ortho,
    extract_tubular_spine_and_radii,
    trace_mask_boundary_loops,
)
from synapse.recon.wgp_geo.schema import (
    FieldLeafOp,
    GeoConnection,
    GeoOperator,
    GeoParamDef,
    GeoPart,
    ModifierOp,
    QuadLoftOp,
    RevolveOp,
    TemplatePriorOp,
    WgpGeoBlueprint,
    verify_wgp_geo_blueprint,
)


@dataclass(frozen=True)
class HollowCavitySpec:
    """Measured internal hollow cavity geometry extracted from Contact Sheet slices."""

    floor_y_frac: float  # normalized height fraction [0.04, 0.40] where inner floor begins
    wall_thickness_m: float  # physical radial wall thickness in meters (e.g. 0.0055 m)
    cavity_slice_count: int = 0


@dataclass(frozen=True)
class PartVisualObservation:
    """Observed orthographic masks & domain metadata for one segmented part."""

    part_id: str
    ortho_masks: dict[str, np.ndarray]
    metric_bbox_m: tuple[float, float, float]
    domain_category: BlueprintDomainCategory = "generic_rigid"
    topology_policy: BlueprintTopologyPolicy = "strict"
    local_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mirror_from_part_id: str | None = None
    attach_to: str | None = None
    field_leaf_pack_relpath: str | None = None
    prefer_op: str | None = None  # optional hint: 'revolve'|'extrude'|'quad_loft'
    hollow_cavity: HollowCavitySpec | None = None
    protrusion_is_hollow_loop: bool = False
    protrusion_side: str = "right"  # 'right' | 'left'
    handle_tube_radius_m: float | None = None


@dataclass(frozen=True)
class ClosedLoopRoundRecord:
    """Diagnostic record for one closed-loop render-residual refinement round."""

    round_index: int
    mean_ortho_iou: float
    per_view_iou: dict[str, float]
    resolved_params: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "mean_ortho_iou": round(self.mean_ortho_iou, 6),
            "per_view_iou": {k: round(v, 6) for k, v in self.per_view_iou.items()},
            "resolved_params": {k: round(v, 6) for k, v in self.resolved_params.items()},
        }


@dataclass(frozen=True)
class InverseDecompositionResult:
    """Result of ``Image -> WGP-Geo`` decomposition and closed-loop refinement."""

    blueprint: WgpGeoBlueprint
    compiled: CompiledWgpAsset
    initial_ortho_iou: float
    final_ortho_iou: float
    rounds: list[ClosedLoopRoundRecord] = field(default_factory=list)
    backend_name: str = "analytical_vision_v1"

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "blueprint_id": self.blueprint.blueprint_id,
            "backend": self.backend_name,
            "part_count": len(self.blueprint.parts),
            "initial_ortho_iou": round(self.initial_ortho_iou, 6),
            "final_ortho_iou": round(self.final_ortho_iou, 6),
            "iou_gain": round(self.final_ortho_iou - self.initial_ortho_iou, 6),
            "all_manifold": self.compiled.all_manifold,
            "geometry_sha256": self.compiled.geometry_sha256,
            "rounds": [r.to_dict() for r in self.rounds],
        }


class VlmWgpBackend(Protocol):
    """Pluggable VLM backend protocol for ``Image -> WGP-Geo`` program synthesis & patching."""

    name: str

    def propose_blueprint(
        self,
        *,
        blueprint_id: str,
        category: str,
        metric_bbox_m: tuple[float, float, float],
        ortho_masks: dict[str, np.ndarray],
        part_observations: list[PartVisualObservation] | None = None,
    ) -> WgpGeoBlueprint: ...

    def propose_graph_patch(
        self,
        blueprint: WgpGeoBlueprint,
        *,
        round_index: int,
        per_view_iou: dict[str, float],
    ) -> WgpGeoBlueprint: ...


def _evaluate_ortho_view_ious(
    compiled: CompiledWgpAsset,
    target_masks: dict[str, np.ndarray],
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
) -> tuple[float, dict[str, float]]:
    per_view: dict[str, float] = {}
    for vid in ("front", "right", "top", "left", "back"):
        if vid not in target_masks:
            continue
        tgt = np.asarray(target_masks[vid], dtype=bool)
        gsize = int(tgt.shape[0])
        ren = rasterize_mesh_ortho_mask(
            compiled.merged_vertices,
            compiled.merged_faces,
            view=vid,
            grid_size=gsize,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
        )
        uni = int(np.sum(ren | tgt))
        per_view[vid] = float(np.sum(ren & tgt)) / float(uni) if uni > 0 else 1.0
    mean_iou = float(np.mean(list(per_view.values()))) if per_view else 0.0
    return mean_iou, per_view


def _apply_hollow_cavity_to_revolve(
    rev_op: RevolveOp,
    cavity: HollowCavitySpec,
) -> RevolveOp:
    """Convert a solid outer ``RevolveOp`` profile into a true hollow-walled vessel profile."""
    pts = list(rev_op.profile_rz)
    if len(pts) < 4:
        return rev_op
    # Strip closing top-axis pole (0, y_top) if present; keep bottom pole (0, y_bot) + outer wall
    y_bot = float(pts[0][1])
    y_top = max(float(p[1]) for p in pts)
    span_y = max(y_top - y_bot, 1e-4)
    y_floor = y_bot + float(np.clip(cavity.floor_y_frac, 0.06, 0.45)) * span_y
    wall_m = float(np.clip(cavity.wall_thickness_m, 0.0035, 0.015))

    outer_wall = [(float(r), float(y)) for r, y in pts if float(r) > 1e-5]
    if len(outer_wall) < 2:
        return rev_op
    # Sort outer wall ascending in Y
    outer_wall.sort(key=lambda item: item[1])
    max_outer_r = max(r for r, _ in outer_wall)
    if max_outer_r - wall_m < 0.006:
        return rev_op

    above_floor = [(r, y) for r, y in outer_wall if y >= y_floor - 1e-5]
    if len(above_floor) < 2:
        r_top = outer_wall[-1][0]
        above_floor = [(r_top, y_floor), (r_top, y_top)]

    # Interpolate outer radius at exact y_floor so inner wall meets floor cleanly
    r_at_floor = above_floor[0][0]
    inner_wall: list[tuple[float, float]] = []
    for r_out, y_val in reversed(above_floor):
        r_in = max(0.004, r_out - wall_m)
        inner_wall.append((round(r_in, 6), round(y_val, 6)))
    r_floor_in = max(0.004, r_at_floor - wall_m)
    if abs(inner_wall[-1][1] - y_floor) > 1e-4:
        inner_wall.append((round(r_floor_in, 6), round(y_floor, 6)))

    hollow_profile: list[tuple[float, float]] = [
        (0.0, round(y_bot, 6)),
        *[(round(r, 6), round(y, 6)) for r, y in outer_wall],
        *inner_wall,
        (0.0, round(y_floor, 6)),
    ]
    safe_min_wall_mm = round(max(2.5, wall_m * 1000.0 - 0.6), 2)
    return rev_op.model_copy(
        update={
            "profile_rz": hollow_profile,
            "min_wall_mm": safe_min_wall_mm,
        }
    )


def _build_hollow_c_handle_loft(
    front_mask: np.ndarray,
    *,
    metric_bbox_m: tuple[float, float, float],
    side: str = "right",
    tube_radius_m: float | None = None,
    open_ends: bool = False,
) -> QuadLoftOp:
    """Build a true hollow C-shaped handle ``QuadLoftOp`` along the protrusion outer arc."""
    fm = np.asarray(front_mask, dtype=bool)
    ys, xs = np.nonzero(fm)
    bx, by, bz = metric_bbox_m
    y0, y1 = int(np.min(ys)), int(np.max(ys))
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    span_x = max(x1 - x0 + 1, 1)
    side_sign = 1.0 if side != "left" else -1.0

    r_tube = (
        float(np.clip(tube_radius_m, 0.0045, 0.0095))
        if tube_radius_m is not None
        else float(np.clip(0.22 * bx, 0.0055, 0.0080))
    )
    r_tube_z = float(np.clip(r_tube * 0.85, 0.0040, min(0.0075, 0.48 * bz)))
    # Embed upper & lower handle ends slightly inside the adjacent core wall for clean fillet union
    x_embed = -side_sign * (0.5 * bx + 0.0045)
    t_samples = (0.08, 0.20, 0.35, 0.50, 0.65, 0.80, 0.92)
    spine: list[tuple[float, float, float]] = []
    radii: list[tuple[float, float]] = []
    for idx, t_frac in enumerate(t_samples):
        y_local = (0.5 - t_frac) * by
        if idx == 0 or idx == len(t_samples) - 1:
            x_local = x_embed
        else:
            row_y = round(y0 + t_frac * (y1 - y0))
            row_lo = max(y0, row_y - 2)
            row_hi = min(y1 + 1, row_y + 3)
            _, rxs = np.nonzero(fm[row_lo:row_hi, :])
            if len(rxs) > 0:
                far_px = float(np.max(rxs)) if side_sign > 0 else float(np.min(rxs))
                far_norm = (far_px - 0.5 * (x0 + x1)) / float(span_x)
                x_far_m = far_norm * bx
                x_local = x_far_m - side_sign * r_tube
                # Ensure mid-arc bows cleanly outward past the core wall to guarantee an open hole
                min_out = side_sign * max(0.0, 0.10 * bx)
                x_local = max(x_local, min_out) if side_sign > 0 else min(x_local, min_out)
            else:
                arc = math.sin(math.pi * t_frac)
                x_local = side_sign * ((0.5 * bx - r_tube) * arc)
        spine.append((round(x_local, 6), round(y_local, 6), 0.0))
        radii.append((round(r_tube, 6), round(r_tube_z, 6)))

    return QuadLoftOp(
        spine_3d=spine,
        radii_profile_m=radii,
        ring_vertex_count=16,
        open_start_ring=open_ends,
        open_end_ring=open_ends,
        closed_loop=False,
    )


def _classify_and_snap_part(
    obs: PartVisualObservation,
    params_out: list[GeoParamDef],
) -> GeoPart:
    """Deterministically route a segmented part observation to its canonical WGP-Geo operator."""
    if obs.mirror_from_part_id:
        return GeoPart(
            part_id=obs.part_id,
            domain_category=obs.domain_category,
            topology_policy=obs.topology_policy,
            local_offset_m=obs.local_offset_m,
            operator=ModifierOp(
                kind="mirror",
                axis="X",
                source_part_id=obs.mirror_from_part_id,
            ),
        )

    # Enforce NEG-WG02 organic detail routing
    if obs.domain_category == "head_detail":
        return GeoPart(
            part_id=obs.part_id,
            domain_category="head_detail",
            topology_policy="open_surface_allowed",
            local_offset_m=obs.local_offset_m,
            operator=TemplatePriorOp(family="gnm_v3_head"),
        )
    if obs.domain_category in ("hair_groom", "hair_clumps"):
        if not obs.field_leaf_pack_relpath:
            raise ContractValidationError(
                f"NEG-WG02: hair part '{obs.part_id}' requires field_leaf_pack_relpath.",
                agent_fix_hint="Provide a hair_groom_pack manifest relpath for hair parts.",
            )
        return GeoPart(
            part_id=obs.part_id,
            domain_category=obs.domain_category,
            topology_policy="curve_bundle",
            local_offset_m=obs.local_offset_m,
            operator=FieldLeafOp(
                engine="hair_groom_pack", pack_relpath=obs.field_leaf_pack_relpath
            ),
        )
    if obs.domain_category == "hand_detail":
        if not obs.field_leaf_pack_relpath:
            raise ContractValidationError(
                f"NEG-WG02: hand_detail part '{obs.part_id}' requires field_leaf_pack_relpath.",
                agent_fix_hint="Provide a slice_sdf_512 blueprint pack relpath for hand_detail.",
            )
        return GeoPart(
            part_id=obs.part_id,
            domain_category="hand_detail",
            topology_policy="strict",
            local_offset_m=obs.local_offset_m,
            operator=FieldLeafOp(
                engine="slice_triplanar_512", pack_relpath=obs.field_leaf_pack_relpath
            ),
        )

    front = obs.ortho_masks.get("front")
    side = (
        obs.ortho_masks.get("right") if "right" in obs.ortho_masks else obs.ortho_masks.get("left")
    )
    top = obs.ortho_masks.get("top")
    if front is None and top is None:
        raise ContractValidationError(
            f"Part '{obs.part_id}' requires at least 'front' or 'top' orthographic mask.",
            agent_fix_hint="Provide front/right/top boolean ortho masks for inverse decomposition.",
        )

    # Check if top view has multi-hole planar profile (bracket/flange -> extrude)
    top_has_multiple_holes = False
    if top is not None:
        _, holes = trace_mask_boundary_loops(top, min_loop_area_px=6.0)
        top_has_multiple_holes = len(holes) >= 2

    op: GeoOperator
    p_prefix = obs.part_id.replace("-", "_")

    if obs.prefer_op == "extrude" or (
        obs.prefer_op is None and top is not None and top_has_multiple_holes
    ):
        assert top is not None
        ext_res = extract_extrude_loops_from_ortho(
            top, side_mask=side if side is not None else front, metric_bbox_m=obs.metric_bbox_m
        )
        dp_name = f"{p_prefix}_depth"
        d0 = ext_res.operator.depth_m
        params_out.append(
            GeoParamDef(
                name=dp_name, default_value=d0, min_value=max(d0 * 0.5, 0.001), max_value=d0 * 1.6
            )
        )
        op = ext_res.operator.model_copy(update={"depth_param": dp_name})
    elif obs.prefer_op == "quad_loft":
        assert front is not None
        if obs.protrusion_is_hollow_loop:
            op = _build_hollow_c_handle_loft(
                front,
                metric_bbox_m=obs.metric_bbox_m,
                side=obs.protrusion_side,
                tube_radius_m=obs.handle_tube_radius_m,
                open_ends=(obs.topology_policy == "open_surface_allowed"),
            )
        else:
            ql_res = extract_tubular_spine_and_radii(
                front,
                side_mask=side,
                metric_bbox_m=obs.metric_bbox_m,
                open_ends=(obs.topology_policy == "open_surface_allowed"),
            )
            op = ql_res.operator
    else:
        # Test rotational symmetry first on front/side/top
        if front is not None:
            rev_res = detect_rotational_symmetry_and_profile(
                front, side_mask=side, top_mask=top, metric_bbox_m=obs.metric_bbox_m
            )
            if obs.prefer_op == "revolve" or rev_res.is_rotationally_symmetric:
                rp_name = f"{p_prefix}_r_scale"
                hp_name = f"{p_prefix}_h_scale"
                params_out.append(
                    GeoParamDef(name=rp_name, default_value=1.0, min_value=0.65, max_value=1.40)
                )
                params_out.append(
                    GeoParamDef(name=hp_name, default_value=1.0, min_value=0.65, max_value=1.40)
                )
                rev_op = rev_res.operator.model_copy(
                    update={"radial_scale_param": rp_name, "height_scale_param": hp_name}
                )
                if obs.hollow_cavity is not None:
                    rev_op = _apply_hollow_cavity_to_revolve(rev_op, obs.hollow_cavity)
                op = rev_op
            elif top is not None:
                ext_res = extract_extrude_loops_from_ortho(
                    top,
                    side_mask=side if side is not None else front,
                    metric_bbox_m=obs.metric_bbox_m,
                )
                dp_name = f"{p_prefix}_depth"
                d0 = ext_res.operator.depth_m
                params_out.append(
                    GeoParamDef(
                        name=dp_name,
                        default_value=d0,
                        min_value=max(d0 * 0.5, 0.001),
                        max_value=d0 * 1.6,
                    )
                )
                op = ext_res.operator.model_copy(update={"depth_param": dp_name})
            else:
                ql_res = extract_tubular_spine_and_radii(
                    front, side_mask=side, metric_bbox_m=obs.metric_bbox_m
                )
                op = ql_res.operator
        else:
            assert top is not None
            ext_res = extract_extrude_loops_from_ortho(top, metric_bbox_m=obs.metric_bbox_m)
            op = ext_res.operator

    return GeoPart(
        part_id=obs.part_id,
        domain_category=obs.domain_category,
        topology_policy=obs.topology_policy,
        attach_to=obs.attach_to,
        local_offset_m=obs.local_offset_m,
        operator=op,
    )


def split_rotational_core_and_protrusion(
    front_mask: np.ndarray,
    *,
    top_mask: np.ndarray | None = None,
    metric_bbox_m: tuple[float, float, float],
    hollow_cavity: HollowCavitySpec | None = None,
    front_ink_mask: np.ndarray | None = None,
) -> tuple[list[PartVisualObservation], list[GeoConnection]] | None:
    """Detect an asymmetric protrusion attached to a rotational vessel core (e.g. mug + handle).

    Finds the dominant circular/symmetric body center column from the top mask (or bottom/top
    rows of the front mask), separates the symmetric core from any significant lateral protrusion
    (e.g. a D-shaped handle extending right/left), and emits two ``PartVisualObservation`` entries
    (``revolve`` core + ``quad_loft`` handle) joined via ``sdf_smooth_union``.
    """
    fm = np.asarray(front_mask, dtype=bool)
    h, w = fm.shape
    ys, xs = np.nonzero(fm)
    if len(ys) < 64:
        return None
    y0, y1 = int(np.min(ys)), int(np.max(ys))
    x0, x1 = int(np.min(xs)), int(np.max(xs))
    span_y = max(y1 - y0 + 1, 1)
    span_x = max(x1 - x0 + 1, 1)

    # Estimate symmetric core center & half-width from top/bottom 15% bands (above/below handle)
    top_band = fm[y0 : min(h, y0 + max(3, int(0.14 * span_y))), :]
    bot_band = fm[max(0, y1 - max(3, int(0.14 * span_y))) : y1 + 1, :]
    _, t_xs = np.nonzero(top_band)
    _, b_xs = np.nonzero(bot_band)
    if len(t_xs) < 6 or len(b_xs) < 6:
        return None
    core_x0 = int(min(np.min(t_xs), np.min(b_xs)))
    core_x1 = int(max(np.max(t_xs), np.max(b_xs)))
    core_w = max(core_x1 - core_x0 + 1, 1)

    # Check if there is a significant lateral protrusion extending beyond the core (> 12% of width)
    right_ext = x1 - core_x1
    left_ext = core_x0 - x0
    if max(right_ext, left_ext) < max(6, int(0.12 * span_x)):
        return None
    if core_w < int(0.35 * span_x):
        return None

    protrusion_right = right_ext >= left_ext
    core_mask = np.zeros_like(fm)
    prot_mask = np.zeros_like(fm)
    if protrusion_right:
        cut_x = min(w - 1, core_x1 + 1)
        core_mask[:, :cut_x] = fm[:, :cut_x]
        prot_mask[:, max(0, cut_x - 3) :] = fm[:, max(0, cut_x - 3) :]
    else:
        cut_x = max(0, core_x0 - 1)
        core_mask[:, cut_x:] = fm[:, cut_x:]
        prot_mask[:, : min(w, cut_x + 3)] = fm[:, : min(w, cut_x + 3)]

    if int(np.sum(prot_mask)) < 24 or int(np.sum(core_mask)) < 64:
        return None

    # Physical bbox scaling for separated core and protrusion
    bx, by, bz = metric_bbox_m
    core_cx_norm = ((0.5 * (core_x0 + core_x1)) - 0.5 * (x0 + x1)) / float(span_x)
    p_ys, p_xs = np.nonzero(prot_mask)
    py0, py1 = int(np.min(p_ys)), int(np.max(p_ys))
    px0, px1 = int(np.min(p_xs)), int(np.max(p_xs))
    prot_w_m = max(bx * ((px1 - px0 + 1) / float(span_x)), 0.01)
    prot_h_m = max(by * ((py1 - py0 + 1) / float(span_y)), 0.01)
    prot_cx_norm = ((0.5 * (px0 + px1)) - 0.5 * (x0 + x1)) / float(span_x)
    prot_cy_norm = (0.5 * (y0 + y1) - (0.5 * (py0 + py1))) / float(span_y)
    core_w_m = max(bx * (core_w / float(span_x)), 0.015)

    core_masks: dict[str, np.ndarray] = {"front": core_mask}
    if top_mask is not None:
        # Crop top mask horizontally to match core band
        tm = np.asarray(top_mask, dtype=bool)
        if tm.shape == fm.shape:
            t_core = np.zeros_like(tm)
            if protrusion_right:
                t_core[:, :cut_x] = tm[:, :cut_x]
            else:
                t_core[:, cut_x:] = tm[:, cut_x:]
            if int(np.sum(t_core)) >= 32:
                core_masks["top"] = t_core

    # Detect whether the lateral protrusion is a hollow C-loop handle (vs a solid spout/fin):
    # either the raw wireframe ink inside the protrusion has an open center pocket, OR the
    # protrusion is vertically elongated and bulges outward in its mid-height band.
    prot_span_y = max(py1 - py0 + 1, 1)
    prot_span_x = max(px1 - px0 + 1, 1)
    is_hollow_loop = (prot_span_y >= int(1.15 * prot_span_x)) and (prot_span_y >= 16)
    tube_r_m: float | None = None
    if front_ink_mask is not None and front_ink_mask.shape == fm.shape:
        prot_ink = np.asarray(front_ink_mask, dtype=bool) & prot_mask
        ink_ratio = float(np.sum(prot_ink)) / float(max(int(np.sum(prot_mask)), 1))
        if ink_ratio < 0.72:
            is_hollow_loop = True
        # Estimate handle tube cross-section radius from outer vertical arc stroke band
        mid_row = (py0 + py1) // 2
        row_band = prot_ink[max(py0, mid_row - 3) : min(py1 + 1, mid_row + 4), :]
        band_xs = np.nonzero(row_band)[1]
        if len(band_xs) >= 2:
            outer_edge = int(np.max(band_xs)) if protrusion_right else int(np.min(band_xs))
            # Measure thickness of outer arc near mid-height
            near_outer = [
                int(x)
                for x in band_xs
                if abs(int(x) - outer_edge) <= max(4, int(0.42 * prot_span_x))
            ]
            if near_outer:
                band_px = max(max(near_outer) - min(near_outer) + 1, 2)
                est_r = 0.5 * (band_px / float(span_x)) * bx
                tube_r_m = float(np.clip(est_r, 0.0055, 0.0085))

    obs_core = PartVisualObservation(
        part_id="primary_body",
        ortho_masks=core_masks,
        metric_bbox_m=(core_w_m, by, min(bz, core_w_m)),
        local_offset_m=(round(core_cx_norm * bx, 5), round(-0.5 * by, 5), 0.0),
        prefer_op="revolve",
        hollow_cavity=hollow_cavity,
    )
    obs_prot = PartVisualObservation(
        part_id="lateral_protrusion",
        ortho_masks={"front": prot_mask},
        metric_bbox_m=(prot_w_m, prot_h_m, min(bz * 0.30, prot_w_m * 0.45)),
        attach_to="primary_body",
        local_offset_m=(
            round(prot_cx_norm * bx, 5),
            round(prot_cy_norm * by, 5),
            0.0,
        ),
        prefer_op="quad_loft",
        protrusion_is_hollow_loop=is_hollow_loop,
        protrusion_side="right" if protrusion_right else "left",
        handle_tube_radius_m=tube_r_m,
    )
    conns = [
        GeoConnection(
            parent_part_id="primary_body",
            child_part_id="lateral_protrusion",
            connector_mode="sdf_smooth_union",
            blend_radius_mm=3.5,
        )
    ]
    return [obs_core, obs_prot], conns


class AnalyticalVisionDecomposer:
    """Deterministic multi-view ``Image -> WGP-Geo`` inverse decomposer (zero GPU/VLM cost)."""

    name: str = "analytical_vision_v1"

    def __init__(
        self,
        *,
        hollow_cavity: HollowCavitySpec | None = None,
        front_ink_mask: np.ndarray | None = None,
    ) -> None:
        self.hollow_cavity = hollow_cavity
        self.front_ink_mask = front_ink_mask

    def propose_blueprint(
        self,
        *,
        blueprint_id: str,
        category: str,
        metric_bbox_m: tuple[float, float, float],
        ortho_masks: dict[str, np.ndarray],
        part_observations: list[PartVisualObservation] | None = None,
    ) -> WgpGeoBlueprint:
        auto_conns: list[GeoConnection] = []
        if part_observations is not None:
            obs_list = part_observations
        else:
            split_res = (
                split_rotational_core_and_protrusion(
                    ortho_masks["front"],
                    top_mask=ortho_masks.get("top"),
                    metric_bbox_m=metric_bbox_m,
                    hollow_cavity=self.hollow_cavity,
                    front_ink_mask=self.front_ink_mask,
                )
                if "front" in ortho_masks
                else None
            )
            if split_res is not None:
                obs_list, auto_conns = split_res
            else:
                obs_list = [
                    PartVisualObservation(
                        part_id="primary_body",
                        ortho_masks=ortho_masks,
                        metric_bbox_m=metric_bbox_m,
                        hollow_cavity=self.hollow_cavity,
                    )
                ]
        params: list[GeoParamDef] = []
        parts: list[GeoPart] = []
        connections: list[GeoConnection] = list(auto_conns)
        head_id: str | None = None

        for obs in obs_list:
            part = _classify_and_snap_part(obs, params)
            parts.append(part)
            if part.domain_category == "head_detail" and head_id is None:
                head_id = part.part_id

        # Automatically wire hair parts via scalp_surface_attach (NEG-WG04 / NEG-BP06)
        if head_id is not None:
            for part in parts:
                if part.domain_category in ("hair_groom", "hair_clumps"):
                    connections.append(
                        GeoConnection(
                            parent_part_id=head_id,
                            child_part_id=part.part_id,
                            connector_mode="scalp_surface_attach",
                        )
                    )

        bp = WgpGeoBlueprint(
            blueprint_id=blueprint_id,
            category=category,
            metric_bbox_m=metric_bbox_m,
            params=params,
            parts=parts,
            connections=connections,
        )
        verify_wgp_geo_blueprint(bp)
        return bp

    def propose_graph_patch(
        self,
        blueprint: WgpGeoBlueprint,
        *,
        round_index: int,
        per_view_iou: dict[str, float],
    ) -> WgpGeoBlueprint:
        """Identity structural patch hook (continuous parameters refined via coordinate search)."""
        _ = (round_index, per_view_iou)
        return blueprint


def refine_blueprint_closed_loop(
    blueprint: WgpGeoBlueprint,
    target_ortho_masks: dict[str, np.ndarray],
    *,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    base_dir: Path | None = None,
    max_rounds: int = 3,
    init_overrides: dict[str, float] | None = None,
    backend: VlmWgpBackend | None = None,
) -> InverseDecompositionResult:
    """Execute up to ``max_rounds`` closed-loop compile -> render -> residual -> patch cycles."""
    compiler = WgpGeoCompiler(base_dir=base_dir, sdf_union_grid_res=22)
    final_compiler = WgpGeoCompiler(base_dir=base_dir, sdf_union_grid_res=48)
    current_bp = blueprint
    current_params: dict[str, float] = {
        p.name: float((init_overrides or {}).get(p.name, p.default_value))
        for p in current_bp.params
    }
    ranges: dict[str, tuple[float, float]] = {
        p.name: (
            float(p.min_value) if p.min_value is not None else p.default_value * 0.5,
            float(p.max_value) if p.max_value is not None else p.default_value * 1.5,
        )
        for p in current_bp.params
    }

    compiled = compiler.compile(current_bp, param_overrides=current_params)
    init_iou, per_view = _evaluate_ortho_view_ious(compiled, target_ortho_masks, bbox_min, bbox_max)
    best_iou = init_iou
    rounds: list[ClosedLoopRoundRecord] = [
        ClosedLoopRoundRecord(
            round_index=0,
            mean_ortho_iou=init_iou,
            per_view_iou=per_view,
            resolved_params=dict(current_params),
        )
    ]

    step_schedule = (0.12, 0.05, 0.02)
    for r_idx in range(1, max(1, max_rounds) + 1):
        if backend is not None:
            patched = backend.propose_graph_patch(
                current_bp, round_index=r_idx, per_view_iou=per_view
            )
            if patched is not current_bp:
                try:
                    c_patch = compiler.compile(patched, param_overrides=current_params)
                    iou_p, pv_p = _evaluate_ortho_view_ious(
                        c_patch, target_ortho_masks, bbox_min, bbox_max
                    )
                    if iou_p > best_iou + 1e-5:
                        current_bp = patched
                        compiled = c_patch
                        best_iou = iou_p
                        per_view = pv_p
                except ContractValidationError:
                    pass

        ratio = step_schedule[min(r_idx - 1, len(step_schedule) - 1)]
        for pname, (lo, hi) in ranges.items():
            delta = (hi - lo) * ratio
            for sign in (-1.0, 1.0):
                trial = dict(current_params)
                trial[pname] = float(np.clip(current_params[pname] + sign * delta, lo, hi))
                try:
                    cand_comp = compiler.compile(current_bp, param_overrides=trial)
                except ContractValidationError:
                    continue
                cand_iou, cand_pv = _evaluate_ortho_view_ious(
                    cand_comp, target_ortho_masks, bbox_min, bbox_max
                )
                if cand_iou > best_iou + 1e-5:
                    best_iou = cand_iou
                    per_view = cand_pv
                    current_params = trial
                    compiled = cand_comp
                    break

        rounds.append(
            ClosedLoopRoundRecord(
                round_index=r_idx,
                mean_ortho_iou=best_iou,
                per_view_iou=per_view,
                resolved_params=dict(current_params),
            )
        )

    # Bake refined parameter defaults into returned blueprint
    updated_params = [
        p.model_copy(
            update={"default_value": round(current_params.get(p.name, p.default_value), 6)}
        )
        for p in current_bp.params
    ]
    final_bp = current_bp.model_copy(update={"params": updated_params})
    if any(c.connector_mode == "sdf_smooth_union" for c in final_bp.connections):
        compiled = final_compiler.compile(final_bp, param_overrides=current_params)
        best_iou, _ = _evaluate_ortho_view_ious(compiled, target_ortho_masks, bbox_min, bbox_max)
    return InverseDecompositionResult(
        blueprint=final_bp,
        compiled=compiled,
        initial_ortho_iou=init_iou,
        final_ortho_iou=best_iou,
        rounds=rounds,
        backend_name=backend.name if backend is not None else "coordinate_refiner_v1",
    )


def decompose_views_to_wgp_geo(
    *,
    blueprint_id: str,
    category: str,
    metric_bbox_m: tuple[float, float, float],
    ortho_masks: dict[str, np.ndarray],
    bbox_min: np.ndarray | None = None,
    bbox_max: np.ndarray | None = None,
    part_observations: list[PartVisualObservation] | None = None,
    backend: VlmWgpBackend | None = None,
    base_dir: Path | None = None,
    max_rounds: int = 3,
    hollow_cavity: HollowCavitySpec | None = None,
    front_ink_mask: np.ndarray | None = None,
) -> InverseDecompositionResult:
    """End-to-end ``Image -> WGP-Geo`` decomposition + 3-round render-residual refinement."""
    active_backend: VlmWgpBackend = backend or AnalyticalVisionDecomposer(
        hollow_cavity=hollow_cavity,
        front_ink_mask=front_ink_mask,
    )
    proposal = active_backend.propose_blueprint(
        blueprint_id=blueprint_id,
        category=category,
        metric_bbox_m=metric_bbox_m,
        ortho_masks=ortho_masks,
        part_observations=part_observations,
    )
    half = 0.5 * np.asarray(metric_bbox_m, dtype=np.float64)
    bmin = bbox_min if bbox_min is not None else -half * 1.35
    bmax = bbox_max if bbox_max is not None else half * 1.35
    return refine_blueprint_closed_loop(
        proposal,
        ortho_masks,
        bbox_min=bmin,
        bbox_max=bmax,
        base_dir=base_dir,
        max_rounds=max_rounds,
        backend=active_backend,
    )
