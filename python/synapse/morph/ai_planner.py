# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Hybrid AI Visual-Action Engine: Multimodal VLM Planner + Numerical Multi-View Optimizer.

Combines:
1. ``VlmMorphPlanner`` — real multimodal LLM/VLM client (Gemini API / OpenAI-compatible /
   Foundary ``qwen2.5-vl``) that inspects side-by-side target photos, current renders, contour
   overlays, and ``OmniDiffReport`` hotspots to plan route selection, frozen/target regions,
   topology escalation (``M1 -> M2``), and material adjustments (with deterministic analytical
   fallback when no external VLM endpoint is configured).
2. ``NumericalMorphOptimizer`` — exact numerical solvers converting multi-view visual residuals
   into legal ``ForgeKit`` MCP tool parameters:
   - Axisymmetric ``M1-A``: monotonic Fritsch-Carlson ``profile_warp`` knots (``g'(y) >= 0.15``,
     ``minWallThicknessMm >= 1.2``) from calibrated ``r_true(y)``.
   - General multi-view 3D prop ``M1-A``/``M1-B``: multi-view silhouette IoU + contour Chamfer
     optimizer solving 3D ``ffd`` lattice control-point displacements and ``arap_landmark`` handles
     across all calibrated views simultaneously while locking frozen vertices at ``0.0 mm``.
   - Multi-view facial expression ``M1-C``: optimizes ``blendshape_weights`` across calibrated
     ``0° / ±35° / ±70°`` views without touching rest geometry (``NEG-124-06``).
   - PBR material alignment: fits ``baseColorFactor`` and ``roughnessFactor`` from foreground pixels.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.bridge.http_json import http_json_request, resolve_gemini_api_key
from synapse.metrics.fgpp_fidelity import silhouette_iou
from synapse.morph.controller import MorphRouteId
from synapse.morph.diff_engine import compute_contour_chamfer_norm
from synapse.morph.glb_io import (
    GlbMeshData,
    compute_mesh_bounds,
    extract_mesh_axisymmetric_profile,
)
from synapse.morph.perception import LoadedPhotoView
from synapse.morph.renderer import PinholeCameraPose, render_mesh_view
from synapse.morph.revolve_calibrator import RevolveCalibrationResult
from synapse.morph.schemas import MorphTargetSpec, SpatialDiffHotspot

__all__ = [
    "FfdLatticeParams",
    "MorphActionPlan",
    "NumericalMorphOptimizer",
    "ProfileWarpKnotSpec",
    "VlmMorphPlanner",
]


@dataclass(frozen=True)
class ProfileWarpKnotSpec:
    """Monotonic Fritsch-Carlson ``profile_warp`` knot matching ForgeKit's ``ProfileWarpKnot``."""

    source_y_norm: float
    target_y_norm: float
    radial_scale: float

    def to_mcp_dict(self) -> dict[str, float]:
        return {
            "sourceYNorm": round(float(self.source_y_norm), 5),
            "targetYNorm": round(float(self.target_y_norm), 5),
            "radialScale": round(float(self.radial_scale), 5),
        }


@dataclass(frozen=True)
class FfdLatticeParams:
    """3D FFD control-lattice parameters compatible with ForgeKit ``mesh_modifier_stack_edit``."""

    divisions: tuple[int, int, int]
    control_point_deltas: tuple[tuple[float, float, float], ...]
    achieved_multiview_iou: float
    achieved_multiview_chamfer: float

    def to_mcp_params(self) -> dict[str, Any]:
        nx, ny, nz = self.divisions
        offsets: list[dict[str, Any]] = []
        idx = 0
        for i in range(nx + 1):
            for j in range(ny + 1):
                for k in range(nz + 1):
                    dx, dy, dz = self.control_point_deltas[idx]
                    idx += 1
                    if abs(dx) > 1e-7 or abs(dy) > 1e-7 or abs(dz) > 1e-7:
                        offsets.append(
                            {
                                "i": i,
                                "j": j,
                                "k": k,
                                "delta": [round(dx, 6), round(dy, 6), round(dz, 6)],
                            }
                        )
        return {
            "resolution": [nx + 1, ny + 1, nz + 1],
            "offsets": offsets,
        }


@dataclass(frozen=True)
class MorphActionPlan:
    """Structured edit plan emitted by :class:`VlmMorphPlanner` for one morph iteration."""

    route_id: MorphRouteId
    planner_source: str  # "vlm_live" | "analytical_fallback"
    rationale: str
    deformer_kind: str  # "profile_warp" | "ffd" | "arap_landmark" | "blendshape_weights" | "curve_groom" | "revolve_script"
    target_regions: tuple[str, ...] = ()
    frozen_regions: tuple[str, ...] = ()
    material_params: dict[str, Any] = field(default_factory=dict)
    geometry_script_js: str | None = None


def _encode_rgb_png_b64(rgb: NDArray[np.float64]) -> str:
    from PIL import Image

    buf = io.BytesIO()
    arr = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class VlmMorphPlanner:
    """Multimodal VLM planner with live Gemini / OpenAI-compatible HTTP transport + analytical fallback."""

    def __init__(
        self,
        *,
        vlm_endpoint_url: str | None = None,
        api_key: str | None = None,
        model_name: str = "qwen2.5-vl-7b",
        timeout_sec: float = 30.0,
        allow_loopback: bool = False,
    ) -> None:
        from synapse.bridge.http_json import resolve_ai_gateway_token, resolve_ai_gateway_url

        resolved_url, resolved_src = resolve_ai_gateway_url(
            "/chat/completions",
            explicit_url=vlm_endpoint_url,
            legacy_env_vars=("OMNIMORPH_VLM_URL",),
        )
        self.vlm_endpoint_url = resolved_url.strip()
        gw_token = resolve_ai_gateway_token(
            api_key,
            extra_env_order=("OMNIMORPH_VLM_API_KEY",),
        )
        self.api_key = (
            gw_token
            if (resolved_src == "DERVGEN_AI_GATEWAY_URL" and gw_token)
            else resolve_gemini_api_key(
                api_key,
                env_order=("OMNIMORPH_VLM_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"),
            ).api_key
            or gw_token
        )
        self.model_name = model_name
        self.timeout_sec = float(timeout_sec)
        self.allow_loopback = bool(allow_loopback) or (resolved_src == "DERVGEN_AI_GATEWAY_URL")

    def _call_live_vlm(
        self,
        *,
        spec: MorphTargetSpec,
        current_route: MorphRouteId,
        iteration: int,
        target_rgbs: Sequence[NDArray[np.float64]],
        rendered_rgbs: Sequence[NDArray[np.float64]],
        hotspots: Sequence[SpatialDiffHotspot],
    ) -> MorphActionPlan | None:
        if not self.vlm_endpoint_url:
            return None
        hs_summary = [
            {
                "region": h.region_id,
                "metric": h.metric_name,
                "value": h.value,
                "hint": h.remediation_hint,
            }
            for h in hotspots[:5]
        ]
        prompt = (
            "You are the OmniMorph 3D visual-action planner. Compare the multi-angle TARGET photos "
            "against the CURRENT model renders and return strict JSON with keys: "
            "{route_id (M1-A|M1-B|M1-C|M1-D|M2), deformer_kind "
            "(profile_warp|ffd|arap_landmark|blendshape_weights|curve_groom|revolve_script), "
            "rationale, target_regions[], frozen_regions[], material_params{}}. "
            f"category={spec.category}, current_route={current_route}, iteration={iteration}, "
            f"text_prompt={spec.text_constraint.raw_prompt if spec.text_constraint else ''}, "
            f"hotspots={json.dumps(hs_summary)}."
        )
        content_parts: list[dict[str, Any]] = [{"type": "text", "text": prompt}]

        def _img_part(arr: NDArray[np.float64]) -> dict[str, Any]:
            return {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{_encode_rgb_png_b64(arr)}"},
            }

        for idx, img in enumerate(target_rgbs[:3]):
            content_parts.append(_img_part(img))
            if idx < len(rendered_rgbs):
                content_parts.append(_img_part(rendered_rgbs[idx]))

        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": content_parts}],
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
        }
        try:
            raw = http_json_request(
                self.vlm_endpoint_url,
                payload=payload,
                bearer_token=self.api_key or None,
                timeout_sec=self.timeout_sec,
                allow_loopback=self.allow_loopback,
            )
            text = raw["choices"][0]["message"]["content"]
            parsed = json.loads(text)
            route = str(parsed.get("route_id", current_route))
            if route not in ("M1-A", "M1-B", "M1-C", "M1-D", "M2"):
                route = current_route
            return MorphActionPlan(
                route_id=route,  # type: ignore[arg-type]
                planner_source="vlm_live",
                rationale=str(parsed.get("rationale", "VLM visual diff action plan")),
                deformer_kind=str(parsed.get("deformer_kind", "ffd")),
                target_regions=tuple(str(r) for r in parsed.get("target_regions", ())),
                frozen_regions=tuple(str(r) for r in parsed.get("frozen_regions", ())),
                material_params=dict(parsed.get("material_params") or {}),
                geometry_script_js=parsed.get("geometry_script_js"),
            )
        except Exception:
            return None

    def plan_iteration(
        self,
        *,
        spec: MorphTargetSpec,
        current_route: MorphRouteId,
        iteration: int,
        target_rgbs: Sequence[NDArray[np.float64]],
        rendered_rgbs: Sequence[NDArray[np.float64]],
        hotspots: Sequence[SpatialDiffHotspot],
    ) -> MorphActionPlan:
        """Select concrete edit strategy for the current iteration (live VLM or analytical)."""
        live = self._call_live_vlm(
            spec=spec,
            current_route=current_route,
            iteration=iteration,
            target_rgbs=target_rgbs,
            rendered_rgbs=rendered_rgbs,
            hotspots=hotspots,
        )
        if live is not None:
            return live

        target_regions = spec.text_constraint.target_regions if spec.text_constraint else ()
        frozen_regions = spec.text_constraint.frozen_regions if spec.text_constraint else ()
        if current_route == "M1-C":
            deformer = "blendshape_weights"
            rationale = "Non-destructive facial expression/pose solve via M1-C blendshape_weights."
        elif current_route == "M1-D":
            deformer = "curve_groom"
            rationale = "Hair curve grooming via M1-D GroomBrushes with head SDF push-out."
        elif spec.category == "axisymmetric_prop" and current_route == "M1-A":
            deformer = "profile_warp"
            rationale = "Axisymmetric monotonic PCHIP profile_warp matched to calibrated r_true(y)."
        elif current_route == "M1-B":
            deformer = "arap_landmark"
            rationale = "Multi-view boundary-guided ARAP landmark deformation preserving topology."
        elif current_route == "M2":
            deformer = "revolve_script" if spec.category == "axisymmetric_prop" else "ffd"
            rationale = "Topology-escalated M2 structural refinement."
        else:
            deformer = "ffd"
            rationale = "General 3D multi-view silhouette-driven FFD lattice optimization."

        return MorphActionPlan(
            route_id=current_route,
            planner_source="analytical_fallback",
            rationale=rationale,
            deformer_kind=deformer,
            target_regions=target_regions,
            frozen_regions=frozen_regions,
        )


def _bernstein(n: int, i: int, t: NDArray[np.float64]) -> NDArray[np.float64]:
    from math import comb

    return comb(n, i) * np.power(t, i) * np.power(1.0 - t, n - i)


def apply_ffd_numpy(
    positions: NDArray[np.float32],
    divisions: tuple[int, int, int],
    deltas: NDArray[np.float64],
    frozen_mask: NDArray[np.bool_] | None = None,
) -> NDArray[np.float32]:
    """Exact trivariate Bernstein FFD evaluation matching ForgeKit ``ModifierStackV2`` ``ffd``."""
    pos = np.asarray(positions, dtype=np.float64)
    bmin, bmax = compute_mesh_bounds(positions)
    span = np.maximum(bmax - bmin, 1e-6)
    u = np.clip((pos[:, 0] - bmin[0]) / span[0], 0.0, 1.0)
    v = np.clip((pos[:, 1] - bmin[1]) / span[1], 0.0, 1.0)
    w = np.clip((pos[:, 2] - bmin[2]) / span[2], 0.0, 1.0)

    nx, ny, nz = divisions
    bx = [_bernstein(nx, i, u) for i in range(nx + 1)]
    by = [_bernstein(ny, j, v) for j in range(ny + 1)]
    bz = [_bernstein(nz, k, w) for k in range(nz + 1)]

    disp = np.zeros_like(pos, dtype=np.float64)
    idx = 0
    for i in range(nx + 1):
        for j in range(ny + 1):
            bxy = bx[i] * by[j]
            for k in range(nz + 1):
                weight = bxy * bz[k]
                d = deltas[idx]
                if abs(d[0]) > 1e-12 or abs(d[1]) > 1e-12 or abs(d[2]) > 1e-12:
                    disp[:, 0] += weight * d[0]
                    disp[:, 1] += weight * d[1]
                    disp[:, 2] += weight * d[2]
                idx += 1

    if frozen_mask is not None and np.any(frozen_mask):
        disp[frozen_mask] = 0.0
    return (pos + disp).astype(np.float32)


class NumericalMorphOptimizer:
    """Numerical multi-view geometry, expression, and material parameter solver."""

    @staticmethod
    def solve_profile_warp_knots(
        base_mesh: GlbMeshData,
        target_calibration: RevolveCalibrationResult,
        *,
        num_knots: int = 8,
        min_axial_slope: float = 0.15,
    ) -> tuple[ProfileWarpKnotSpec, ...]:
        """Solve exact monotonic ``profile_warp`` knots mapping ``base_mesh`` -> ``r_true(y)``."""
        base_y, base_r, _height = extract_mesh_axisymmetric_profile(
            base_mesh.positions, num_samples=len(target_calibration.profile_y_norm)
        )
        tgt_y = target_calibration.profile_y_norm
        tgt_r = target_calibration.profile_r_true

        # Place knots at canonical glassware landmarks + dense intermediate stations
        sample_ys = np.linspace(0.0, 1.0, max(4, min(16, int(num_knots))), dtype=np.float64)
        knots: list[ProfileWarpKnotSpec] = []
        prev_ty = -1.0
        for i, sy in enumerate(sample_ys):
            r_b = max(float(np.interp(sy, base_y, base_r)), 0.008)
            r_t = max(float(np.interp(sy, tgt_y, tgt_r)), 0.008)
            scale = float(np.clip(r_t / r_b, 0.12, 4.0))
            ty = float(sy)
            if i > 0:
                min_ty = prev_ty + min_axial_slope * float(sy - sample_ys[i - 1])
                ty = max(ty, min_ty)
            ty = min(1.0, ty) if i < len(sample_ys) - 1 else 1.0
            prev_ty = ty
            knots.append(
                ProfileWarpKnotSpec(source_y_norm=float(sy), target_y_norm=ty, radial_scale=scale)
            )
        return tuple(knots)

    @staticmethod
    def solve_multiview_ffd_params(
        base_mesh: GlbMeshData,
        views: Sequence[LoadedPhotoView],
        *,
        divisions: tuple[int, int, int] = (2, 2, 2),
        frozen_mask: NDArray[np.bool_] | None = None,
        eval_size: int = 96,
        max_rounds: int = 3,
    ) -> FfdLatticeParams:
        """Optimize 3D FFD lattice control points against multi-angle silhouettes simultaneously."""
        from PIL import Image

        poses: list[PinholeCameraPose] = []
        obs_masks: list[NDArray[np.bool_]] = []
        for v in views:
            if v.pose is None:
                continue
            poses.append(v.pose)
            if v.foreground_mask.shape != (eval_size, eval_size):
                pm = Image.fromarray(v.foreground_mask.astype(np.uint8) * 255).resize(
                    (eval_size, eval_size), Image.Resampling.NEAREST
                )
                obs_masks.append(np.asarray(pm) > 127)
            else:
                obs_masks.append(v.foreground_mask)

        nx, ny, nz = divisions
        n_ctrl = (nx + 1) * (ny + 1) * (nz + 1)
        bmin, bmax = compute_mesh_bounds(base_mesh.positions)
        ext = np.maximum(bmax - bmin, 1e-4)

        # Structured basis: global anisotropic scale (sx, sy, sz) + per-slice top/bottom taper + FFD deltas
        def _eval_deltas(deltas_arr: NDArray[np.float64]) -> tuple[float, float, float]:
            deformed_pos = apply_ffd_numpy(
                base_mesh.positions, divisions, deltas_arr, frozen_mask=frozen_mask
            )
            cand_mesh = GlbMeshData(
                positions=deformed_pos,
                indices=base_mesh.indices,
                base_color_factor=base_mesh.base_color_factor,
                roughness_factor=base_mesh.roughness_factor,
            )
            ious: list[float] = []
            chamfs: list[float] = []
            for p, om in zip(poses, obs_masks, strict=True):
                fr = render_mesh_view(cand_mesh, p, width=eval_size, height=eval_size)
                ious.append(float(silhouette_iou(fr.silhouette, om)))
                chamfs.append(compute_contour_chamfer_norm(fr.silhouette, om, max_points=96))
            mean_iou = float(np.mean(ious)) if ious else 0.0
            mean_chamf = float(np.mean(chamfs)) if chamfs else 1.0
            return mean_iou - 1.5 * mean_chamf, mean_iou, mean_chamf

        # Grid coordinates of each lattice control point in [-0.5, 0.5]
        ctrl_norm = np.zeros((n_ctrl, 3), dtype=np.float64)
        ci = 0
        for i in range(nx + 1):
            for j in range(ny + 1):
                for k in range(nz + 1):
                    ctrl_norm[ci] = [
                        i / max(nx, 1) - 0.5,
                        j / max(ny, 1) - 0.5,
                        k / max(nz, 1) - 0.5,
                    ]
                    ci += 1

        # Stage 1: optimize global 3-axis scale + vertical taper + asymmetric X/Z shear
        # Parameters: [sx, sy, sz, top_rx, top_rz, bot_rx, bot_rz, shift_x, shift_y, shift_z]
        macro = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def _macro_to_deltas(m: NDArray[np.float64]) -> NDArray[np.float64]:
            d = np.zeros((n_ctrl, 3), dtype=np.float64)
            y_t = ctrl_norm[:, 1] + 0.5  # [0, 1]
            rx_y = m[5] * (1.0 - y_t) + m[3] * y_t
            rz_y = m[6] * (1.0 - y_t) + m[4] * y_t
            d[:, 0] = ctrl_norm[:, 0] * ext[0] * (m[0] * rx_y - 1.0) + m[7] * ext[0]
            d[:, 1] = ctrl_norm[:, 1] * ext[1] * (m[1] - 1.0) + m[8] * ext[1]
            d[:, 2] = ctrl_norm[:, 2] * ext[2] * (m[2] * rz_y - 1.0) + m[9] * ext[2]
            return d

        best_deltas = _macro_to_deltas(macro)
        best_obj, best_iou, best_chamf = _eval_deltas(best_deltas)

        steps = np.array([0.22, 0.22, 0.22, 0.18, 0.18, 0.18, 0.18, 0.08, 0.08, 0.08])
        for _r in range(max_rounds + 2):
            for dim in range(len(macro)):
                step = float(steps[dim])
                improved = False
                for sgn in (-1.0, 1.0):
                    cand = macro.copy()
                    cand[dim] += sgn * step
                    if dim < 7:
                        cand[dim] = float(np.clip(cand[dim], 0.25, 2.8))
                    else:
                        cand[dim] = float(np.clip(cand[dim], -0.45, 0.45))
                    cand_d = _macro_to_deltas(cand)
                    obj, iou, chamf = _eval_deltas(cand_d)
                    if obj > best_obj + 5e-4:
                        macro = cand
                        best_deltas = cand_d
                        best_obj, best_iou, best_chamf = obj, iou, chamf
                        improved = True
                        break
                if not improved:
                    steps[dim] *= 0.5

        # Stage 2: fast corner-plane refinement (8 outer corner handles) only when macro fit leaves residual
        if best_iou < 0.94:
            local_step = ext * 0.08
            corner_indices = [
                i * (ny + 1) * (nz + 1) + j * (nz + 1) + k
                for i in (0, nx)
                for j in (0, ny)
                for k in (0, nz)
            ]
            for _r in range(1):
                any_imp = False
                for idx_c in corner_indices:
                    for ax in range(3):
                        for sgn in (-1.0, 1.0):
                            cand_d = best_deltas.copy()
                            cand_d[idx_c, ax] += sgn * float(local_step[ax])
                            obj, iou, chamf = _eval_deltas(cand_d)
                            if obj > best_obj + 8e-4:
                                best_deltas = cand_d
                                best_obj, best_iou, best_chamf = obj, iou, chamf
                                any_imp = True
                                break
                if not any_imp or best_iou >= 0.95:
                    break

        return FfdLatticeParams(
            divisions=divisions,
            control_point_deltas=tuple(
                (float(best_deltas[i, 0]), float(best_deltas[i, 1]), float(best_deltas[i, 2]))
                for i in range(n_ctrl)
            ),
            achieved_multiview_iou=round(best_iou, 4),
            achieved_multiview_chamfer=round(best_chamf, 5),
        )

    @staticmethod
    def solve_multiview_blendshape_weights(
        base_mesh: GlbMeshData,
        views: Sequence[LoadedPhotoView],
        *,
        target_blendshapes: Sequence[str] | None = None,
        eval_size: int = 96,
    ) -> dict[str, float]:
        """Optimize non-destructive ``blendshape_weights`` across multi-view target images."""
        from PIL import Image

        names = list(target_blendshapes or base_mesh.morph_targets.keys())
        names = [n for n in names if n in base_mesh.morph_targets]
        if not names:
            return {}

        poses: list[PinholeCameraPose] = []
        obs_rgbs: list[NDArray[np.float64]] = []
        obs_masks: list[NDArray[np.bool_]] = []
        for v in views:
            if v.pose is None:
                continue
            poses.append(v.pose)
            if v.rgb.shape[:2] != (eval_size, eval_size):
                pr = Image.fromarray((np.clip(v.rgb, 0.0, 1.0) * 255.0).astype(np.uint8)).resize(
                    (eval_size, eval_size), Image.Resampling.BILINEAR
                )
                obs_rgbs.append(np.asarray(pr, dtype=np.float64) / 255.0)
                pm = Image.fromarray(v.foreground_mask.astype(np.uint8) * 255).resize(
                    (eval_size, eval_size), Image.Resampling.NEAREST
                )
                obs_masks.append(np.asarray(pm) > 127)
            else:
                obs_rgbs.append(v.rgb)
                obs_masks.append(v.foreground_mask)

        weights: dict[str, float] = {n: 0.0 for n in names}

        def _loss(w_map: Mapping[str, float]) -> float:
            posed = base_mesh.positions.copy()
            for k, w in w_map.items():
                if w > 1e-6:
                    posed = posed + np.float32(w) * base_mesh.morph_targets[k]
            cand = GlbMeshData(
                positions=posed,
                indices=base_mesh.indices,
                base_color_factor=base_mesh.base_color_factor,
                roughness_factor=base_mesh.roughness_factor,
            )
            err = 0.0
            for p, trgb, tmask in zip(poses, obs_rgbs, obs_masks, strict=True):
                fr = render_mesh_view(cand, p, width=eval_size, height=eval_size)
                union = fr.silhouette | tmask
                rgb_l1 = (
                    float(np.mean(np.abs(fr.rgb[union] - trgb[union]))) if np.any(union) else 1.0
                )
                iou = float(silhouette_iou(fr.silhouette, tmask))
                err += rgb_l1 + 0.8 * (1.0 - iou)
            return err / max(len(poses), 1)

        best_loss = _loss(weights)
        step = 0.25
        for _round in range(5):
            for n in names:
                for sgn in (1.0, -1.0):
                    cand_w = dict(weights)
                    cand_w[n] = float(np.clip(cand_w[n] + sgn * step, 0.0, 1.0))
                    l_val = _loss(cand_w)
                    if l_val < best_loss - 1e-5:
                        weights = cand_w
                        best_loss = l_val
                        break
            step *= 0.5

        return {k: round(v, 4) for k, v in weights.items() if v > 1e-4}

    @staticmethod
    def fit_pbr_material_from_views(views: Sequence[LoadedPhotoView]) -> dict[str, Any]:
        """Estimate baseColorFactor and roughness proxy from aligned foreground photo pixels."""
        fg_pixels: list[NDArray[np.float64]] = []
        for v in views:
            if np.any(v.foreground_mask):
                fg_pixels.append(v.rgb[v.foreground_mask])
        if not fg_pixels:
            return {}
        all_fg = np.concatenate(fg_pixels, axis=0)
        med = np.median(all_fg, axis=0)
        # Compensate average studio shading factor (~0.62)
        albedo = np.clip(med / 0.62, 0.05, 0.98)
        lum = 0.2126 * all_fg[:, 0] + 0.7152 * all_fg[:, 1] + 0.0722 * all_fg[:, 2]
        spec_tail = float(np.percentile(lum, 98) - np.percentile(lum, 60))
        roughness = float(np.clip(0.55 - 0.9 * spec_tail, 0.04, 0.85))
        return {
            "baseColorFactor": [
                round(float(albedo[0]), 4),
                round(float(albedo[1]), 4),
                round(float(albedo[2]), 4),
                1.0,
            ],
            "roughnessFactor": round(roughness, 4),
        }

    @staticmethod
    def solve_multiview_arap_landmarks(
        base_mesh: GlbMeshData,
        views: Sequence[LoadedPhotoView],
        *,
        frozen_mask: NDArray[np.bool_] | None = None,
        max_handles: int = 12,
        eval_size: int = 64,
    ) -> list[dict[str, Any]]:
        """Solve 3D ARAP landmark handle targets for ``M1-B`` ``mesh_deform_nonlinear``.

        Solves a smooth multi-view FFD deformation field first, then extracts the highest-impact
        unfrozen boundary/extremum vertices as exact ``{vertex_index, target_position, weight}``
        constraints so ARAP preserves surface detail while locking frozen vertices at ``0.0 mm``.
        """
        ffd = NumericalMorphOptimizer.solve_multiview_ffd_params(
            base_mesh,
            views,
            divisions=(2, 2, 2),
            frozen_mask=frozen_mask,
            eval_size=eval_size,
            max_rounds=2,
        )
        deltas_arr = np.asarray(ffd.control_point_deltas, dtype=np.float64)
        target_pos = apply_ffd_numpy(
            base_mesh.positions,
            ffd.divisions,
            deltas_arr,
            frozen_mask=frozen_mask,
        )
        disp = np.linalg.norm(
            target_pos.astype(np.float64) - base_mesh.positions.astype(np.float64),
            axis=1,
        )
        n_verts = int(base_mesh.positions.shape[0])
        if frozen_mask is not None and frozen_mask.shape[0] == n_verts:
            disp = np.where(frozen_mask, -1.0, disp)
        order = np.argsort(-disp)
        handles: list[dict[str, Any]] = []
        for idx_np in order:
            vi = int(idx_np)
            if disp[vi] < 1e-6:
                break
            tp = target_pos[vi]
            handles.append(
                {
                    "vertex_index": vi,
                    "target_position": [
                        round(float(tp[0]), 6),
                        round(float(tp[1]), 6),
                        round(float(tp[2]), 6),
                    ],
                    "weight": 1.0,
                }
            )
            if len(handles) >= max(4, int(max_handles)):
                break
        if not handles:
            # Guarantee at least one non-frozen anchor handle for ARAP solver
            for vi in range(n_verts):
                if frozen_mask is not None and frozen_mask[vi]:
                    continue
                p = base_mesh.positions[vi]
                handles.append(
                    {
                        "vertex_index": vi,
                        "target_position": [
                            round(float(p[0]), 6),
                            round(float(p[1]), 6),
                            round(float(p[2]), 6),
                        ],
                        "weight": 1.0,
                    }
                )
                break
        return handles

    @staticmethod
    def build_curve_groom_stroke(
        base_mesh: GlbMeshData,
        views: Sequence[LoadedPhotoView],
        *,
        num_strands: int = 8,
        points_per_strand: int = 6,
    ) -> dict[str, Any]:
        """Build real ``M1-D`` ``mesh_sculpt_deform(target_kind='curve_groom')`` stroke arguments."""
        bmin, bmax = compute_mesh_bounds(base_mesh.positions)
        ctr = 0.5 * (bmin + bmax)
        rad = max(float(np.linalg.norm(0.5 * (bmax - bmin))), 0.05)
        head_r = max(0.35 * rad, 0.05)

        # Estimate silhouette directional bias from primary photo foreground centroid
        dir_x = 0.0
        dir_y = -0.85
        dir_z = -0.35
        if views and np.any(views[0].foreground_mask):
            _ys, xs = np.nonzero(views[0].foreground_mask)
            _h, w = views[0].foreground_mask.shape
            cx_norm = float(np.mean(xs)) / max(float(w - 1), 1.0) - 0.5
            dir_x = float(np.clip(cx_norm * 1.4, -0.7, 0.7))
        d_vec = np.array([dir_x, dir_y, dir_z], dtype=np.float64)
        d_vec /= max(float(np.linalg.norm(d_vec)), 1e-6)

        strands: list[dict[str, Any]] = []
        for s_idx in range(max(4, int(num_strands))):
            theta = (2.0 * np.pi * s_idx) / max(4, int(num_strands))
            rx = float(ctr[0] + (head_r + 0.004) * np.cos(theta))
            ry = float(ctr[1] + 0.65 * head_r)
            rz = float(ctr[2] + (head_r + 0.004) * np.sin(theta))
            pts: list[float] = []
            for p_idx in range(max(3, int(points_per_strand))):
                t = p_idx / max(1, int(points_per_strand) - 1)
                px = rx + t * 0.025 * np.cos(theta)
                py = ry - t * (0.9 * head_r)
                pz = rz + t * 0.025 * np.sin(theta)
                pts.extend([round(float(px), 5), round(float(py), 5), round(float(pz), 5)])
            strands.append({"strandId": f"strand_{s_idx}", "points": pts})

        return {
            "target_kind": "curve_groom",
            "brush": "comb",
            "center": [
                round(float(ctr[0]), 5),
                round(float(ctr[1] + 0.3 * head_r), 5),
                round(float(ctr[2]), 5),
            ],
            "radius": round(float(rad * 1.6), 5),
            "strength": 0.45,
            "direction": [
                round(float(d_vec[0]), 5),
                round(float(d_vec[1]), 5),
                round(float(d_vec[2]), 5),
            ],
            "head_center": [
                round(float(ctr[0]), 5),
                round(float(ctr[1]), 5),
                round(float(ctr[2]), 5),
            ],
            "head_radius": round(float(head_r), 5),
            "min_head_clearance_m": 0.001,
            "max_root_offset_m": 0.0005,
            "strands": strands,
        }

    @staticmethod
    def generate_m2_geometry_script(
        mesh_id: str,
        base_mesh: GlbMeshData,
        *,
        target_calibration: RevolveCalibrationResult | None = None,
        radial_segments: int = 16,
    ) -> str:
        """Generate a deterministic QuickJS-NG sandbox script for ``M2`` topology rebuild."""
        bmin, bmax = compute_mesh_bounds(base_mesh.positions)
        h_span = max(float(bmax[1] - bmin[1]), 0.1)
        y_base = float(bmin[1])
        if target_calibration is not None and target_calibration.profile_r_true.size >= 4:
            ys = np.linspace(0.0, 1.0, 7)
            y_src = np.asarray(target_calibration.profile_y_norm, dtype=np.float64)
            r_src = np.nan_to_num(
                np.asarray(target_calibration.profile_r_true, dtype=np.float64),
                nan=0.15,
                posinf=0.4,
                neginf=0.08,
            )
            order = np.argsort(y_src)
            rs = np.interp(ys, y_src[order], r_src[order])
            profile_pts = [
                [
                    round(float(max(r * h_span * 0.5, 0.018)), 5),
                    round(float(y_base + y * h_span), 5),
                ]
                for y, r in zip(ys, rs, strict=True)
            ]
        else:
            rx = max(0.5 * float(bmax[0] - bmin[0]), 0.04)
            profile_pts = [
                [round(rx, 5), round(y_base, 5)],
                [round(rx * 0.85, 5), round(y_base + 0.5 * h_span, 5)],
                [round(rx * 0.95, 5), round(y_base + h_span, 5)],
            ]
        return (
            f"const pts = {json.dumps(profile_pts)};\n"
            f"const id = sdk.createMesh({json.dumps(mesh_id)});\n"
            f"sdk.revolveProfile(id, pts, {{ segments: {int(max(12, radial_segments))}, angleDeg: 360 }});\n"
            "sdk.commitMesh(id);\n"
            "return { rebuilt: true, profilePoints: pts.length };"
        )
