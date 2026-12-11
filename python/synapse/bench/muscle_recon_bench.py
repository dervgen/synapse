# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""MuscleReconBench-v1 (SYN-RFC-0081): 8-scenario inverse muscle/tissue/vein bench & HTML."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from synapse.io.report_kit import (
    escape_html,
    png_data_uri,
    render_html_document,
    render_status_badge,
)
from synapse.mocap._fk_math import _quat_axis_angle_xyzw
from synapse.mocap.rig_spec import HUMANOID_SKELETON_SPEC
from synapse.recon.muscle_detail.contracts import (
    MAX_FITZPATRICK_F1_SPREAD,
    MAX_VEIN_HEIGHT_MM,
    MuscleFiberSpec,
    TissueZoneId,
)
from synapse.recon.muscle_detail.fiber_fitter import FiberFitConfig
from synapse.recon.muscle_detail.forward_kernel import (
    compute_signed_mesh_volume,
    deform_vertices_multi_fiber,
)
from synapse.recon.muscle_detail.muscle_ingest import (
    PoseMeshObservation,
    build_humanoid_rest_skeleton,
    compute_lbs_mesh,
)
from synapse.recon.muscle_detail.pipeline import (
    MuscleDetailReconConfig,
    run_muscle_detail_recon,
)
from synapse.recon.muscle_detail.templates import (
    BodyProfile,
    build_uv_sulcus_band_mask,
    build_uv_vascular_band_mask,
)

__all__ = [
    "MuscleBenchReport",
    "MuscleBenchScenario",
    "MuscleScenarioResult",
    "run_muscle_recon_bench",
]


@dataclass(frozen=True)
class MuscleBenchScenario:
    """Single scenario entry in MuscleReconBench-v1."""

    scenario_id: str
    body_profile: BodyProfile
    action: Literal["elbow_flex", "arm_raise", "squat", "forearm_grip"]
    fitzpatrick_group: Literal["I-II", "III-IV", "V-VI"]
    skin_rgb: tuple[float, float, float]
    gt_bulge_mm: float
    gt_radius_mm: float


@dataclass(frozen=True)
class MuscleScenarioResult:
    """Per-scenario metrics for MuscleReconBench-v1."""

    scenario_id: str
    body_profile: BodyProfile
    action: str
    fitzpatrick_group: str
    passed: bool
    contour_iou_gain: float
    radial_bulge_err_mm: float
    volume_drift_pct: float
    vein_f1: float
    sulcus_corr: float
    max_vein_height_mm: float
    violations: tuple[str, ...]
    preview_vein_uri: str = ""
    preview_sulcus_uri: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "body_profile": self.body_profile,
            "action": self.action,
            "fitzpatrick_group": self.fitzpatrick_group,
            "passed": self.passed,
            "contour_iou_gain": round(self.contour_iou_gain, 5),
            "radial_bulge_err_mm": round(self.radial_bulge_err_mm, 4),
            "volume_drift_pct": round(self.volume_drift_pct, 4),
            "vein_f1": round(self.vein_f1, 4),
            "sulcus_corr": round(self.sulcus_corr, 4),
            "max_vein_height_mm": round(self.max_vein_height_mm, 4),
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class MuscleBenchReport:
    """Aggregated report for MuscleReconBench-v1 (8 scenarios, NEG-MR01..07)."""

    schema_version: str
    rfc_id: str
    mode: Literal["fast", "replay"]
    passed: bool
    scenario_count: int
    passed_count: int
    fitzpatrick_f1_spread: float
    elapsed_seconds: float
    scenarios: tuple[MuscleScenarioResult, ...]
    violations: tuple[str, ...]
    html_report_path: str
    summary_json_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "rfc_id": self.rfc_id,
            "mode": self.mode,
            "passed": self.passed,
            "scenario_count": self.scenario_count,
            "passed_count": self.passed_count,
            "fitzpatrick_f1_spread": round(self.fitzpatrick_f1_spread, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "violations": list(self.violations),
            "html_report_path": self.html_report_path,
            "summary_json_path": self.summary_json_path,
            "scenarios": [s.to_dict() for s in self.scenarios],
        }


def _make_limb_tube(
    origin: np.ndarray,
    insertion: np.ndarray,
    radius_m: float,
    *,
    n_rings: int = 16,
    n_seg: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Build watertight closed limb tube along ``origin -> insertion``."""
    axis = insertion - origin
    axis_u = axis / max(float(np.linalg.norm(axis)), 1e-9)
    ref = np.array([0.0, 1.0, 0.0]) if abs(float(axis_u[1])) < 0.8 else np.array([1.0, 0.0, 0.0])
    u = np.cross(axis_u, ref)
    u /= max(float(np.linalg.norm(u)), 1e-9)
    v = np.cross(axis_u, u)
    verts: list[np.ndarray] = []
    for r in range(n_rings):
        t = r / float(n_rings - 1)
        c = origin + t * axis
        ring_r = radius_m * (1.0 + 0.14 * math.sin(math.pi * t) - 0.12 * t)
        for s in range(n_seg):
            ang = 2.0 * math.pi * s / float(n_seg)
            verts.append(c + (u * math.cos(ang) + v * math.sin(ang)) * ring_r)
    c0, c1 = len(verts), len(verts) + 1
    verts.append(origin.copy())
    verts.append(insertion.copy())
    faces: list[tuple[int, int, int]] = []
    for r in range(n_rings - 1):
        for s in range(n_seg):
            sn = (s + 1) % n_seg
            a, b = r * n_seg + s, r * n_seg + sn
            c_idx, d_idx = (r + 1) * n_seg + s, (r + 1) * n_seg + sn
            faces.append((a, c_idx, b))
            faces.append((b, c_idx, d_idx))
    top_off = (n_rings - 1) * n_seg
    for s in range(n_seg):
        sn = (s + 1) % n_seg
        faces.append((c0, s, sn))
        faces.append((c1, top_off + sn, top_off + s))
    v_arr = np.asarray(verts, dtype=np.float64)
    f_arr = np.asarray(faces, dtype=np.int64)
    if compute_signed_mesh_volume(v_arr, f_arr) < 0.0:
        f_arr = f_arr[:, [0, 2, 1]]
    return v_arr, f_arr


def _scenario_fiber_spec(
    scenario: MuscleBenchScenario,
) -> tuple[MuscleFiberSpec, np.ndarray, np.ndarray, float]:
    """Return ground-truth fiber, limb endpoints, and tube radius for scenario action."""
    if scenario.action == "elbow_flex":
        o = np.array([0.18, 1.44, 0.0], dtype=np.float64)
        ins = np.array([0.44, 1.44, 0.0], dtype=np.float64)
        fib = MuscleFiberSpec(
            name="biceps_brachii_l",
            muscle_group="biceps_brachii",
            driver_joint_index=11,
            driver_axis=2,
            zone_id=TissueZoneId.kUpperArmBicep,
            origin_local=(0.18, 1.44, 0.0),
            insertion_local=(0.44, 1.44, 0.0),
            activation_start_rad=0.15,
            activation_full_rad=1.40,
            max_radial_bulge_mm=scenario.gt_bulge_mm,
            influence_radius_mm=scenario.gt_radius_mm,
        )
        return fib, o, ins, 0.052
    if scenario.action == "arm_raise":
        o = np.array([0.06, 1.42, 0.0], dtype=np.float64)
        ins = np.array([0.28, 1.44, 0.0], dtype=np.float64)
        fib = MuscleFiberSpec(
            name="deltoid_lateral_l",
            muscle_group="deltoid_lateral",
            driver_joint_index=10,
            driver_axis=2,
            zone_id=TissueZoneId.kShoulderDeltoid,
            origin_local=(0.06, 1.42, 0.0),
            insertion_local=(0.28, 1.44, 0.0),
            activation_start_rad=0.15,
            activation_full_rad=1.35,
            max_radial_bulge_mm=scenario.gt_bulge_mm,
            influence_radius_mm=scenario.gt_radius_mm,
        )
        return fib, o, ins, 0.058
    if scenario.action == "squat":
        o = np.array([0.10, 0.85, 0.0], dtype=np.float64)
        ins = np.array([0.10, 0.45, 0.0], dtype=np.float64)
        fib = MuscleFiberSpec(
            name="quadriceps_rectus_l",
            muscle_group="quadriceps_rectus",
            driver_joint_index=50,
            driver_axis=0,
            zone_id=TissueZoneId.kThigh,
            origin_local=(0.10, 0.85, 0.0),
            insertion_local=(0.10, 0.45, 0.0),
            activation_start_rad=0.15,
            activation_full_rad=1.50,
            max_radial_bulge_mm=scenario.gt_bulge_mm,
            influence_radius_mm=scenario.gt_radius_mm,
        )
        return fib, o, ins, 0.072
    # forearm_grip
    o = np.array([0.44, 1.44, 0.0], dtype=np.float64)
    ins = np.array([0.68, 1.44, 0.0], dtype=np.float64)
    fib = MuscleFiberSpec(
        name="forearm_brachioradialis_l",
        muscle_group="forearm_brachioradialis",
        driver_joint_index=12,
        driver_axis=0,
        zone_id=TissueZoneId.kForearm,
        origin_local=(0.44, 1.44, 0.0),
        insertion_local=(0.68, 1.44, 0.0),
        activation_start_rad=0.10,
        activation_full_rad=1.10,
        max_radial_bulge_mm=scenario.gt_bulge_mm,
        influence_radius_mm=scenario.gt_radius_mm,
    )
    return fib, o, ins, 0.040


def _synthesize_uv_and_gt_masks(
    skin_rgb: tuple[float, float, float],
    res: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create delit relaxed/flexed UV maps with tubular veins & anatomical sulcus grooves."""
    vasc_mask = build_uv_vascular_band_mask(res, res)
    sulc_mask = build_uv_sulcus_band_mask(res, res)
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        indexing="ij",
    )
    base = np.asarray(skin_rgb, dtype=np.float32)[None, None, :]
    relaxed = np.broadcast_to(base, (res, res, 3)).copy()

    # Branching tubular vein strictly inside forearm/upper-arm vascular band
    y_norm = (yy - 0.50) * 1.4
    vein1 = np.exp(-(((xx - (0.24 + 0.03 * np.sin(5.0 * y_norm))) / 0.018) ** 2))
    vein2 = np.exp(-(((xx - (0.28 + 0.04 * (yy - 0.48))) / 0.016) ** 2)) * (yy > 0.45)
    gt_vein = np.clip(np.maximum(vein1, vein2) * vasc_mask, 0.0, 1.0).astype(np.float32)

    # Sulcus groove strictly inside sulcus band
    gt_sulcus = np.clip(
        np.exp(-(((xx - 0.18) / 0.025) ** 2)) * sulc_mask,
        0.0,
        1.0,
    ).astype(np.float32)

    # Scale relative contrast proportionally to skin luminance for Fitzpatrick invariance
    rel_bump = 0.22 * gt_vein - 0.18 * gt_sulcus
    flexed = np.clip(relaxed * (1.0 + rel_bump[..., None]), 0.02, 0.98).astype(np.float32)
    return relaxed, flexed, vasc_mask, sulc_mask, gt_vein, gt_sulcus


def _binary_f1(pred: np.ndarray, gt: np.ndarray, thr: float = 0.20) -> float:
    p = pred > thr
    g = gt > thr
    tp = int(np.sum(p & g))
    fp = int(np.sum(p & ~g))
    fn = int(np.sum(~p & g))
    denom = 2 * tp + fp + fn
    return float((2.0 * tp) / denom) if denom > 0 else 0.0


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = a.ravel().astype(np.float64)
    bf = b.ravel().astype(np.float64)
    af -= np.mean(af)
    bf -= np.mean(bf)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(af, bf) / denom)


def _render_dashboard_html(
    scenarios: list[MuscleScenarioResult],
    *,
    passed: bool,
    f1_spread: float,
    elapsed_s: float,
    mode: str,
) -> str:
    badge = render_status_badge("PASS" if passed else "FAIL", state="pass" if passed else "fail")
    rows: list[str] = []
    cards: list[str] = []
    for s in scenarios:
        sb = render_status_badge(
            "PASS" if s.passed else "FAIL", state="pass" if s.passed else "fail"
        )
        rows.append(
            "<tr>"
            f"<td>{escape_html(s.scenario_id)}</td>"
            f"<td>{escape_html(s.body_profile)}</td>"
            f"<td>{escape_html(s.action)}</td>"
            f"<td>{escape_html(s.fitzpatrick_group)}</td>"
            f"<td>{s.contour_iou_gain:.4f}</td>"
            f"<td>{s.radial_bulge_err_mm:.2f} mm</td>"
            f"<td>{s.volume_drift_pct:.2f}%</td>"
            f"<td>{s.vein_f1:.3f}</td>"
            f"<td>{s.sulcus_corr:.3f}</td>"
            f"<td>{sb}</td>"
            "</tr>"
        )
        cards.append(
            '<div class="macro-card">'
            f"<h4>{escape_html(s.scenario_id)} {sb}</h4>"
            '<div class="macro-pair">'
            f'<img src="{s.preview_vein_uri}" alt="Vein Displacement" />'
            f'<img src="{s.preview_sulcus_uri}" alt="Sulcus AO" />'
            "</div></div>"
        )
    body = (
        f"<h1>MuscleReconBench-v1 (SYN-RFC-0081) {badge}</h1>"
        '<div class="card">'
        f"<p>Mode: <b>{escape_html(mode)}</b> | Scenarios: <b>{len(scenarios)}</b> | "
        f"Fitzpatrick Vein F1 Spread: <b>{f1_spread:.4f}</b> (&le; {MAX_FITZPATRICK_F1_SPREAD:.2f}) | "
        f"Elapsed: <b>{elapsed_s:.2f}s</b></p>"
        "<table><thead><tr>"
        "<th>Scenario</th><th>Profile</th><th>Action</th><th>Fitzpatrick</th>"
        "<th>Contour IoU Gain</th><th>Bulge Error</th><th>Vol Drift</th>"
        "<th>Vein F1</th><th>Sulcus Corr</th><th>Gate</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        '<div class="card"><h2>Subdermal Vein Displacement &amp; Sulcus AO Maps</h2>'
        '<div class="macro-grid">' + "".join(cards) + "</div></div>"
    )
    extra_css = (
        ".macro-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }"
        ".macro-card { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; }"
        ".macro-pair { display: flex; gap: 8px; }"
        ".macro-pair img { width: 96px; height: 96px; image-rendering: pixelated; border-radius: 4px; }"
    )
    return render_html_document(
        "MuscleReconBench-v1 Dashboard (SYN-RFC-0081)", body, extra_css=extra_css
    )


def run_muscle_recon_bench(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    mode: Literal["fast", "replay"] = "fast",
) -> MuscleBenchReport:
    """Execute MuscleReconBench-v1 across all 8 scenarios and render zero-CDN HTML."""
    t0 = time.perf_counter()
    m_path = Path(manifest_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = json.loads(m_path.read_text(encoding="utf-8"))
    scenarios = [
        MuscleBenchScenario(
            scenario_id=str(item["scenario_id"]),
            body_profile=cast(BodyProfile, str(item["body_profile"])),
            action=cast(
                Literal["elbow_flex", "arm_raise", "squat", "forearm_grip"],
                str(item["action"]),
            ),
            fitzpatrick_group=cast(
                Literal["I-II", "III-IV", "V-VI"],
                str(item["fitzpatrick_group"]),
            ),
            skin_rgb=(
                float(item["skin_rgb"][0]),
                float(item["skin_rgb"][1]),
                float(item["skin_rgb"][2]),
            ),
            gt_bulge_mm=float(item["gt_bulge_mm"]),
            gt_radius_mm=float(item["gt_radius_mm"]),
        )
        for item in raw.get("scenarios", [])
    ]

    uv_res = 64 if mode == "fast" else 128
    j_pos, parents, _ = build_humanoid_rest_skeleton()
    n_joints = len(HUMANOID_SKELETON_SPEC)

    results: list[MuscleScenarioResult] = []
    f1_by_group: dict[str, list[float]] = {"I-II": [], "III-IV": [], "V-VI": []}

    for sc in scenarios:
        gt_fiber, orig, ins, tube_r = _scenario_fiber_spec(sc)
        rest_v, faces = _make_limb_tube(orig, ins, tube_r)
        rel_rots = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), (n_joints, 1))
        flx_rots = rel_rots.copy()
        axis_tuple: tuple[float, float, float] = (
            1.0 if gt_fiber.driver_axis == 0 else 0.0,
            1.0 if gt_fiber.driver_axis == 1 else 0.0,
            1.0 if gt_fiber.driver_axis == 2 else 0.0,
        )
        flx_rots[gt_fiber.driver_joint_index] = _quat_axis_angle_xyzw(
            axis_tuple, float(gt_fiber.activation_full_rad)
        )

        # Skin to the parent bone of the limb so LBS keeps cylinder local frame clean
        anchor_j = max(0, int(parents[gt_fiber.driver_joint_index]))
        sj = np.full((rest_v.shape[0], 1), anchor_j, dtype=np.int64)
        sw = np.ones((rest_v.shape[0], 1), dtype=np.float64)

        lbs_v = compute_lbs_mesh(rest_v, j_pos, parents, flx_rots, skin_joints=sj, skin_weights=sw)
        gt_def_v, _ = deform_vertices_multi_fiber(
            lbs_v,
            [gt_fiber],
            activations=[1.0],
            isovolumetric_compensation=True,
        )

        rel_uv, flx_uv, vasc_m, sulc_m, gt_vein, gt_sulcus = _synthesize_uv_and_gt_masks(
            sc.skin_rgb, uv_res
        )
        rel_obs = PoseMeshObservation(
            frame_index=0,
            vertices=rest_v,
            faces=faces,
            joint_rotations_xyzw=rel_rots,
            skin_joints=sj,
            skin_weights=sw,
            delit_uv_rgb=rel_uv,
            pose_label="relaxed",
        )
        flx_obs = PoseMeshObservation(
            frame_index=1,
            vertices=gt_def_v,
            faces=faces,
            joint_rotations_xyzw=flx_rots,
            skin_joints=sj,
            skin_weights=sw,
            delit_uv_rgb=flx_uv,
            pose_label="flexed",
        )
        init_fiber = gt_fiber.model_copy(
            update={"max_radial_bulge_mm": max(1.0, gt_fiber.max_radial_bulge_mm * 0.55)}
        )

        res = run_muscle_detail_recon(
            relaxed_obs=rel_obs,
            flexed_obs=flx_obs,
            initial_fibers=[init_fiber],
            vascular_band_mask=vasc_m,
            sulcus_band_mask=sulc_m,
            config=MuscleDetailReconConfig(
                character_id=sc.scenario_id,
                body_profile=sc.body_profile,
                commercial_only=True,
                strict_gate=False,
                uv_resolution=uv_res,
                fit_config=FiberFitConfig(max_iterations=24, damping_lambda=1e-3),
                output_dir=out_dir / sc.scenario_id,
            ),
        )
        bulge_err = float(res.fit_result.mean_radial_error_mm)
        vein_norm = res.bake_output.vein_displacement_mm / max(
            float(np.max(res.bake_output.vein_displacement_mm)), 1e-6
        )
        vein_f1 = _binary_f1(vein_norm, gt_vein, thr=0.18)
        sulcus_inv = np.clip(1.0 - res.bake_output.sulcus_ao_map, 0.0, 1.0)
        sulcus_corr = _pearson_corr(sulcus_inv, gt_sulcus)
        f1_by_group.setdefault(sc.fitzpatrick_group, []).append(vein_f1)

        vein_u8 = np.clip(
            np.round((res.bake_output.vein_displacement_mm / MAX_VEIN_HEIGHT_MM) * 255.0),
            0.0,
            255.0,
        ).astype(np.uint8)
        sulc_u8 = np.clip(np.round(res.bake_output.sulcus_ao_map * 255.0), 0.0, 255.0).astype(
            np.uint8
        )

        sc_viols = list(res.verification.violations)
        if bulge_err > 1.5:
            sc_viols.append(f"Radial bulge error {bulge_err:.3f} mm > 1.5 mm")
        if sulcus_corr < 0.50:
            sc_viols.append(f"Sulcus AO correlation {sulcus_corr:.3f} < 0.50")

        results.append(
            MuscleScenarioResult(
                scenario_id=sc.scenario_id,
                body_profile=sc.body_profile,
                action=sc.action,
                fitzpatrick_group=sc.fitzpatrick_group,
                passed=len(sc_viols) == 0 and res.verification.passed,
                contour_iou_gain=float(res.fit_result.contour_iou_gain),
                radial_bulge_err_mm=float(bulge_err),
                volume_drift_pct=float(res.fit_result.volume_drift_pct),
                vein_f1=float(vein_f1),
                sulcus_corr=float(sulcus_corr),
                max_vein_height_mm=float(np.max(res.bake_output.vein_displacement_mm)),
                violations=tuple(sc_viols),
                preview_vein_uri=png_data_uri(np.stack([vein_u8, vein_u8, vein_u8], axis=-1)),
                preview_sulcus_uri=png_data_uri(np.stack([sulc_u8, sulc_u8, sulc_u8], axis=-1)),
            )
        )

    means = [float(np.mean(v)) for v in f1_by_group.values() if v]
    f1_spread = float(max(means) - min(means)) if len(means) >= 2 else 0.0
    global_viols: list[str] = []
    if f1_spread > MAX_FITZPATRICK_F1_SPREAD:
        global_viols.append(
            f"NEG-MR05 violation: Fitzpatrick vein F1 spread {f1_spread:.4f} > {MAX_FITZPATRICK_F1_SPREAD:.2f}."
        )
    for r in results:
        if not r.passed:
            global_viols.append(f"Scenario {r.scenario_id} failed: {'; '.join(r.violations)}")

    elapsed = time.perf_counter() - t0
    overall_passed = len(global_viols) == 0 and len(results) == len(scenarios)

    html_path = out_dir / "muscle_recon_bench_dashboard.html"
    html_path.write_text(
        _render_dashboard_html(
            results, passed=overall_passed, f1_spread=f1_spread, elapsed_s=elapsed, mode=mode
        ),
        encoding="utf-8",
    )
    summary_path = out_dir / "summary.json"
    report = MuscleBenchReport(
        schema_version=str(raw.get("schema_version", "muscle_recon_bench.v1")),
        rfc_id="SYN-RFC-0081",
        mode=mode,
        passed=overall_passed,
        scenario_count=len(results),
        passed_count=sum(1 for r in results if r.passed),
        fitzpatrick_f1_spread=f1_spread,
        elapsed_seconds=elapsed,
        scenarios=tuple(results),
        violations=tuple(global_viols),
        html_report_path=str(html_path),
        summary_json_path=str(summary_path),
    )
    summary_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report
