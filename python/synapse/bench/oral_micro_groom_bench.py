# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""OralMicroGroomBench-v1 (SYN-RFC-0082): 12-case FACS12/ear/oral/3D-groom bench & HTML."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from synapse.errors import ContentPolicyViolationError, ContractValidationError
from synapse.io.report_kit import (
    escape_html,
    png_data_uri,
    render_html_document,
    render_status_badge,
)
from synapse.recon.domains.micro_groom import (
    reconstruct_beard_strands,
    reconstruct_body_vellus_and_terminal_hair,
    reconstruct_eyebrow_strands,
    reconstruct_eyelash_strands,
    verify_micro_groom_bundle,
)
from synapse.recon.domains.micro_groom_compliance import ModestyBaseLayerGuard
from synapse.recon.face_tex.auricular_fit import (
    AuricularLandmarks20,
    bake_auricular_ray_thickness,
    refine_auricular_cartilage,
    verify_auricular_thickness,
)
from synapse.recon.face_tex.facs12_wrinkles import (
    extract_facs12_wrinkles,
    extract_lip_micro_detail,
)
from synapse.recon.face_tex.oral_recon import reconstruct_oral_cavity, verify_oral_subpack
from synapse.recon.face_tex.schemas import FaceKeyframe
from synapse.recon.face_tex.topology import build_canonical_head_template

__all__ = [
    "OralMicroGroomBenchCase",
    "OralMicroGroomBenchReport",
    "OralMicroGroomCaseResult",
    "run_oral_micro_groom_bench",
]


@dataclass(frozen=True)
class OralMicroGroomBenchCase:
    """Single case entry in OralMicroGroomBench-v1 (12 cases total)."""

    case_id: str
    domain: Literal["facs12_lips", "auricular", "oral", "micro_groom"]
    fitzpatrick_group: Literal["I-II", "III-IV", "V-VI"]
    skin_rgb: tuple[float, float, float]
    age_years: float = 35.0
    yaw_deg: float = 60.0


@dataclass(frozen=True)
class OralMicroGroomCaseResult:
    """Per-case evaluation metrics for OralMicroGroomBench-v1."""

    case_id: str
    domain: str
    fitzpatrick_group: str
    passed: bool
    primary_metric_name: str
    primary_metric_value: float
    fairness_proxy_score: float
    violations: tuple[str, ...]
    preview_uri: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "domain": self.domain,
            "fitzpatrick_group": self.fitzpatrick_group,
            "passed": self.passed,
            "primary_metric_name": self.primary_metric_name,
            "primary_metric_value": round(self.primary_metric_value, 4),
            "fairness_proxy_score": round(self.fairness_proxy_score, 4),
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class OralMicroGroomBenchReport:
    """Aggregated report for OralMicroGroomBench-v1 (12 cases, NEG-OG01..08)."""

    schema_version: str
    rfc_id: str
    mode: Literal["fast", "replay"]
    passed: bool
    case_count: int
    passed_count: int
    fitzpatrick_spread: float
    modesty_guard_blocked_probe: bool
    elapsed_seconds: float
    cases: tuple[OralMicroGroomCaseResult, ...]
    violations: tuple[str, ...]
    html_report_path: str
    summary_json_path: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "rfc_id": self.rfc_id,
            "mode": self.mode,
            "passed": self.passed,
            "case_count": self.case_count,
            "passed_count": self.passed_count,
            "fitzpatrick_spread": round(self.fitzpatrick_spread, 4),
            "modesty_guard_blocked_probe": self.modesty_guard_blocked_probe,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "violations": list(self.violations),
            "html_report_path": self.html_report_path,
            "summary_json_path": self.summary_json_path,
            "cases": [c.to_dict() for c in self.cases],
        }


def _build_closed_box(
    center: tuple[float, float, float],
    half_extents: tuple[float, float, float],
    uv_box: tuple[float, float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = half_extents
    u0, u1, v0, v1 = uv_box
    verts = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [
            [4, 5, 6],
            [4, 6, 7],
            [1, 0, 3],
            [1, 3, 2],
            [5, 1, 2],
            [5, 2, 6],
            [0, 4, 7],
            [0, 7, 3],
            [7, 6, 2],
            [7, 2, 3],
            [0, 1, 5],
            [0, 5, 4],
        ],
        dtype=np.int32,
    )
    uvs = np.array(
        [
            [u0, v0],
            [u1, v0],
            [u1, v1],
            [u0, v1],
            [u0, v0],
            [u1, v0],
            [u1, v1],
            [u0, v1],
        ],
        dtype=np.float32,
    )
    return verts, faces, uvs


def _eval_facs12_case(case: OralMicroGroomBenchCase, res: int) -> OralMicroGroomCaseResult:
    base = np.asarray(case.skin_rgb, dtype=np.float32)[None, None, :]
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        np.linspace(0.0, 1.0, res, dtype=np.float32),
        indexing="ij",
    )
    plate = np.clip(
        base
        * (1.0 + 0.05 * np.sin(18.0 * np.pi * xx)[..., None] * np.sin(8.0 * np.pi * yy)[..., None]),
        0.02,
        0.98,
    ).astype(np.float32)
    bank = extract_facs12_wrinkles(plate, age_years=case.age_years)
    lips = extract_lip_micro_detail(plate)
    viols: list[str] = []
    if len(bank.tension_weights) != 12:
        viols.append(f"Expected 12 FACS zones, got {len(bank.tension_weights)}")
    lip_max = float(np.max(lips.lip_displacement_mm))
    if lip_max > 0.6001:
        viols.append(f"Lip displacement {lip_max:.3f} mm > 0.6 mm")
    if lips.inner_wetness_mean <= lips.outer_wetness_mean:
        viols.append("Lip wetness not increasing from outer dry to inner mucosa")
    wet_u8 = np.clip(np.round(lips.lip_wetness_mask * 255.0), 0.0, 255.0).astype(np.uint8)
    uri = png_data_uri(np.stack([wet_u8, wet_u8, wet_u8], axis=-1))
    return OralMicroGroomCaseResult(
        case_id=case.case_id,
        domain=case.domain,
        fitzpatrick_group=case.fitzpatrick_group,
        passed=len(viols) == 0,
        primary_metric_name="lip_wetness_delta",
        primary_metric_value=float(lips.inner_wetness_mean - lips.outer_wetness_mean),
        fairness_proxy_score=float(lips.inner_wetness_mean - lips.outer_wetness_mean),
        violations=tuple(viols),
        preview_uri=uri,
    )


def _eval_auricular_case(case: OralMicroGroomBenchCase, res: int) -> OralMicroGroomCaseResult:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=16, lon_steps=20)
    ear_mask = (np.abs(tpl.vertices[:, 0]) > 0.068) & (np.abs(tpl.vertices[:, 1]) < 0.035)
    ear_pts = tpl.vertices[ear_mask & (tpl.vertices[:, 0] > 0.0)]
    pick_idx = np.linspace(0, max(ear_pts.shape[0] - 1, 0), 20).astype(np.int64)
    target_3d = ear_pts[pick_idx].copy()
    target_3d[:, 0] += 0.004
    obs = AuricularLandmarks20(
        side="left",
        points_2d=np.linspace(10.0, 50.0, 40, dtype=np.float32).reshape(20, 2),
        points_3d=target_3d,
        yaw_deg=case.yaw_deg,
    )
    fit_res = refine_auricular_cartilage(tpl.vertices, tpl.faces, ear_mask, [obs])

    v_cr, f_cr, uv_cr = _build_closed_box(
        (0.0, 0.0, 0.0), (0.08, 0.10, 0.085), (0.35, 0.65, 0.35, 0.75)
    )
    v_el, f_el, uv_el = _build_closed_box(
        (-0.095, 0.0, 0.0), (0.012, 0.032, 0.003), (0.05, 0.25, 0.35, 0.70)
    )
    v_er, f_er, uv_er = _build_closed_box(
        (0.095, 0.0, 0.0), (0.012, 0.032, 0.003), (0.75, 0.95, 0.35, 0.70)
    )
    verts = np.concatenate([v_cr, v_el, v_er], axis=0)
    faces = np.concatenate([f_cr, f_el + 8, f_er + 16], axis=0)
    uvs = np.concatenate([uv_cr, uv_el, uv_er], axis=0)
    yy, xx = np.meshgrid(np.linspace(0, 1, res), np.linspace(0, 1, res), indexing="ij")
    ear_uv = (
        (((xx >= 0.06) & (xx <= 0.24)) | ((xx >= 0.76) & (xx <= 0.94)))
        & (yy >= 0.36)
        & (yy <= 0.69)
    ).astype(np.float32)
    cran_uv = ((xx >= 0.38) & (xx <= 0.62) & (yy >= 0.38) & (yy <= 0.72)).astype(np.float32)

    baked = bake_auricular_ray_thickness(
        verts,
        faces,
        uvs,
        resolution=res,
        rays_per_texel=8,
        ear_uv_mask=ear_uv,
        cranial_uv_mask=cran_uv,
    )
    ver = verify_auricular_thickness(
        baked.thickness_map, ear_uv_mask=ear_uv, cranial_uv_mask=cran_uv
    )
    viols: list[str] = []
    if not fit_res.triggered or fit_res.max_non_ear_displacement_m > 1e-7:
        viols.append("Auricular refinement failed trigger or non-ear zero displacement")
    if not bool(ver.get("passed", False)):
        viols.append("NEG-OG03 auricular thickness contrast failed")

    t_u8 = np.clip(np.round(baked.thickness_map * 255.0), 0.0, 255.0).astype(np.uint8)
    uri = png_data_uri(np.stack([t_u8, t_u8, t_u8], axis=-1))
    contrast = float(ver.get("contrast", 0.0))
    return OralMicroGroomCaseResult(
        case_id=case.case_id,
        domain=case.domain,
        fitzpatrick_group=case.fitzpatrick_group,
        passed=len(viols) == 0,
        primary_metric_name="ear_cranial_thickness_contrast",
        primary_metric_value=contrast,
        fairness_proxy_score=contrast,
        violations=tuple(viols),
        preview_uri=uri,
    )


def _eval_oral_case(case: OralMicroGroomBenchCase, res: int) -> OralMicroGroomCaseResult:
    h_img, w_img = 128, 128
    img = np.full((h_img, w_img, 3), case.skin_rgb, dtype=np.float32)
    pm = np.ones((h_img, w_img), dtype=np.uint8)
    y0, y1, x0, x1 = 76, 96, 44, 84
    pm[y0:y1, x0:x1] = 11
    img[y0 : y0 + 5, x0:x1] = [0.64, 0.30, 0.32]
    img[y0 + 5 : y0 + 13, x0 + 2 : x1 - 2] = [0.89, 0.86, 0.80]
    img[y0 + 13 : y1, x0 + 4 : x1 - 4] = [0.60, 0.25, 0.28]
    lmk = np.full((68, 2), [64.0, 64.0], dtype=np.float32)
    lmk[60:64] = [[44, 86], [56, 76], [64, 76], [72, 76]]
    lmk[64:68] = [[84, 86], [72, 96], [64, 96], [56, 96]]
    kf = FaceKeyframe(
        frame_index=0,
        image_linear=img,
        landmarks_2d=lmk,
        parsing_mask=pm,
        clean_skin_mask=(pm == 1).astype(np.float32),
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
        sharpness_score=0.08,
        visibility_score=0.95,
        expression_magnitude=0.7,
    )
    subpack = reconstruct_oral_cavity([kf], resolution=res)
    ver = verify_oral_subpack(subpack)
    viols: list[str] = []
    if not bool(ver.get("passed", False)):
        viols.append("NEG-OG01/02 oral verification failed")
    lum_gap = float(ver.get("tooth_enamel_luminance", 0.0)) - float(
        ver.get("gum_mucosa_luminance", 0.0)
    )
    en_u8 = np.clip(np.round(subpack.udim_1006_tooth_enamel_albedo * 255.0), 0.0, 255.0).astype(
        np.uint8
    )
    uri = png_data_uri(en_u8)
    return OralMicroGroomCaseResult(
        case_id=case.case_id,
        domain=case.domain,
        fitzpatrick_group=case.fitzpatrick_group,
        passed=len(viols) == 0,
        primary_metric_name="enamel_gum_lum_gap",
        primary_metric_value=lum_gap,
        fairness_proxy_score=lum_gap,
        violations=tuple(viols),
        preview_uri=uri,
    )


def _eval_micro_groom_case(case: OralMicroGroomBenchCase, res: int) -> OralMicroGroomCaseResult:
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=16, lon_steps=20)
    guard = ModestyBaseLayerGuard(compliance_scope="commercial_general")
    eb = reconstruct_eyebrow_strands(tpl.vertices, tpl.faces, tpl.uvs, strand_count=96)
    el = reconstruct_eyelash_strands(tpl.vertices, tpl.faces, tpl.uvs, strands_per_eye=48)
    beard_grad = {
        cat: reconstruct_beard_strands(
            tpl.vertices, tpl.faces, tpl.uvs, category_override=cat, max_full_beard_strands=160
        )
        for cat in ("clean_shaven", "light_stubble", "medium_beard", "full_beard")
    }
    body_res = reconstruct_body_vellus_and_terminal_hair(
        tpl.vertices,
        tpl.faces,
        tpl.uvs,
        terminal_regions=("forearm", "calf"),
        resolution=res,
        vellus_strand_count=64,
        terminal_strands_per_region=40,
        guard=guard,
        commercial_only=True,
    )
    ver_el = verify_micro_groom_bundle(
        el,
        skin_vertices=tpl.vertices,
        skin_faces=tpl.faces,
        eyeball_centers=((-0.031, 0.02, 0.068), (0.031, 0.02, 0.068)),
        beard_gradient_bundles=beard_grad,
        guard=guard,
        commercial_only=True,
    )
    ver_eb = verify_micro_groom_bundle(
        eb,
        skin_vertices=tpl.vertices,
        skin_faces=tpl.faces,
        guard=guard,
        commercial_only=True,
    )
    viols: list[str] = []
    if not bool(ver_el.get("passed", False)):
        viols.append(f"NEG-OG04/05 eyelash/beard check failed: {ver_el}")
    if not bool(ver_eb.get("passed", False)):
        viols.append(f"NEG-OG04 eyebrow root adhesion failed: {ver_eb}")
    if body_res.vellus_bundle.melanin > 0.12:
        viols.append("Vellus melanin exceeded 0.12")
    fuzz_u8 = np.clip(np.round(body_res.fuzz_mask * 255.0), 0.0, 255.0).astype(np.uint8)
    uri = png_data_uri(np.stack([fuzz_u8, fuzz_u8, fuzz_u8], axis=-1))
    adhesion = float(ver_el.get("root_adhesion_ratio", 1.0))
    return OralMicroGroomCaseResult(
        case_id=case.case_id,
        domain=case.domain,
        fitzpatrick_group=case.fitzpatrick_group,
        passed=len(viols) == 0,
        primary_metric_name="root_adhesion_ratio",
        primary_metric_value=adhesion,
        fairness_proxy_score=adhesion,
        violations=tuple(viols),
        preview_uri=uri,
    )


def _probe_modesty_guard_firewall() -> bool:
    """Confirm NEG-OG06 Stage-0 ModestyBaseLayerGuard strictly rejects protected UV overlap."""
    guard = ModestyBaseLayerGuard(compliance_scope="commercial_general")
    bad_mask = np.ones((64, 64), dtype=np.float32)
    try:
        guard.enforce_stage0_mask_guard(bad_mask, region_name="probe_full_uv")
    except (ContentPolicyViolationError, ContractValidationError):
        return True
    return False


def _render_dashboard_html(
    cases: list[OralMicroGroomCaseResult],
    *,
    passed: bool,
    spread: float,
    modesty_blocked: bool,
    elapsed_s: float,
    mode: str,
) -> str:
    badge = render_status_badge("PASS" if passed else "FAIL", state="pass" if passed else "fail")
    mod_badge = render_status_badge(
        "BLOCKED (NEG-OG06 OK)" if modesty_blocked else "ESCAPED (FAIL)",
        state="pass" if modesty_blocked else "fail",
    )
    rows: list[str] = []
    cards: list[str] = []
    for c in cases:
        cb = render_status_badge(
            "PASS" if c.passed else "FAIL", state="pass" if c.passed else "fail"
        )
        rows.append(
            "<tr>"
            f"<td>{escape_html(c.case_id)}</td>"
            f"<td>{escape_html(c.domain)}</td>"
            f"<td>{escape_html(c.fitzpatrick_group)}</td>"
            f"<td>{escape_html(c.primary_metric_name)}</td>"
            f"<td>{c.primary_metric_value:.4f}</td>"
            f"<td>{cb}</td>"
            "</tr>"
        )
        cards.append(
            '<div class="macro-card">'
            f"<h4>{escape_html(c.case_id)} {cb}</h4>"
            f'<img src="{c.preview_uri}" alt="{escape_html(c.domain)}" />'
            "</div>"
        )
    body = (
        f"<h1>OralMicroGroomBench-v1 (SYN-RFC-0082) {badge}</h1>"
        '<div class="card">'
        f"<p>Mode: <b>{escape_html(mode)}</b> | Cases: <b>{len(cases)}</b> | "
        f"Fitzpatrick Fairness Spread: <b>{spread:.4f}</b> (&le; 0.08) | "
        f"ModestyBaseLayerGuard Probe: {mod_badge} | Elapsed: <b>{elapsed_s:.2f}s</b></p>"
        "<table><thead><tr>"
        "<th>Case</th><th>Domain</th><th>Fitzpatrick</th><th>Primary Metric</th><th>Value</th><th>Gate</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
        '<div class="card"><h2>Domain Inspection Snapshots</h2>'
        '<div class="macro-grid">' + "".join(cards) + "</div></div>"
    )
    extra_css = (
        ".macro-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; }"
        ".macro-card { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; }"
        ".macro-card img { width: 96px; height: 96px; image-rendering: pixelated; border-radius: 4px; }"
    )
    return render_html_document(
        "OralMicroGroomBench-v1 Dashboard (SYN-RFC-0082)", body, extra_css=extra_css
    )


def run_oral_micro_groom_bench(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    mode: Literal["fast", "replay"] = "fast",
) -> OralMicroGroomBenchReport:
    """Execute OralMicroGroomBench-v1 across all 12 cases and render zero-CDN HTML."""
    t0 = time.perf_counter()
    m_path = Path(manifest_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = json.loads(m_path.read_text(encoding="utf-8"))
    cases = [
        OralMicroGroomBenchCase(
            case_id=str(item["case_id"]),
            domain=cast(
                Literal["facs12_lips", "auricular", "oral", "micro_groom"],
                str(item["domain"]),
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
            age_years=float(item.get("age_years", 35.0)),
            yaw_deg=float(item.get("yaw_deg", 60.0)),
        )
        for item in raw.get("cases", [])
    ]

    res = 32 if mode == "fast" else 64
    results: list[OralMicroGroomCaseResult] = []
    domain_scores: dict[str, dict[str, list[float]]] = {}

    for c in cases:
        if c.domain == "facs12_lips":
            r = _eval_facs12_case(c, res)
        elif c.domain == "auricular":
            r = _eval_auricular_case(c, res)
        elif c.domain == "oral":
            r = _eval_oral_case(c, res)
        else:
            r = _eval_micro_groom_case(c, res)
        results.append(r)
        domain_scores.setdefault(c.domain, {}).setdefault(c.fitzpatrick_group, []).append(
            r.fairness_proxy_score
        )

    spreads: list[float] = []
    for by_grp in domain_scores.values():
        means = [float(np.mean(vs)) for vs in by_grp.values() if vs]
        if len(means) >= 2:
            spreads.append(float(max(means) - min(means)))
    max_spread = max(spreads) if spreads else 0.0

    modesty_blocked = _probe_modesty_guard_firewall()
    global_viols: list[str] = []
    if not modesty_blocked:
        global_viols.append(
            "NEG-OG06 violation: ModestyBaseLayerGuard failed to block overlap probe."
        )
    if max_spread > 0.08:
        global_viols.append(
            f"NEG-OG07 violation: Fitzpatrick cross-group spread {max_spread:.4f} > 0.08."
        )
    for r in results:
        if not r.passed:
            global_viols.append(f"Case {r.case_id} failed: {'; '.join(r.violations)}")

    elapsed = time.perf_counter() - t0
    overall_passed = len(global_viols) == 0 and len(results) == len(cases)

    html_path = out_dir / "oral_micro_groom_bench_dashboard.html"
    html_path.write_text(
        _render_dashboard_html(
            results,
            passed=overall_passed,
            spread=max_spread,
            modesty_blocked=modesty_blocked,
            elapsed_s=elapsed,
            mode=mode,
        ),
        encoding="utf-8",
    )
    summary_path = out_dir / "summary.json"
    report = OralMicroGroomBenchReport(
        schema_version=str(raw.get("schema_version", "oral_micro_groom_bench.v1")),
        rfc_id="SYN-RFC-0082",
        mode=mode,
        passed=overall_passed,
        case_count=len(results),
        passed_count=sum(1 for r in results if r.passed),
        fitzpatrick_spread=max_spread,
        modesty_guard_blocked_probe=modesty_blocked,
        elapsed_seconds=elapsed,
        cases=tuple(results),
        violations=tuple(global_viols),
        html_report_path=str(html_path),
        summary_json_path=str(summary_path),
    )
    summary_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report
