# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""ExtremitySkinBench-v1 (SYN-RFC-0080): 12-case extremity skin/nail benchmark & zero-CDN HTML."""

from __future__ import annotations

import json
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
from synapse.recon.skin_detail.extremity_baker import (
    ExtremityBakeConfig,
    bake_extremity_skin_detail,
)
from synapse.recon.skin_detail.extremity_contracts import ExtremityDomain
from synapse.recon.skin_detail.extremity_ingest import (
    Foot24Landmarks,
    Hand21Landmarks,
    build_extremity_region_mask_atlases,
    canonical_foot_24_landmarks,
    canonical_hand_21_landmarks,
)
from synapse.recon.skin_detail.topology_guard import (
    JointLoopSpec,
    audit_extremity_joint_topology,
    default_foot_toe_joint_specs,
    default_full_hand_joint_specs,
)

__all__ = [
    "ExtremityBenchCase",
    "ExtremityBenchReport",
    "ExtremityCaseResult",
    "run_extremity_skin_bench",
]


@dataclass(frozen=True)
class ExtremityBenchCase:
    """Single manifest case in ExtremitySkinBench-v1."""

    case_id: str
    domain: ExtremityDomain
    side: Literal["l", "r"]
    fitzpatrick_group: Literal["I-II", "III-IV", "V-VI"]
    dorsal_rgb: tuple[float, float, float]
    palm_delta_rgb: tuple[float, float, float]
    displacement_max_mm: float


@dataclass(frozen=True)
class ExtremityCaseResult:
    """Per-case evaluation metrics for ExtremitySkinBench-v1."""

    case_id: str
    domain: ExtremityDomain
    side: Literal["l", "r"]
    fitzpatrick_group: str
    passed: bool
    topology_passed: bool
    dual_state_angle_deg: float
    glabrous_fuzz_mean: float
    callus_dorsum_roughness_delta: float
    delit_delta_e: float
    nail_normal_mean_z: float
    violations: tuple[str, ...]
    preview_normal_uri: str = ""
    preview_roughness_uri: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "domain": self.domain,
            "side": self.side,
            "fitzpatrick_group": self.fitzpatrick_group,
            "passed": self.passed,
            "topology_passed": self.topology_passed,
            "dual_state_angle_deg": round(self.dual_state_angle_deg, 4),
            "glabrous_fuzz_mean": round(self.glabrous_fuzz_mean, 5),
            "callus_dorsum_roughness_delta": round(self.callus_dorsum_roughness_delta, 4),
            "delit_delta_e": round(self.delit_delta_e, 4),
            "nail_normal_mean_z": round(self.nail_normal_mean_z, 4),
            "violations": list(self.violations),
        }


@dataclass(frozen=True)
class ExtremityBenchReport:
    """Aggregated report for ExtremitySkinBench-v1 (12 cases, NEG-EX01..07)."""

    schema_version: str
    rfc_id: str
    mode: Literal["fast", "replay"]
    passed: bool
    case_count: int
    passed_count: int
    fitzpatrick_delta_e_spread: float
    elapsed_seconds: float
    cases: tuple[ExtremityCaseResult, ...]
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
            "fitzpatrick_delta_e_spread": round(self.fitzpatrick_delta_e_spread, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "violations": list(self.violations),
            "html_report_path": self.html_report_path,
            "summary_json_path": self.summary_json_path,
            "cases": [c.to_dict() for c in self.cases],
        }


def _make_concentric_joint_mesh(
    joints: list[JointLoopSpec],
    *,
    loops_per_joint: int = 3,
    seg_count: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic clean manifold tube rings around every declared joint."""
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    offset = 0
    for j in joints:
        c = np.asarray(j.center_m, dtype=np.float64)
        axis = np.asarray(j.bone_axis, dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(axis[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        u = np.cross(axis, ref)
        u /= max(float(np.linalg.norm(u)), 1e-9)
        v = np.cross(axis, u)
        ring_offsets = np.linspace(-0.0025, 0.0025, loops_per_joint, dtype=np.float64)
        thetas = np.linspace(0.0, 2.0 * np.pi, seg_count, endpoint=False, dtype=np.float64)
        r = float(j.radius_m)
        ring_verts = []
        for dz in ring_offsets:
            for th in thetas:
                ring_verts.append(c + axis * dz + (u * np.cos(th) + v * np.sin(th)) * r)
        verts_list.append(np.asarray(ring_verts, dtype=np.float64))
        for ri in range(loops_per_joint - 1):
            for si in range(seg_count):
                s_next = (si + 1) % seg_count
                v0 = offset + ri * seg_count + si
                v1 = offset + ri * seg_count + s_next
                v2 = offset + (ri + 1) * seg_count + s_next
                v3 = offset + (ri + 1) * seg_count + si
                faces_list.append(np.array([v0, v1, v2, v3], dtype=np.int64))
        offset += loops_per_joint * seg_count
    return np.vstack(verts_list), np.vstack(faces_list)


def _synthesize_extremity_plates(
    case: ExtremityBenchCase,
    *,
    resolution: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate deterministic neutral/flexed extremity plates + ground-truth unlit albedo."""
    h = resolution
    w = resolution
    yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    rng = np.random.default_rng(seed)
    pores = rng.normal(0.0, 0.011, size=(h, w)).astype(np.float32)

    masks = build_extremity_region_mask_atlases(
        height=h, width=w, domain=case.domain, side=case.side
    )
    dors = np.asarray(case.dorsal_rgb, dtype=np.float32)[None, None, :]
    palm_boost = np.asarray(case.palm_delta_rgb, dtype=np.float32)[None, None, :]
    gt_albedo = np.clip(dors + palm_boost * masks.glabrous_mask[..., None], 0.05, 0.92)

    neu_folds = -0.04 * np.cos(18.0 * np.pi * yy) * np.exp(
        -0.5 * ((yy - 0.38) / 0.16) ** 2
    ) - 0.04 * np.cos(20.0 * np.pi * yy) * np.exp(-0.5 * ((yy - 0.68) / 0.14) ** 2)
    flx_folds = (
        -0.25 * (np.sin(24.0 * np.pi * yy) ** 2) * np.exp(-0.5 * ((yy - 0.35) / 0.22) ** 2)
        - 0.24 * (np.sin(26.0 * np.pi * yy) ** 2) * np.exp(-0.5 * ((yy - 0.72) / 0.18) ** 2)
        + 0.18 * (np.cos(10.0 * np.pi * xx) ** 2) * np.exp(-0.5 * ((yy - 0.52) / 0.20) ** 2)
    )
    light = 0.91 + 0.18 * xx
    neu_rgb = np.clip((gt_albedo + (neu_folds + pores)[..., None]) * light[..., None], 0.02, 0.98)
    flx_rgb = np.clip(
        (gt_albedo + (flx_folds + pores * 0.7)[..., None]) * light[..., None], 0.02, 0.98
    )
    return neu_rgb.astype(np.float32), flx_rgb.astype(np.float32), gt_albedo.astype(np.float32)


def _load_cases(manifest_path: Path) -> tuple[dict[str, Any], list[ExtremityBenchCase]]:
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases: list[ExtremityBenchCase] = []
    for item in raw.get("cases", []):
        d_rgb = item["dorsal_rgb"]
        p_rgb = item["palm_delta_rgb"]
        cases.append(
            ExtremityBenchCase(
                case_id=str(item["case_id"]),
                domain=cast(ExtremityDomain, str(item["domain"])),
                side=cast(Literal["l", "r"], str(item["side"])),
                fitzpatrick_group=cast(
                    Literal["I-II", "III-IV", "V-VI"], str(item["fitzpatrick_group"])
                ),
                dorsal_rgb=(float(d_rgb[0]), float(d_rgb[1]), float(d_rgb[2])),
                palm_delta_rgb=(float(p_rgb[0]), float(p_rgb[1]), float(p_rgb[2])),
                displacement_max_mm=float(item["displacement_max_mm"]),
            )
        )
    return raw, cases


def _render_dashboard_html(
    report_cases: list[ExtremityCaseResult],
    *,
    passed: bool,
    spread: float,
    elapsed_s: float,
    mode: str,
) -> str:
    badge = render_status_badge("PASS" if passed else "FAIL", state="pass" if passed else "fail")
    rows_html: list[str] = []
    cards_html: list[str] = []
    for c in report_cases:
        c_badge = render_status_badge(
            "PASS" if c.passed else "FAIL", state="pass" if c.passed else "fail"
        )
        rows_html.append(
            "<tr>"
            f"<td>{escape_html(c.case_id)}</td>"
            f"<td>{escape_html(c.domain)} ({escape_html(c.side)})</td>"
            f"<td>{escape_html(c.fitzpatrick_group)}</td>"
            f"<td>{c.dual_state_angle_deg:.2f}&deg;</td>"
            f"<td>{c.glabrous_fuzz_mean:.4f}</td>"
            f"<td>{c.callus_dorsum_roughness_delta:.3f}</td>"
            f"<td>{c.delit_delta_e:.2f}</td>"
            f"<td>{c.nail_normal_mean_z:.4f}</td>"
            f"<td>{c_badge}</td>"
            "</tr>"
        )
        cards_html.append(
            '<div class="macro-card">'
            f"<h4>{escape_html(c.case_id)} {c_badge}</h4>"
            '<div class="macro-pair">'
            f'<img src="{c.preview_normal_uri}" alt="Compress Normal 4x" />'
            f'<img src="{c.preview_roughness_uri}" alt="Roughness 4x" />'
            "</div></div>"
        )
    body = (
        f"<h1>ExtremitySkinBench-v1 (SYN-RFC-0080) {badge}</h1>"
        '<div class="card">'
        f"<p>Mode: <b>{escape_html(mode)}</b> | Cases: <b>{len(report_cases)}</b> | "
        f"Fitzpatrick &Delta;E Spread: <b>{spread:.3f}</b> (&le; 1.50) | "
        f"Elapsed: <b>{elapsed_s:.2f}s</b></p>"
        "<table><thead><tr>"
        "<th>Case</th><th>Domain</th><th>Fitzpatrick</th><th>Dual-State &Delta;&theta;</th>"
        "<th>Glabrous Fuzz</th><th>Callus &Delta;Rough</th><th>Delit &Delta;E</th>"
        "<th>Nail Z-mean</th><th>Gate</th>"
        "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div>"
        '<div class="card"><h2>4&times; Macro Normal &amp; Roughness Inspection</h2>'
        '<div class="macro-grid">' + "".join(cards_html) + "</div></div>"
    )
    extra_css = (
        ".macro-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }"
        ".macro-card { background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px; }"
        ".macro-pair { display: flex; gap: 8px; }"
        ".macro-pair img { width: 96px; height: 96px; image-rendering: pixelated; border-radius: 4px; }"
    )
    return render_html_document(
        "ExtremitySkinBench-v1 Dashboard (SYN-RFC-0080)", body, extra_css=extra_css
    )


def run_extremity_skin_bench(
    manifest_path: str | Path,
    output_dir: str | Path,
    *,
    mode: Literal["fast", "replay"] = "fast",
) -> ExtremityBenchReport:
    """Execute ExtremitySkinBench-v1 across all 12 manifest cases and render zero-CDN HTML."""
    t0 = time.perf_counter()
    m_path = Path(manifest_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_manifest, cases = _load_cases(m_path)
    gates = raw_manifest.get("gates", {})
    max_spread = float(gates.get("max_fitzpatrick_delta_e_spread", 1.5))
    resolution = 64 if mode == "fast" else 128

    results: list[ExtremityCaseResult] = []
    group_delta_e: dict[str, list[float]] = {"I-II": [], "III-IV": [], "V-VI": []}

    for idx, case in enumerate(cases):
        neu, flx, gt = _synthesize_extremity_plates(case, resolution=resolution, seed=800 + idx)
        neu_lm: Hand21Landmarks | Foot24Landmarks
        flx_lm: Hand21Landmarks | Foot24Landmarks
        if case.domain == "hand_full":
            neu_lm = canonical_hand_21_landmarks(case.side, "neutral")
            flx_lm = canonical_hand_21_landmarks(case.side, "flexed")
            joints = default_full_hand_joint_specs(case.side)
        else:
            neu_lm = canonical_foot_24_landmarks(case.side, "neutral")
            flx_lm = canonical_foot_24_landmarks(case.side, "flexed")
            joints = default_foot_toe_joint_specs(case.side)

        verts, faces = _make_concentric_joint_mesh(joints, loops_per_joint=3)
        topo_rep = audit_extremity_joint_topology(vertices=verts, faces=faces, joints=joints)

        bake_res = bake_extremity_skin_detail(
            neutral_plate_rgb=neu,
            flexed_plate_rgb=flx,
            output_dir=out_dir / case.case_id,
            config=ExtremityBakeConfig(
                anatomical_domain=case.domain,
                side=case.side,
                displacement_max_mm=case.displacement_max_mm,
            ),
            neutral_landmarks=neu_lm,
            flexed_landmarks=flx_lm,
            reference_albedo_rgb01=gt,
        )
        ver = bake_res.verification
        all_viols = list(topo_rep.violations) + list(ver.violations)
        case_pass = bool(topo_rep.passed and ver.passed)
        delit_de = float(ver.delit_delta_e00 or 0.0)
        group_delta_e.setdefault(case.fitzpatrick_group, []).append(delit_de)

        nrm_u8 = np.round(np.clip(bake_res.compress_normal * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(
            np.uint8
        )
        rgh_u8 = np.round(np.clip(bake_res.roughness_map, 0.0, 1.0) * 255.0).astype(np.uint8)
        rgh_rgb = np.stack([rgh_u8, rgh_u8, rgh_u8], axis=-1)

        results.append(
            ExtremityCaseResult(
                case_id=case.case_id,
                domain=case.domain,
                side=case.side,
                fitzpatrick_group=case.fitzpatrick_group,
                passed=case_pass,
                topology_passed=topo_rep.passed,
                dual_state_angle_deg=float(ver.dual_state_mean_angle_deg),
                glabrous_fuzz_mean=float(ver.glabrous_fuzz_mean or 0.0),
                callus_dorsum_roughness_delta=float(ver.callus_dorsum_roughness_delta or 0.0),
                delit_delta_e=delit_de,
                nail_normal_mean_z=float(ver.nail_normal_mean_z or 0.0),
                violations=tuple(all_viols),
                preview_normal_uri=png_data_uri(nrm_u8),
                preview_roughness_uri=png_data_uri(rgh_rgb),
            )
        )

    means = [float(np.mean(vals)) for vals in group_delta_e.values() if vals]
    spread = float(max(means) - min(means)) if len(means) >= 2 else 0.0
    global_viols: list[str] = []
    if spread > max_spread:
        global_viols.append(
            f"NEG-EX05 violation: Fitzpatrick deltaE spread {spread:.3f} > {max_spread:.3f}."
        )
    for r in results:
        if not r.passed:
            global_viols.append(f"Case {r.case_id} failed: {'; '.join(r.violations)}")

    elapsed = time.perf_counter() - t0
    overall_passed = len(global_viols) == 0 and len(results) == len(cases)

    html_path = out_dir / "extremity_skin_bench_dashboard.html"
    html_path.write_text(
        _render_dashboard_html(
            results, passed=overall_passed, spread=spread, elapsed_s=elapsed, mode=mode
        ),
        encoding="utf-8",
    )
    summary_path = out_dir / "summary.json"
    report = ExtremityBenchReport(
        schema_version=str(raw_manifest.get("schema_version", "extremity_skin_bench.v1")),
        rfc_id="SYN-RFC-0080",
        mode=mode,
        passed=overall_passed,
        case_count=len(results),
        passed_count=sum(1 for r in results if r.passed),
        fitzpatrick_delta_e_spread=spread,
        elapsed_seconds=elapsed,
        cases=tuple(results),
        violations=tuple(global_viols),
        html_report_path=str(html_path),
        summary_json_path=str(summary_path),
    )
    summary_path.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return report
