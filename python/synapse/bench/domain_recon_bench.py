"""Multi-domain 3D reconstruction benchmark runner, procedural GT factory & HTML report.

Extends ``ReconBench-v1`` (``SYN-RFC-0071``) with domain-specific benchmark suites for
``hair_groom``, ``apparel``, ``footwear``, and ``jewelry`` (``DESIGN-RECON-DOMAIN-UNIFIED-v1``).
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError, ExitCode
from synapse.recon.domains import (
    APPAREL_OPENPBR_PRESETS,
    DEFAULT_MARSCHNER_HAIR_PBR,
    FOOTWEAR_OPENPBR_DEFAULTS,
    JEWELRY_OPENPBR_DEFAULTS,
    AssetDomain,
    AssetReconSpec,
    BodyProxyGeometry,
    DomainReconContext,
    DomainRunResult,
    PartGeometry,
    StrandCurveBundle,
    mirror_mesh_x,
    run_domain_recon_pipeline,
)

# ---------------------------------------------------------------------------
# Procedural Domain GT & Proxy Factory (Deterministic CPU Fixtures)
# ---------------------------------------------------------------------------


def _make_uv_sphere(
    center: tuple[float, float, float],
    radius: float,
    *,
    n_lat: int = 12,
    n_lon: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    verts: list[list[float]] = [[cx, cy + radius, cz]]
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        y = cy + radius * math.cos(phi)
        r = radius * math.sin(phi)
        for j in range(n_lon):
            theta = 2.0 * math.pi * j / n_lon
            verts.append([cx + r * math.cos(theta), y, cz + r * math.sin(theta)])
    verts.append([cx, cy - radius, cz])
    v = np.asarray(verts, dtype=np.float64)
    faces: list[list[int]] = []
    # Top cap
    for j in range(n_lon):
        nxt = (j + 1) % n_lon
        faces.append([0, 1 + nxt, 1 + j])
    # Middle rings
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            nxt = (j + 1) % n_lon
            faces.append([row0 + j, row0 + nxt, row1 + j])
            faces.append([row0 + nxt, row1 + nxt, row1 + j])
    # Bottom cap
    south = len(v) - 1
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        nxt = (j + 1) % n_lon
        faces.append([south, last_row + j, last_row + nxt])
    return v, np.asarray(faces, dtype=np.int64)


def _make_open_cylinder(
    radius: float,
    height: float,
    *,
    y_bottom: float = 0.0,
    n_seg: int = 24,
    n_rings: int = 8,
    flare_bottom: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build an open thin-shell cylinder (top & bottom boundary loops strictly preserved)."""
    verts: list[list[float]] = []
    for i in range(n_rings + 1):
        t = i / n_rings
        y = y_bottom + t * height
        r = radius * (flare_bottom * (1.0 - t) + 1.0 * t)
        for j in range(n_seg):
            theta = 2.0 * math.pi * j / n_seg
            verts.append([r * math.cos(theta), y, r * math.sin(theta)])
    faces: list[list[int]] = []
    for i in range(n_rings):
        r0 = i * n_seg
        r1 = (i + 1) * n_seg
        for j in range(n_seg):
            nxt = (j + 1) % n_seg
            faces.append([r0 + j, r0 + nxt, r1 + j])
            faces.append([r0 + nxt, r1 + nxt, r1 + j])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_torus(
    major_r: float,
    minor_r: float,
    *,
    n_major: int = 28,
    n_minor: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight genus-1 torus in XZ plane (rings, bangles, chain links)."""
    verts: list[list[float]] = []
    for i in range(n_major):
        u = 2.0 * math.pi * i / n_major
        cu, su = math.cos(u), math.sin(u)
        for j in range(n_minor):
            v_ang = 2.0 * math.pi * j / n_minor
            cv, sv = math.cos(v_ang), math.sin(v_ang)
            r = major_r + minor_r * cv
            verts.append([r * cu, minor_r * sv, r * su])
    faces: list[list[int]] = []
    for i in range(n_major):
        ni = (i + 1) % n_major
        for j in range(n_minor):
            nj = (j + 1) % n_minor
            a = i * n_minor + j
            b = ni * n_minor + j
            c = ni * n_minor + nj
            d = i * n_minor + nj
            faces.append([a, b, c])
            faces.append([a, c, d])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64)


def _make_shoe_shell_and_last(
    heel_height_m: float = 0.08,
    length_m: float = 0.245,
) -> tuple[tuple[np.ndarray, np.ndarray], BodyProxyGeometry]:
    """Build a hollow open-collar footwear shell grounded at Y=0 and a matching interior Shoe Last."""
    # Foot last ellipsoid inside the shoe cavity
    lv, lf = _make_uv_sphere((0.0, 0.045, 0.0), 1.0, n_lat=10, n_lon=16)
    lv[:, 0] *= 0.036
    lv[:, 1] = 0.045 + (lv[:, 1] - 0.045) * 0.028
    lv[:, 2] *= 0.5 * (length_m - 0.03)
    # Outer shoe shell surrounding the shoe last with >= 6mm clearance and grounded forefoot+heel
    sv, sf = _make_open_cylinder(radius=0.048, height=0.085, y_bottom=0.0, n_seg=24, n_rings=6)
    sv[:, 2] *= length_m / (2.0 * 0.048)
    sv[:, 0] *= 0.92
    # Add ground-touching sole & heel tip vertices explicitly on Y=0
    sv[:, 1] = np.clip(sv[:, 1], 0.0, 0.095 + heel_height_m * 0.25)
    # Push outer shell outside last to guarantee clean baseline cavity
    last_proxy = BodyProxyGeometry(
        proxy_id="shoe_last_std",
        proxy_kind="shoe_last",
        vertices=lv,
        faces=lf,
    )
    return (sv, sf), last_proxy


def _make_hair_scalp_and_strands(
    num_strands: int = 36,
    pts_per_strand: int = 10,
    strand_len_m: float = 0.14,
) -> tuple[StrandCurveBundle, BodyProxyGeometry, np.ndarray]:
    """Build deterministic head/scalp sphere proxy, outward-draping hair strands & synthetic view."""
    head_r = 0.095
    hv, hf = _make_uv_sphere((0.0, 0.0, 0.0), head_r, n_lat=14, n_lon=20)
    head_proxy = BodyProxyGeometry(
        proxy_id="flame_head_proxy",
        proxy_kind="head",
        vertices=hv,
        faces=hf,
    )
    strands = np.zeros((num_strands, pts_per_strand, 3), dtype=np.float64)
    root_uvs = np.zeros((num_strands, 2), dtype=np.float64)
    # Distribute roots over upper hemisphere (phi in [0.15, 1.15] rad)
    for i in range(num_strands):
        u = (i + 0.5) / num_strands
        phi = 0.15 + 0.95 * ((i % 6) / 5.0)
        theta = 2.0 * math.pi * u * 3.0
        root_uvs[i] = [u, phi / math.pi]
        nx = math.sin(phi) * math.cos(theta)
        ny = math.cos(phi)
        nz = math.sin(phi) * math.sin(theta)
        n_vec = np.array([nx, ny, nz], dtype=np.float64)
        # Drape smoothly outward & downward under gravity staying outside head sphere
        for p in range(pts_per_strand):
            t = p / (pts_per_strand - 1)
            radial_out = head_r + 0.008 * math.sin(t * math.pi * 0.5) + 0.014 * t
            pos = n_vec * radial_out + np.array([0.0, -strand_len_m * (t**1.3), 0.0])
            # Guarantee non-penetration of head sphere
            d = float(np.linalg.norm(pos))
            if p > 0 and d < head_r + 0.004:
                pos = pos / max(d, 1e-8) * (head_r + 0.004)
            strands[i, p] = pos

    # Snap procedural GT roots exactly onto the triangulated scalp surface
    from synapse.recon.domains.geometry_ops import compute_signed_distances_to_proxy

    _, exact_roots, _ = compute_signed_distances_to_proxy(strands[:, 0, :], hv, hf)
    strands[:, 0, :] = exact_roots

    bundle = StrandCurveBundle(
        strands=strands,
        root_uvs=root_uvs,
        strand_radius_m=0.0004,
        clump_ids=(np.arange(num_strands, dtype=np.int32) // 6),
        openpbr_hair=dict(DEFAULT_MARSCHNER_HAIR_PBR),
    )
    # Synthetic striped RGBA hair preview for orientation map extraction
    yy, xx = np.mgrid[0:64, 0:64]
    stripes = 0.5 + 0.35 * np.sin(0.6 * xx + 0.15 * yy)
    rgba = np.zeros((64, 64, 4), dtype=np.uint8)
    rgba[..., 0] = np.clip(stripes * 180, 0, 255).astype(np.uint8)
    rgba[..., 1] = np.clip(stripes * 130, 0, 255).astype(np.uint8)
    rgba[..., 2] = np.clip(stripes * 95, 0, 255).astype(np.uint8)
    rgba[..., 3] = 255
    return bundle, head_proxy, rgba


def build_procedural_domain_context(
    spec: AssetReconSpec,
    *,
    inject_degradation: bool = False,
) -> tuple[DomainReconContext, dict[str, Any]]:
    """Build deterministic procedural geometry, proxies & optional defects for any DomainPack."""
    clean_albedo = np.full((32, 32, 3), 0.55, dtype=np.float32)
    yy, xx = np.mgrid[0:32, 0:32]
    clean_rough = (0.35 + 0.28 * np.sin(0.35 * xx) * np.cos(0.35 * yy)).astype(np.float32)

    if spec.domain == "hair_groom":
        length_m = float(spec.domain_params.get("strand_length_m", 0.14))
        bundle, head_proxy, view_rgba = _make_hair_scalp_and_strands(strand_len_m=length_m)
        gt_strands = bundle.strands.copy()
        if inject_degradation:
            # Detach roots by +8mm and push midpoints inside head sphere
            bundle.strands[:, 0, 1] += 0.008
            bundle.strands[:, 2:5, :] *= 0.85
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[view_rgba],
            camera_rig={"intrinsics": {"fx": 100.0, "fy": 100.0, "cx": 32.0, "cy": 32.0}},
            domain="hair_groom",
            representation=spec.representation,
            body_proxy=head_proxy,
            aux_proxies={"scalp": head_proxy, "head": head_proxy},
            strand_curves=bundle,
        )
        return ctx, {"gt_strands": gt_strands}

    if spec.domain == "apparel":
        body_v, body_f = _make_open_cylinder(
            radius=0.14, height=0.62, y_bottom=0.0, n_seg=24, n_rings=8
        )
        body_proxy = BodyProxyGeometry(
            proxy_id="torso_proxy", proxy_kind="body", vertices=body_v, faces=body_f
        )
        garment_r = 0.132 if inject_degradation else 0.155
        gv, gf = _make_open_cylinder(
            radius=garment_r, height=0.60, y_bottom=0.01, n_seg=24, n_rings=8, flare_bottom=1.18
        )
        albedo = clean_albedo.copy()
        if inject_degradation:
            albedo[:8, :8, :] = 0.99  # Baked highlight > 1%
        parts: dict[str, PartGeometry] = {
            "primary_fabric_shell": PartGeometry(
                part_id="primary_fabric_shell",
                vertices=gv,
                faces=gf,
                is_rigid=False,
                material_category=spec.sub_category,
                openpbr=dict(
                    APPAREL_OPENPBR_PRESETS.get(
                        spec.sub_category, APPAREL_OPENPBR_PRESETS["silk_evening_gown"]
                    )
                ),
            )
        }
        if bool(spec.domain_params.get("require_rigid_hardware_separation", False)):
            hv, hf = _make_uv_sphere((0.0, 0.32, 0.16), 0.008, n_lat=6, n_lon=8)
            parts["zipper_hardware"] = PartGeometry(
                part_id="zipper_hardware",
                vertices=hv,
                faces=hf,
                is_rigid=True,
                material_category="hardware_metal",
                openpbr=dict(APPAREL_OPENPBR_PRESETS["metal_hardware"]),
            )
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[],
            camera_rig={},
            topology_policy="open_surface_allowed",
            domain="apparel",
            representation=spec.representation,
            body_proxy=body_proxy,
            mesh_vertices=gv.astype(np.float32),
            mesh_faces=gf.astype(np.int32),
            parts_registry=parts,
            albedo_rgb=albedo,
            roughness_map=clean_rough,
        )
        return ctx, {}

    if spec.domain == "footwear":
        heel_h = float(spec.domain_params.get("heel_height_m", 0.08))
        (sv, sf), last_proxy = _make_shoe_shell_and_last(heel_height_m=heel_h)
        if inject_degradation:
            # Lift sole +12mm off ground and tilt
            sv = sv.copy()
            sv[:, 1] += 0.012 + 0.03 * sv[:, 2]
        rv, rf = mirror_mesh_x(sv, sf)
        if inject_degradation:
            # Break L/R mirror symmetry by 4mm
            rv = rv.copy()
            rv[:, 0] += 0.004
        is_crystal = spec.sub_category == "crystal_stiletto"
        main_pbr = (
            dict(FOOTWEAR_OPENPBR_DEFAULTS["crystal_vamp"])
            if is_crystal
            else dict(FOOTWEAR_OPENPBR_DEFAULTS["calfskin_upper"])
        )
        parts = {
            "shoe_left": PartGeometry(
                part_id="shoe_left",
                vertices=sv,
                faces=sf,
                is_rigid=True,
                material_category="crystal_vamp" if is_crystal else "calfskin_upper",
                openpbr=main_pbr,
            ),
            "shoe_right": PartGeometry(
                part_id="shoe_right",
                vertices=rv,
                faces=rf,
                is_rigid=True,
                material_category="crystal_vamp" if is_crystal else "calfskin_upper",
                openpbr=dict(main_pbr),
            ),
            "outsole": PartGeometry(
                part_id="outsole",
                vertices=sv[:12].copy(),
                faces=sf[:8].copy(),
                is_rigid=True,
                material_category="outsole",
                openpbr=dict(FOOTWEAR_OPENPBR_DEFAULTS["outsole"]),
            ),
        }
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[],
            camera_rig={},
            domain="footwear",
            representation=spec.representation,
            body_proxy=last_proxy,
            aux_proxies={"shoe_last": last_proxy},
            mesh_vertices=sv.astype(np.float32),
            mesh_faces=sf.astype(np.int32),
            parts_registry=parts,
            albedo_rgb=clean_albedo,
            roughness_map=clean_rough,
        )
        return ctx, {}

    if spec.domain == "jewelry":
        target_in_mm = float(spec.domain_params.get("target_inner_diameter_mm", 60.0))
        minor_r = 0.003
        major_r = (target_in_mm / 2000.0) + minor_r
        if inject_degradation:
            major_r *= 1.18  # +18% metric scale error
        jv, jf = _make_torus(major_r=major_r, minor_r=minor_r)
        albedo = clean_albedo.copy()
        rough = clean_rough.copy()
        if inject_degradation:
            albedo[:10, :10, :] = 0.99
            rough[:] = 0.25  # Flat plastic roughness variance = 0
        parts = {
            "precious_metal_setting": PartGeometry(
                part_id="precious_metal_setting",
                vertices=jv,
                faces=jf,
                is_rigid=True,
                material_category="precious_metal_setting",
                openpbr={}
                if inject_degradation
                else dict(JEWELRY_OPENPBR_DEFAULTS["precious_metal_setting"]),
            )
        }
        if bool(spec.domain_params.get("has_gemstones", False)) and not inject_degradation:
            gv, gf = _make_uv_sphere((0.0, minor_r * 2.0, major_r), 0.004, n_lat=6, n_lon=8)
            parts["faceted_gemstones"] = PartGeometry(
                part_id="faceted_gemstones",
                vertices=gv,
                faces=gf,
                is_rigid=True,
                material_category="faceted_gemstones",
                openpbr=dict(JEWELRY_OPENPBR_DEFAULTS["faceted_gemstones"]),
            )
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[],
            camera_rig={},
            domain="jewelry",
            representation=spec.representation,
            mesh_vertices=jv.astype(np.float32),
            mesh_faces=jf.astype(np.int32),
            parts_registry=parts,
            albedo_rgb=albedo,
            roughness_map=rough,
        )
        return ctx, {}

    # generic_rigid default
    sv, sf = _make_uv_sphere((0.0, 0.25, 0.0), 0.25, n_lat=12, n_lon=18)
    ctx = DomainReconContext(
        asset_id=spec.asset_id,
        views_rgba=[],
        camera_rig={},
        domain="generic_rigid",
        representation=spec.representation,
        mesh_vertices=sv.astype(np.float32),
        mesh_faces=sf.astype(np.int32),
    )
    return ctx, {}


# ---------------------------------------------------------------------------
# Suite Loader, Runner & HTML Dashboard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainBenchSuiteReport:
    """Aggregated benchmark scorecard for one domain suite."""

    domain: AssetDomain
    suite_id: str
    passed: bool
    mean_domain_score: float
    l0_pass_count: int
    l1_repaired_pass_count: int
    l2_failed_count: int
    results: tuple[DomainRunResult, ...]
    aggregate_metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "suite_id": self.suite_id,
            "passed": self.passed,
            "mean_domain_score": round(float(self.mean_domain_score), 3),
            "l0_pass_count": self.l0_pass_count,
            "l1_repaired_pass_count": self.l1_repaired_pass_count,
            "l2_failed_count": self.l2_failed_count,
            "aggregate_metrics": {
                k: round(float(v), 6) for k, v in sorted(self.aggregate_metrics.items())
            },
            "results": [r.to_dict() for r in self.results],
        }


def load_domain_suite_specs(suite_path: Path | str) -> tuple[str, list[AssetReconSpec]]:
    """Load a domain suite JSON file and validate every ``AssetReconSpec``."""
    p = Path(suite_path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"Domain suite manifest not found: {p}",
            agent_fix_hint="Provide a valid path under benchmarks/recon_bench/domains/.",
        )
    raw = json.loads(p.read_text(encoding="utf-8"))
    suite_id = str(raw.get("suite_id", p.stem))
    assets = raw.get("assets", [])
    if not isinstance(assets, list) or not assets:
        raise ContractValidationError(
            f"Domain suite '{suite_id}' contains no assets.",
            agent_fix_hint="Populate 'assets' with AssetReconSpec entries.",
        )
    specs = [AssetReconSpec.model_validate(item) for item in assets]
    return suite_id, specs


def run_domain_recon_bench(
    suite_paths: Sequence[Path | str],
    *,
    mode: str = "fast",
    inject_degradation: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one or more domain suites through the unified orchestrator."""
    suite_reports: list[DomainBenchSuiteReport] = []

    for sp in suite_paths:
        suite_id, specs = load_domain_suite_specs(sp)
        selected = specs[:2] if mode == "fast" else specs
        results: list[DomainRunResult] = []
        for spec in selected:
            ctx, gt_data = build_procedural_domain_context(
                spec, inject_degradation=inject_degradation
            )
            res = run_domain_recon_pipeline(spec, ctx, gt_data=gt_data)
            results.append(res)

        mean_score = (
            float(np.mean([r.domain_report.domain_score for r in results])) if results else 0.0
        )
        l0 = sum(1 for r in results if r.triage == "L0_PASS")
        l1 = sum(1 for r in results if r.triage == "L1_REPAIRED_PASS")
        l2 = sum(1 for r in results if r.triage == "L2_MANUAL_REFINE")
        all_passed = all(r.passed for r in results)

        # Aggregate numeric metrics across assets in suite
        metric_keys: set[str] = set()
        for r in results:
            metric_keys.update(r.domain_report.metrics.keys())
        agg_metrics: dict[str, float] = {}
        for k in sorted(metric_keys):
            vals = [r.domain_report.metrics[k] for r in results if k in r.domain_report.metrics]
            if vals:
                agg_metrics[k] = float(np.mean(vals))

        suite_reports.append(
            DomainBenchSuiteReport(
                domain=selected[0].domain,
                suite_id=suite_id,
                passed=all_passed,
                mean_domain_score=mean_score,
                l0_pass_count=l0,
                l1_repaired_pass_count=l1,
                l2_failed_count=l2,
                results=tuple(results),
                aggregate_metrics=agg_metrics,
            )
        )

    overall_passed = all(sr.passed for sr in suite_reports)
    exit_code = int(ExitCode.OK) if overall_passed else int(ExitCode.CIRCUIT_BREAKER)
    payload: dict[str, Any] = {
        "mode": mode,
        "inject_degradation": inject_degradation,
        "passed": overall_passed,
        "exit_code": exit_code,
        "suites": [sr.to_dict() for sr in suite_reports],
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        summary_path = output_dir / "domain_recon_summary.json"
        summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        html_path = output_dir / "domain_recon_report.html"
        html_path.write_text(render_domain_recon_html(suite_reports), encoding="utf-8")
        payload["summary_json"] = str(summary_path)
        payload["report_html"] = str(html_path)

    return payload


def render_domain_recon_html(suite_reports: Sequence[DomainBenchSuiteReport]) -> str:
    """Render a zero-CDN self-contained HTML dashboard for multi-domain reconstruction suites."""
    cards: list[str] = []
    for sr in suite_reports:
        badge_cls = "pass" if sr.passed else "fail"
        rows: list[str] = []
        for r in sr.results:
            failed_str = ", ".join(r.domain_report.failed_gate_ids) or "None"
            repairs = f"{len(r.repair_history)} round(s)" if r.repair_history else "0"
            rows.append(
                f"<tr><td>{html.escape(r.asset_id)}</td>"
                f"<td>{html.escape(r.representation)}</td>"
                f"<td>{r.initial_domain_report.domain_score:.1f} → <b>{r.domain_report.domain_score:.1f}</b></td>"
                f"<td><span class='tag {r.triage.lower()}'>{html.escape(r.triage)}</span></td>"
                f"<td>{html.escape(repairs)}</td>"
                f"<td>{html.escape(failed_str)}</td></tr>"
            )
        cards.append(
            f"<section class='card'>"
            f"<h2>{html.escape(sr.domain)} — {html.escape(sr.suite_id)} "
            f"<span class='badge {badge_cls}'>{'PASS' if sr.passed else 'FAIL'}</span></h2>"
            f"<p class='meta'>Mean Score: <b>{sr.mean_domain_score:.2f}</b> · "
            f"L0: {sr.l0_pass_count} · L1 Repaired: {sr.l1_repaired_pass_count} · L2 Failed: {sr.l2_failed_count}</p>"
            f"<table><thead><tr><th>Asset</th><th>Representation</th><th>Score (Init → Final)</th>"
            f"<th>Triage</th><th>L1 Repairs</th><th>Failed Gates</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></section>"
        )

    return (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>Synapse Multi-Domain 3D Recon Report</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,sans-serif;background:#0f172a;color:#e2e8f0;margin:24px;}"
        "h1{color:#38bdf8;font-size:22px;margin-bottom:16px;}"
        ".card{background:#1e293b;border:1px solid #334155;border-radius:10px;padding:16px;margin-bottom:18px;}"
        "h2{margin:0 0 8px 0;font-size:17px;color:#f8fafc;}"
        ".meta{color:#94a3b8;font-size:13px;margin:0 0 12px 0;}"
        ".badge{padding:2px 8px;border-radius:12px;font-size:12px;margin-left:8px;}"
        ".badge.pass{background:#065f46;color:#a7f3d0;}.badge.fail{background:#7f1d1d;color:#fecaca;}"
        ".tag{padding:2px 6px;border-radius:6px;font-size:11px;font-weight:600;}"
        ".tag.l0_pass{background:#064e3b;color:#6ee7b7;}"
        ".tag.l1_repaired_pass{background:#1e3a8a;color:#93c5fd;}"
        ".tag.l2_manual_refine{background:#7f1d1d;color:#fca5a5;}"
        "table{width:100%;border-collapse:collapse;font-size:13px;}"
        "th,td{border-bottom:1px solid #334155;padding:7px 8px;text-align:left;}"
        "th{color:#94a3b8;font-weight:600;}"
        "</style></head><body>"
        "<h1>Synapse Common Backbone + Domain Packs — Multi-Domain 3D Recon Dashboard</h1>"
        + "".join(cards)
        + "</body></html>"
    )
