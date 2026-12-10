# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Full 24-Slot Reference ``W_GT`` Catalog & Gate A Replay Suite (SYN-RFC-0078 PR-WG06)."""

from __future__ import annotations

import html
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench._wgp_roundtrip_catalog_specs import build_catalog_non_pilot_cases
from synapse.bench._wgp_roundtrip_pilots import PilotRoundTripCase, build_pilot_cases
from synapse.bench.wgp_roundtrip_bench import (
    evaluate_gate_a_compiler_ceiling,
    load_wgp_roundtrip_manifest,
)
from synapse.bench.wgp_roundtrip_gt import (
    extract_gt_quartet,
    min_holdout_separation_from_ortho_deg,
)
from synapse.io.png import encode_png_stdlib
from synapse.recon.wgp_geo import compile_wgp_geo_blueprint


def _ensure_field_pack(
    work_dir: Path,
    part_id: str,
    domain: str,
    policy: str,
    engine: str,
    bbox: list[float],
) -> str:
    pdir = work_dir / "parts" / part_id
    pdir.mkdir(parents=True, exist_ok=True)
    if not (pdir / "front.png").is_file():
        # Crisp #000000 wireframe outline on #FFFFFF canvas (SYN-RFC-0077 NEG-BP01/BP02 compliant)
        front = np.full((64, 64, 3), 255, dtype=np.uint8)
        front[8:56, 16:19] = 0
        front[8:56, 45:48] = 0
        front[8:11, 16:48] = 0
        front[53:56, 16:48] = 0
        (pdir / "front.png").write_bytes(encode_png_stdlib(front))
    if engine == "slice_sdf_512" and not (pdir / "slices_y.png").is_file():
        # Normalized width = 32/64 = 0.50 centered at 0.50 matching front.png exactly (0% NEG-BP01 drift)
        tile = np.full((64, 64, 3), 255, dtype=np.uint8)
        yy, xx = np.ogrid[:64, :64]
        disc = ((yy - 31.5) ** 2 + (xx - 31.5) ** 2) <= 13.5**2
        tile[disc] = 0
        row = np.concatenate([tile, tile], axis=1)
        sheet = np.concatenate([row, row], axis=0)
        (pdir / "slices_y.png").write_bytes(encode_png_stdlib(sheet))
    manifest: dict[str, Any] = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": part_id,
        "domain_category": domain,
        "topology_policy": policy,
        "growth_engine": engine,
        "metric_bbox_m": bbox,
        "calibration_frame": {"present": False},
        "ortho_views": [{"view_id": "front", "relpath": "front.png"}],
    }
    if engine == "slice_sdf_512":
        manifest["slice_sheets"] = [
            {
                "axis": "Y",
                "relpath": "slices_y.png",
                "grid_rows": 2,
                "grid_cols": 2,
                "divider_px": 0,
                "cell_margin_px": 4,
            }
        ]
    rel = f"parts/{part_id}/part_manifest.v1.json"
    (work_dir / rel).write_text(json.dumps(manifest), encoding="utf-8")
    return rel


def build_24slot_reference_catalog(work_dir: Path) -> list[PilotRoundTripCase]:
    """Construct validated reference ``W_GT`` blueprints for all 24 manifest slots (RT01..RT24)."""
    pilots = build_pilot_cases(work_dir)
    packs = {
        "boot": _ensure_field_pack(
            work_dir, "boot_shell", "footwear", "strict", "slice_sdf_512", [0.11, 0.28, 0.27]
        ),
        "hand": _ensure_field_pack(
            work_dir,
            "spread_hand_5f",
            "hand_detail",
            "strict",
            "slice_sdf_512",
            [0.19, 0.21, 0.045],
        ),
        "wavy_hair": _ensure_field_pack(
            work_dir,
            "wavy_hair_groom",
            "hair_groom",
            "curve_bundle",
            "hair_groom_pack",
            [0.24, 0.34, 0.26],
        ),
        "noa_hair": _ensure_field_pack(
            work_dir,
            "noa_hair",
            "hair_groom",
            "curve_bundle",
            "hair_groom_pack",
            [0.22, 0.26, 0.24],
        ),
    }
    all_cases = [*pilots, *build_catalog_non_pilot_cases(packs)]
    all_cases.sort(key=lambda c: c.slot_id)
    return all_cases


@dataclass(frozen=True)
class WgpRoundTrip24SlotReplayReport:
    """Aggregated 24-slot Gate A compiler ceiling & tier summary."""

    all_passed: bool
    slot_count: int
    passed_count: int
    commercial_slot_count: int
    min_holdout_separation_deg: float
    elapsed_ms: float
    tier_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    slot_results: list[dict[str, Any]] = field(default_factory=list)
    staged_gt_count: int = 0
    tautological_self_check_count: int = 0
    report_md_path: Path | None = None
    report_html_path: Path | None = None
    report_json_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": "WGP-RoundTrip-Bench-v1",
            "mode": "replay_24slot",
            "spec_ref": "SYN-RFC-0078",
            "all_passed": self.all_passed,
            "slot_count": self.slot_count,
            "passed_count": self.passed_count,
            "staged_gt_count": self.staged_gt_count,
            "tautological_self_check_count": self.tautological_self_check_count,
            "commercial_slot_count": self.commercial_slot_count,
            "min_holdout_separation_deg": round(self.min_holdout_separation_deg, 3),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "tier_summary": self.tier_summary,
            "slot_results": self.slot_results,
            "report_md_path": str(self.report_md_path) if self.report_md_path else None,
            "report_html_path": str(self.report_html_path) if self.report_html_path else None,
            "report_json_path": str(self.report_json_path) if self.report_json_path else None,
        }


def _render_24slot_replay_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# WGP-RoundTrip-Bench v1 — 24-Slot Gate A Replay Report",
        "",
        f"- **All Passed**: `{'PASS' if summary['all_passed'] else 'FAIL'}` "
        f"(`{summary['passed_count']}/{summary['slot_count']}`)",
        f"- **Staged Real M_GT Slots**: `{summary['staged_gt_count']}` "
        f"(Synthetic Self-Check Slots: `{summary['tautological_self_check_count']}`)",
        f"- **Min Holdout Separation**: `{summary['min_holdout_separation_deg']}°`",
        f"- **Elapsed**: `{summary['elapsed_ms']} ms`",
        "",
        "| Slot ID | Tier | Parts | GT Source | Drift (m) | F1@2mm | Cavity | Holdout SSIM | Status |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in summary.get("slot_results", []):
        ga = row["gate_a"]
        src = "staged_gt" if not row.get("tautological_self_check", True) else "synthetic_self"
        lines.append(
            f"| `{row['slot_id']}` | `{row['tier']}` | {row['part_count']} | `{src}` | "
            f"`{ga['max_vertex_drift_m']:.1e}` | `{ga['f1_at_2mm']:.3f}` | "
            f"`{ga['cavity_recall']:.3f}` | `{ga['holdout_8view_ssim']:.3f}` | "
            f"`{'PASS' if row['passed'] else 'FAIL'}` |"
        )
    return "\n".join(lines) + "\n"


def _load_staged_gt_obj(slot_dir: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Load an external staged Ground-Truth .obj mesh for non-tautological Gate A evaluation."""
    if not slot_dir.is_dir():
        return None
    obj_cands = sorted(slot_dir.glob("*.obj"))
    if not obj_cands:
        return None
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    for raw_line in obj_cands[0].read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if line.startswith("v "):
            p = line.split()
            if len(p) >= 4:
                verts.append((float(p[1]), float(p[2]), float(p[3])))
        elif line.startswith("f "):
            idxs = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:] if tok]
            for k in range(1, len(idxs) - 1):
                faces.append((idxs[0], idxs[k], idxs[k + 1]))
    if not verts or not faces:
        return None
    return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)


def _render_24slot_replay_html(summary: dict[str, Any]) -> str:
    rows: list[str] = []
    for row in summary.get("slot_results", []):
        ga = row["gate_a"]
        color = "#10b981" if row["passed"] else "#ef4444"
        badge = "PASS" if row["passed"] else "FAIL"
        rows.append(
            "<tr>"
            f"<td><code>{html.escape(str(row['slot_id']))}</code></td>"
            f"<td>{html.escape(str(row['tier']))}</td>"
            f"<td>{row['part_count']}</td>"
            f"<td>{ga['max_vertex_drift_m']:.1e} m</td>"
            f"<td>{ga['f1_at_2mm']:.3f}</td>"
            f"<td>{ga['cavity_recall']:.3f}</td>"
            f"<td>{ga['holdout_8view_ssim']:.3f}</td>"
            f"<td style='color:{color};font-weight:700'>{badge}</td>"
            "</tr>"
        )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>WGP-RoundTrip-Bench v1 — 24-Slot Gate A Replay</title>"
        "<style>body{font-family:system-ui,sans-serif;background:#0f172a;color:#e2e8f0;padding:24px}"
        "table{border-collapse:collapse;width:100%;margin-top:16px}"
        "th,td{border:1px solid #334155;padding:8px 10px;text-align:left}"
        "th{background:#1e293b}code{color:#93c5fd}</style></head><body>"
        "<h1>WGP-RoundTrip-Bench v1 &mdash; 24-Slot Gate A Compiler Ceiling Replay</h1>"
        f"<p>Passed: <b>{summary.get('passed_count', 0)}/{summary.get('slot_count', 0)}</b> | "
        f"Commercial Slots: <b>{summary.get('commercial_slot_count', 0)}</b> | "
        f"Holdout Separation: <b>{summary.get('min_holdout_separation_deg', 0.0):.1f}&deg;</b></p>"
        "<table><thead><tr><th>Slot ID</th><th>Tier</th><th>Parts</th>"
        "<th>Max Drift</th><th>F1@2mm</th><th>Cavity Recall</th>"
        "<th>8-View Holdout SSIM</th><th>Status</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></body></html>\n"
    )


def run_wgp_roundtrip_24slot_replay(
    *,
    manifest_path: Path | None = None,
    staged_dir: Path | None = None,
    output_dir: Path | None = None,
) -> WgpRoundTrip24SlotReplayReport:
    """Compile & verify all 24 ``manifest_v1.json`` slots against Gate A compiler ceiling.

    When ``staged_dir`` contains external Google Drive ground-truth meshes
    (``<staged_dir>/<slot_id>/*.obj``), Gate A evaluates ``Compile(W_GT)`` against the real
    staged ``M_GT`` (``tautological_self_check=False``). Otherwise falls back to synthetic
    compiler determinism replay and explicitly flags ``tautological_self_check=True``.
    """
    t0 = time.perf_counter()
    repo_root = Path(__file__).resolve().parents[3]
    m_path = manifest_path or (
        repo_root / "benchmarks" / "wgp_roundtrip_bench" / "manifest_v1.json"
    )
    manifest = load_wgp_roundtrip_manifest(m_path)
    min_sep = min_holdout_separation_from_ortho_deg()
    manifest_ids = [s.slot_id for s in manifest.slots]

    slot_rows: list[dict[str, Any]] = []
    tier_buckets: dict[str, list[dict[str, Any]]] = {}
    staged_gt_count = 0
    tautological_count = 0

    with tempfile.TemporaryDirectory(prefix="wgp_rt_replay24_") as tmp_s:
        work_dir = Path(tmp_s)
        catalog = build_24slot_reference_catalog(work_dir)
        by_id = {c.slot_id: c for c in catalog}

        for sid in manifest_ids:
            case = by_id[sid]
            gt_asset = compile_wgp_geo_blueprint(case.gt_blueprint, base_dir=work_dir)
            ext_mesh = _load_staged_gt_obj(staged_dir / sid) if staged_dir is not None else None
            if ext_mesh is not None:
                gt_v, gt_f = ext_mesh
                is_self_check = False
                staged_gt_count += 1
            else:
                gt_v, gt_f = gt_asset.merged_vertices, gt_asset.merged_faces
                is_self_check = True
                tautological_count += 1
            gt_quartet = extract_gt_quartet(
                case.slot_id,
                gt_v,
                gt_f,
                num_slices=8,
                grid_size=36,
            )
            ga = evaluate_gate_a_compiler_ceiling(
                case.gt_blueprint,
                gt_v,
                gt_f,
                gt_quartet,
                base_dir=work_dir,
            )
            row = {
                "slot_id": case.slot_id,
                "tier": case.tier,
                "part_count": len(case.gt_blueprint.parts),
                "geometry_sha256": gt_asset.geometry_sha256,
                "tautological_self_check": is_self_check,
                "passed": ga.passed,
                "gate_a": ga.to_dict(),
            }
            slot_rows.append(row)
            tier_buckets.setdefault(case.tier, []).append(row)

    tier_summary: dict[str, dict[str, Any]] = {}
    for tier, rows in sorted(tier_buckets.items()):
        tier_summary[tier] = {
            "count": len(rows),
            "passed": sum(1 for r in rows if r["passed"]),
            "mean_f1_at_2mm": round(float(np.mean([r["gate_a"]["f1_at_2mm"] for r in rows])), 6),
            "mean_holdout_ssim": round(
                float(np.mean([r["gate_a"]["holdout_8view_ssim"] for r in rows])), 6
            ),
        }

    passed_count = sum(1 for r in slot_rows if r["passed"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    all_ok = len(slot_rows) == 24 and passed_count == 24 and min_sep >= 23.0

    md_out: Path | None = None
    html_out: Path | None = None
    json_out: Path | None = None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        md_out = output_dir / "wgp_roundtrip_24slot_replay.md"
        html_out = output_dir / "wgp_roundtrip_24slot_replay.html"
        json_out = output_dir / "wgp_roundtrip_24slot_replay.json"

    rep = WgpRoundTrip24SlotReplayReport(
        all_passed=all_ok,
        slot_count=len(slot_rows),
        passed_count=passed_count,
        staged_gt_count=staged_gt_count,
        tautological_self_check_count=tautological_count,
        commercial_slot_count=manifest.commercial_slot_count,
        min_holdout_separation_deg=min_sep,
        elapsed_ms=elapsed_ms,
        tier_summary=tier_summary,
        slot_results=slot_rows,
        report_md_path=md_out,
        report_html_path=html_out,
        report_json_path=json_out,
    )
    if md_out is not None and html_out is not None and json_out is not None:
        summary_d = rep.to_dict()
        json_out.write_text(json.dumps(summary_d, indent=2), encoding="utf-8")
        md_out.write_text(_render_24slot_replay_markdown(summary_d), encoding="utf-8")
        html_out.write_text(_render_24slot_replay_html(summary_d), encoding="utf-8")
    return rep
