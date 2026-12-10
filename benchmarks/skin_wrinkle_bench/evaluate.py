# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""SkinWrinkleBench-v1 evaluator & Antigravity Markdown dashboard generator (SYN-RFC-0079 PR-SW06)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from synapse.recon.skin_detail.baker import SkinDetailBakeConfig, bake_dual_pose_skin_detail
from synapse.recon.skin_detail.topology_guard import JointLoopSpec, audit_hand_joint_topology
from synapse.style.aces_color import rgb_to_cielab

BENCH_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = BENCH_DIR / "manifest.json"


@dataclass(frozen=True)
class SkinWrinkleCaseOutcome:
    """Single SkinWrinkleBench-v1 calibration slot metrics."""

    case_id: str
    domain: str
    fitzpatrick_group: str
    passed: bool
    topology_passed: bool
    dual_state_angle_deg: float
    acutance_gain_pct: float
    delit_delta_e: float
    lr_imbalance_ratio: float
    displacement_max_mm: float
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "domain": self.domain,
            "fitzpatrick_group": self.fitzpatrick_group,
            "passed": self.passed,
            "topology_passed": self.topology_passed,
            "dual_state_angle_deg": round(self.dual_state_angle_deg, 3),
            "acutance_gain_pct": round(self.acutance_gain_pct, 2),
            "delit_delta_e": round(self.delit_delta_e, 3),
            "lr_imbalance_ratio": round(self.lr_imbalance_ratio, 5),
            "displacement_max_mm": self.displacement_max_mm,
            "violations": list(self.violations),
        }


def _make_phalanx_3loop_mesh() -> tuple[np.ndarray, np.ndarray, list[JointLoopSpec]]:
    rings = [0.010, 0.0375, 0.0400, 0.0425, 0.0725, 0.0750, 0.0775, 0.0975, 0.1000, 0.1025, 0.115]
    n_sides = 12
    verts: list[list[float]] = []
    for y in rings:
        for k in range(n_sides):
            theta = (2.0 * math.pi * k) / n_sides
            verts.append([0.009 * math.cos(theta), y, 0.009 * math.sin(theta)])
    faces: list[list[int]] = []
    for r in range(len(rings) - 1):
        b0, b1 = r * n_sides, (r + 1) * n_sides
        for k in range(n_sides):
            kn = (k + 1) % n_sides
            faces.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
    joints = [
        JointLoopSpec("index_mcp", "hand_dorsal_mcp", (0.0, 0.040, 0.0)),
        JointLoopSpec("index_pip", "hand_dorsal_pip", (0.0, 0.075, 0.0)),
        JointLoopSpec("index_dip", "hand_dorsal_dip", (0.0, 0.100, 0.0)),
    ]
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int64), joints


def _synthesize_calibration_plates(
    base_rgb: tuple[float, float, float],
    res: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate flat ground-truth albedo + mildly side-lit neutral & flexed calibration plates."""
    yy = np.linspace(0.0, 1.0, res, dtype=np.float32)[:, None]
    xx = np.linspace(0.0, 1.0, res, dtype=np.float32)[None, :]
    rng = np.random.default_rng(seed)
    pores = rng.normal(0.0, 0.010, size=(res, res)).astype(np.float32)

    base = np.asarray(base_rgb, dtype=np.float32)[None, None, :]
    lum_scale = float(0.2126 * base_rgb[0] + 0.7152 * base_rgb[1] + 0.0722 * base_rgb[2])
    # Scale crease luminance modulation proportionally to skin reflectance (physical Lambertian).
    amp = max(lum_scale, 0.18)
    neu_folds = (
        -0.06 * amp * np.exp(-0.5 * ((yy - 0.30) / 0.022) ** 2) * np.cos(14.0 * np.pi * yy)
        - 0.06 * amp * np.exp(-0.5 * ((yy - 0.55) / 0.022) ** 2) * np.cos(16.0 * np.pi * yy)
        + 0.0 * xx
    )
    flx_folds = (
        -0.36 * amp * np.exp(-0.5 * ((yy - 0.28) / 0.025) ** 2) * np.sin(24.0 * np.pi * yy) ** 2
        - 0.34 * amp * np.exp(-0.5 * ((yy - 0.54) / 0.025) ** 2) * np.sin(26.0 * np.pi * yy) ** 2
        + 0.24 * amp * np.exp(-0.5 * ((yy - 0.78) / 0.030) ** 2) * np.cos(8.0 * np.pi * xx) ** 2
    )
    gt_albedo = np.clip(base + (neu_folds + pores * amp)[..., None], 0.02, 0.98).astype(np.float32)
    # Mild synthetic directional illumination ramp (+-8%) to stress-test delighting.
    illum = (0.94 + 0.12 * xx)[..., None].astype(np.float32)
    neu_lit = np.clip(gt_albedo * illum, 0.02, 0.98).astype(np.float32)
    flx_lit = np.clip(
        (base + (flx_folds + pores * 0.7 * amp)[..., None]) * illum, 0.02, 0.98
    ).astype(np.float32)
    return gt_albedo, neu_lit, flx_lit


def _gradient_acutance(normal_xyz: np.ndarray) -> float:
    slope = np.sqrt(np.maximum(1.0 - np.clip(normal_xyz[..., 2], -1.0, 1.0) ** 2, 0.0))
    gy, gx = np.gradient(slope)
    return float(np.mean(np.sqrt(gx * gx + gy * gy)))


def _mean_delta_e_lab(rgb_a: np.ndarray, rgb_b: np.ndarray) -> float:
    lab_a = rgb_to_cielab(np.clip(rgb_a, 0.0, 1.0).astype(np.float64))
    lab_b = rgb_to_cielab(np.clip(rgb_b, 0.0, 1.0).astype(np.float64))
    diff = lab_a - lab_b
    return float(np.mean(np.sqrt(np.sum(diff * diff, axis=-1))))


def evaluate_fitzpatrick_parity(
    outcomes: list[SkinWrinkleCaseOutcome],
    *,
    max_spread: float = 1.5,
) -> tuple[bool, float, dict[str, float]]:
    """Verify ``NEG-SW05`` Fitzpatrick I-II / III-IV / V-VI delta-E fairness spread <= 1.5."""
    by_group: dict[str, list[float]] = {}
    for item in outcomes:
        by_group.setdefault(item.fitzpatrick_group, []).append(item.delit_delta_e)
    means = {grp: float(np.mean(vals)) for grp, vals in sorted(by_group.items()) if vals}
    if len(means) < 2:
        return True, 0.0, means
    spread = max(means.values()) - min(means.values())
    return spread <= max_spread, spread, means


def run_skin_wrinkle_bench(
    *,
    output_dir: Path,
    mode: Literal["fast", "replay"] = "fast",
    manifest_path: Path = MANIFEST_PATH,
) -> dict[str, Any]:
    """Execute SkinWrinkleBench-v1 and write Antigravity Markdown dashboard + JSON summary."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    gates = manifest["gates"]
    res = 96 if mode == "fast" else 192
    output_dir.mkdir(parents=True, exist_ok=True)

    verts, faces, joints = _make_phalanx_3loop_mesh()
    outcomes: list[SkinWrinkleCaseOutcome] = []

    for idx, case in enumerate(manifest["cases"]):
        case_id = str(case["case_id"])
        domain = cast(Literal["hand", "body"], str(case["domain"]))
        side = cast(Literal["l", "r"], str(case["side"]))
        fitz = str(case["fitzpatrick_group"])
        base_rgb = (
            float(case["base_rgb"][0]),
            float(case["base_rgb"][1]),
            float(case["base_rgb"][2]),
        )
        disp_mm = float(case["displacement_max_mm"])

        gt_albedo, neu_lit, flx_lit = _synthesize_calibration_plates(base_rgb, res, seed=100 + idx)
        bake_res = bake_dual_pose_skin_detail(
            neutral_plate_rgb=neu_lit,
            flexed_plate_rgb=flx_lit,
            output_dir=output_dir / case_id,
            config=SkinDetailBakeConfig(
                anatomical_domain=domain,
                side=side,
                displacement_max_mm=disp_mm,
                normal_strength=7.5 if base_rgb[0] < 0.45 else 6.0,
                delta_gain=5.0 if base_rgb[0] < 0.45 else 4.0,
            ),
        )

        topo_report = (
            audit_hand_joint_topology(vertices=verts, faces=faces, joints=joints)
            if domain == "hand"
            else None
        )
        topo_ok = True if topo_report is None else topo_report.passed

        base_acut = max(_gradient_acutance(bake_res.base_normal), 1e-6)
        comp_acut = _gradient_acutance(bake_res.compress_normal)
        acut_gain_pct = ((comp_acut - base_acut) / base_acut) * 100.0
        delta_e = _mean_delta_e_lab(bake_res.delit_albedo, gt_albedo)

        violations = list(bake_res.verification.violations)
        if not topo_ok and topo_report is not None:
            violations.extend(topo_report.violations)
        if acut_gain_pct < float(gates["min_acutance_gain_pct"]):
            violations.append(
                f"Acutance gain ({acut_gain_pct:.1f}%) < {gates['min_acutance_gain_pct']}%"
            )
        if delta_e > float(gates["max_delit_delta_e"]):
            violations.append(f"Delit deltaE ({delta_e:.2f}) > {gates['max_delit_delta_e']}")

        outcomes.append(
            SkinWrinkleCaseOutcome(
                case_id=case_id,
                domain=domain,
                fitzpatrick_group=fitz,
                passed=len(violations) == 0,
                topology_passed=topo_ok,
                dual_state_angle_deg=bake_res.verification.dual_state_mean_angle_deg,
                acutance_gain_pct=acut_gain_pct,
                delit_delta_e=delta_e,
                lr_imbalance_ratio=bake_res.verification.delit_lr_imbalance_ratio,
                displacement_max_mm=disp_mm,
                violations=tuple(violations),
            )
        )

    fitz_ok, fitz_spread, fitz_means = evaluate_fitzpatrick_parity(
        outcomes, max_spread=float(gates["max_fitzpatrick_delta_e_spread"])
    )
    all_passed = all(o.passed for o in outcomes) and fitz_ok

    summary: dict[str, Any] = {
        "schema_version": "skin_wrinkle_bench_report.v1",
        "mode": mode,
        "passed": all_passed,
        "exit_code": 0 if all_passed else 40,
        "case_count": len(outcomes),
        "cases_passed": sum(1 for o in outcomes if o.passed),
        "neg_sw05_fitzpatrick_passed": fitz_ok,
        "fitzpatrick_delta_e_spread": round(fitz_spread, 4),
        "fitzpatrick_group_means": {k: round(v, 4) for k, v in fitz_means.items()},
        "cases": [o.to_dict() for o in outcomes],
    }

    md_lines = [
        "# SkinWrinkleBench-v1 Evaluation Dashboard (`SYN-RFC-0079`)",
        "",
        f"- **Mode**: `{mode}` · **Overall**: `{'PASS' if all_passed else 'FAIL'}` ({summary['cases_passed']}/{summary['case_count']} cases)",
        f"- **NEG-SW05 Fitzpatrick I–VI Parity**: `{'PASS' if fitz_ok else 'FAIL'}` (spread = `{fitz_spread:.3f}` <= `{gates['max_fitzpatrick_delta_e_spread']}`)",
        "",
        "| Case ID | Domain | Fitzpatrick | 3-Loop | Dual-State Angle (°) | Acutance Gain (%) | Delit ΔE | Status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for o in outcomes:
        md_lines.append(
            f"| `{o.case_id}` | {o.domain} | {o.fitzpatrick_group} | "
            f"{'PASS' if o.topology_passed else 'FAIL'} | {o.dual_state_angle_deg:.2f}° | "
            f"{o.acutance_gain_pct:+.1f}% | {o.delit_delta_e:.2f} | {'PASS' if o.passed else 'FAIL'} |"
        )
    dashboard_path = output_dir / "skin_wrinkle_bench_dashboard.md"
    dashboard_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    summary_path = output_dir / "skin_wrinkle_bench_summary.json"
    summary["dashboard_path"] = str(dashboard_path)
    summary["summary_path"] = str(summary_path)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run SkinWrinkleBench-v1 (SYN-RFC-0079)")
    parser.add_argument("--mode", choices=["fast", "replay"], default="fast")
    parser.add_argument("--output-dir", default="outputs/skin_wrinkle_bench")
    parser.add_argument("--json", action="store_true", default=False)
    args = parser.parse_args(argv)

    summary = run_skin_wrinkle_bench(
        output_dir=Path(args.output_dir),
        mode=cast(Literal["fast", "replay"], args.mode),
    )
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"SkinWrinkleBench-v1 ({args.mode}): {'PASS' if summary['passed'] else 'FAIL'} "
            f"({summary['cases_passed']}/{summary['case_count']}) "
            f"fitz_spread={summary['fitzpatrick_delta_e_spread']} "
            f"dashboard={summary['dashboard_path']}"
        )
    return int(summary["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
