# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""WGP-Calib-v1 Four-Oracle Independent Verifier for ``WGP-Geo -> 3D`` Correctness.

Implements ``PLAN-WGP-CALIB-V1 PR-WC02`` (Tier 3 ``synapse.bench``):
  1. **Oracle 1 (Closed-Form Math)**: independent welded signed volume, surface area, centroid,
     Euler characteristic ``chi = V - E + F``, open boundary loops, mirror winding, & cavity slice.
  2. **Oracle 2 (Differential C++20 Kernel)**: invokes ``@aether//tools:wgp_profile_sweep_oracle``
     and asserts Chamfer, volume, and Euler parity against Python ``WgpGeoCompiler``.
  3. **Oracle 3 (External GLB Round-Trip)**: reloads exported binary ``.glb`` via independent
     ``trimesh`` (or pure-NumPy glTF 2.0 fallback) to verify binary/geometry fidelity.
  4. **Oracle 4 (Parametric Sweep)**: sweeps ``@param`` across ``[min, default, max]`` with
     ``strict_determinism_check=True`` verifying manifoldness and volume monotonicity.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench._wgp_calib_mesh import (
    MeshMassAndTopology,
    _surface_chamfer_mm,
    compute_mesh_mass_and_topology,
)
from synapse.bench.wgp_calib_models import (
    PartAnalyticTruth,
    WgpCalibSpec,
    build_wgp_calib_v1_models,
)
from synapse.bench.wgp_roundtrip_gt import (
    _mask_has_interior_cavity,
    extract_exact_mesh_slice_stack,
)
from synapse.bench.wgp_roundtrip_staging import load_staged_mesh_file
from synapse.recon.wgp_geo import (
    CompiledWgpAsset,
    ExtrudeOp,
    PrimOp,
    RevolveOp,
    compile_wgp_geo_blueprint,
)
from synapse.recon.wgp_geo.operators import evaluate_geo_operator

__all__ = [
    "MeshMassAndTopology",
    "WgpCalibItemResult",
    "WgpCalibSuiteReport",
    "compute_mesh_mass_and_topology",
    "run_wgp_calib_verification_suite",
]


def _check_analytic_oracle(
    spec: WgpCalibSpec,
    compiled: CompiledWgpAsset,
) -> tuple[bool, list[str], dict[str, Any]]:
    failures: list[str] = []
    part_map = {p.part_id: p for p in compiled.parts}
    part_metrics: dict[str, MeshMassAndTopology] = {
        pid: compute_mesh_mass_and_topology(pm.vertices, pm.faces) for pid, pm in part_map.items()
    }
    merged_m = compute_mesh_mass_and_topology(compiled.merged_vertices, compiled.merged_faces)

    part_reports: list[dict[str, Any]] = []
    truth_by_id: dict[str, PartAnalyticTruth] = {t.part_id: t for t in spec.part_truths}

    for pid, pm in part_metrics.items():
        tr = truth_by_id.get(pid)
        vol_err_pct: float | None = None
        area_err_pct: float | None = None
        if pm.non_manifold_edges > 0:
            failures.append(f"part '{pid}': non_manifold_edges={pm.non_manifold_edges} > 0")
        if tr is not None:
            if tr.require_watertight and pm.boundary_edges > 0:
                failures.append(
                    f"part '{pid}': boundary_edges={pm.boundary_edges} (expected watertight)"
                )
            if tr.require_positive_volume and pm.signed_volume_m3 <= 0.0:
                failures.append(
                    f"part '{pid}': signed_volume_m3={pm.signed_volume_m3:.6e} <= 0 (inverted winding)"
                )
            if tr.expected_volume_m3 is not None:
                rel = abs(pm.signed_volume_m3 - tr.expected_volume_m3) / max(
                    tr.expected_volume_m3, 1e-12
                )
                vol_err_pct = rel * 100.0
                if rel > tr.volume_rel_tol:
                    failures.append(
                        f"part '{pid}': volume err {vol_err_pct:.2f}% > {tr.volume_rel_tol * 100:.2f}% "
                        f"(got {pm.signed_volume_m3:.6e}, expected {tr.expected_volume_m3:.6e})"
                    )
            if tr.expected_surface_area_m2 is not None:
                rel_a = abs(pm.surface_area_m2 - tr.expected_surface_area_m2) / max(
                    tr.expected_surface_area_m2, 1e-12
                )
                area_err_pct = rel_a * 100.0
                if rel_a > tr.area_rel_tol:
                    failures.append(
                        f"part '{pid}': area err {area_err_pct:.2f}% > {tr.area_rel_tol * 100:.2f}%"
                    )
            if tr.expected_euler_chi is not None and pm.euler_chi != tr.expected_euler_chi:
                failures.append(
                    f"part '{pid}': euler_chi={pm.euler_chi} != expected {tr.expected_euler_chi}"
                )
            if (
                tr.expected_open_loop_count is not None
                and pm.open_loop_count != tr.expected_open_loop_count
            ):
                failures.append(
                    f"part '{pid}': open_loop_count={pm.open_loop_count} != {tr.expected_open_loop_count}"
                )
            if (
                tr.expected_mirror_pair_of is not None
                and tr.expected_mirror_pair_of in part_metrics
            ):
                src_m = part_metrics[tr.expected_mirror_pair_of]
                if abs(pm.centroid_m[0] + src_m.centroid_m[0]) > 5e-4:
                    failures.append(
                        f"part '{pid}': X-mirror centroid mismatch ({pm.centroid_m[0]:.4f} vs {-src_m.centroid_m[0]:.4f})"
                    )
                if pm.signed_volume_m3 <= 0.0:
                    failures.append(f"part '{pid}': mirrored copy has inverted winding")

        part_reports.append(
            {
                "part_id": pid,
                "signed_volume_m3": round(pm.signed_volume_m3, 8),
                "surface_area_m2": round(pm.surface_area_m2, 6),
                "euler_chi": pm.euler_chi,
                "boundary_edges": pm.boundary_edges,
                "non_manifold_edges": pm.non_manifold_edges,
                "open_loop_count": pm.open_loop_count,
                "volume_err_pct": round(vol_err_pct, 4) if vol_err_pct is not None else None,
                "area_err_pct": round(area_err_pct, 4) if area_err_pct is not None else None,
            }
        )

    total_vol_err_pct: float | None = None
    if spec.expected_total_volume_m3 is not None:
        rel_tot = abs(merged_m.signed_volume_m3 - spec.expected_total_volume_m3) / max(
            spec.expected_total_volume_m3, 1e-12
        )
        total_vol_err_pct = rel_tot * 100.0
        if rel_tot > spec.total_volume_rel_tol:
            failures.append(
                f"total volume err {total_vol_err_pct:.2f}% > {spec.total_volume_rel_tol * 100:.2f}%"
            )

    cavity_verified: bool | None = None
    cavity_ring_area_m2: float | None = None
    if spec.require_interior_cavity_slice:
        slices, _ts, _cav_cnt = extract_exact_mesh_slice_stack(
            compiled.merged_vertices,
            compiled.merged_faces,
            axis="Y",
            num_slices=1,
            grid_size=72,
            t_range=(spec.cavity_slice_t, spec.cavity_slice_t),
        )
        cavity_verified = bool(_mask_has_interior_cavity(slices[0]))
        if not cavity_verified:
            failures.append(
                f"expected interior cavity at slice t={spec.cavity_slice_t:.2f} not detected"
            )
        if spec.expected_cavity_ring_area_m2 is not None:
            # Measure cross-sectional ring area on the cavity-bearing part (or merged mesh)
            # at higher grid resolution using exact padded slice-plane world bounds.
            ring_verts = compiled.merged_vertices
            ring_faces = compiled.merged_faces
            if len(compiled.parts) > 1:
                for p in compiled.parts:
                    psl, _, _ = extract_exact_mesh_slice_stack(
                        p.vertices,
                        p.faces,
                        axis="Y",
                        num_slices=1,
                        grid_size=64,
                        t_range=(spec.cavity_slice_t, spec.cavity_slice_t),
                    )
                    if _mask_has_interior_cavity(psl[0]):
                        ring_verts = p.vertices
                        ring_faces = p.faces
                        break
            ring_grid = 128
            ring_slices, _, _ = extract_exact_mesh_slice_stack(
                ring_verts,
                ring_faces,
                axis="Y",
                num_slices=1,
                grid_size=ring_grid,
                t_range=(spec.cavity_slice_t, spec.cavity_slice_t),
            )
            if len(ring_verts) > 0 and ring_slices[0].size > 0:
                rbmin = np.min(np.asarray(ring_verts, dtype=np.float64), axis=0)
                rbmax = np.max(np.asarray(ring_verts, dtype=np.float64), axis=0)
                dx_raw = float(rbmax[0] - rbmin[0])
                dz_raw = float(rbmax[2] - rbmin[2])
                pad_x = max(0.06 * dx_raw, 1e-4)
                pad_z = max(0.06 * dz_raw, 1e-4)
                span_x = dx_raw + 2.0 * pad_x
                span_z = dz_raw + 2.0 * pad_z
                cell_area = (span_x / float(ring_grid - 1)) * (span_z / float(ring_grid - 1))
                cavity_ring_area_m2 = float(np.sum(ring_slices[0])) * cell_area
                rel_ring = abs(cavity_ring_area_m2 - spec.expected_cavity_ring_area_m2) / max(
                    spec.expected_cavity_ring_area_m2, 1e-12
                )
                if rel_ring > 0.20:
                    failures.append(
                        f"cavity ring area {cavity_ring_area_m2:.6f} m^2 deviates "
                        f"{rel_ring * 100:.1f}% from expected "
                        f"{spec.expected_cavity_ring_area_m2:.6f} m^2 (> 20%)"
                    )

    if spec.require_grounded_y_zero and abs(merged_m.bounds_min[1]) > 0.0025:
        failures.append(
            f"grounding check failed: min_y={merged_m.bounds_min[1]:.5f} m (expected ~0.0)"
        )

    return (
        len(failures) == 0,
        failures,
        {
            "total_signed_volume_m3": round(merged_m.signed_volume_m3, 8),
            "total_surface_area_m2": round(merged_m.surface_area_m2, 6),
            "total_volume_err_pct": round(total_vol_err_pct, 4)
            if total_vol_err_pct is not None
            else None,
            "total_euler_chi": merged_m.euler_chi,
            "non_manifold_edges": merged_m.non_manifold_edges,
            "cavity_verified": cavity_verified,
            "cavity_ring_area_m2": round(cavity_ring_area_m2, 6)
            if cavity_ring_area_m2 is not None
            else None,
            "parts": part_reports,
        },
    )


def _check_aether_cpp_oracle(
    spec: WgpCalibSpec,
    aether_oracle_bin: Path | None,
    *,
    require_aether_oracle: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    if not spec.diff_oracle_parts:
        return True, [], {"enabled": False, "status": "not_applicable", "checked_parts": []}
    if aether_oracle_bin is None or not aether_oracle_bin.is_file():
        if require_aether_oracle:
            return (
                False,
                [
                    f"Oracle 2 required (--require-aether-oracle) but binary not found: {aether_oracle_bin}"
                ],
                {"enabled": False, "status": "missing_required_binary", "checked_parts": []},
            )
        return True, [], {"enabled": False, "status": "skipped_offline", "checked_parts": []}

    failures: list[str] = []
    checked: list[dict[str, Any]] = []
    part_specs = {p.part_id: p for p in spec.blueprint.parts}
    defaults = {p.name: p.default_value for p in spec.blueprint.params}

    for pid in spec.diff_oracle_parts:
        pspec = part_specs.get(pid)
        if pspec is None:
            continue
        op = pspec.operator
        payload: dict[str, Any] | None = None
        if isinstance(op, PrimOp):
            payload = {
                "op": "prim",
                "kind": op.kind,
                "size_m": list(op.size_m),
                "radius_m": op.radius_m,
                "minor_radius_m": op.minor_radius_m,
                "height_m": op.height_m,
                "radial_segments": op.radial_segments,
                "rings": op.rings,
                "include_mesh": True,
            }
        elif isinstance(op, RevolveOp):
            payload = {
                "op": "revolve",
                "axis": op.axis,
                "angle_deg": op.angle_deg,
                "radial_segments": op.radial_segments,
                "min_wall_mm": op.min_wall_mm,
                "profile_rz": [list(pt) for pt in op.profile_rz],
                "include_mesh": True,
            }
        elif isinstance(op, ExtrudeOp):
            payload = {
                "op": "extrude",
                "axis": op.axis,
                "depth_m": op.depth_m,
                "taper_deg": op.taper_deg,
                "open_start_cap": op.open_start_cap,
                "open_end_cap": op.open_end_cap,
                "outer_loop_2d": [list(pt) for pt in op.outer_loop_2d],
                "hole_loops_2d": [[list(pt) for pt in h] for h in op.hole_loops_2d],
                "include_mesh": True,
            }
        if payload is None:
            continue

        proc = subprocess.run(  # noqa: S603
            [str(aether_oracle_bin.resolve())],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            failures.append(
                f"C++ oracle failed on '{pid}' (rc={proc.returncode}): {proc.stdout[:180]}"
            )
            continue
        cpp_res = json.loads(proc.stdout)
        cpp_v = np.asarray(cpp_res["vertices"], dtype=np.float64)
        cpp_f = np.asarray(cpp_res["faces"], dtype=np.int64)
        cpp_chi = int(cpp_res["euler_chi"])
        cpp_vol = float(cpp_res["signed_volume_m3"])

        py_v, py_f, _ = evaluate_geo_operator(op, params=defaults, base_dir=None, parts_cache={})
        py_m = compute_mesh_mass_and_topology(py_v, py_f)

        chamfer_mm = _surface_chamfer_mm(py_v, py_f, cpp_v, cpp_f)
        vol_diff_pct = (
            abs(py_m.signed_volume_m3 - cpp_vol) / max(abs(cpp_vol), 1e-12) * 100.0
            if abs(cpp_vol) > 1e-9
            else 0.0
        )
        chi_match = py_m.euler_chi == cpp_chi
        if not chi_match:
            failures.append(f"C++ diff '{pid}': euler_chi py={py_m.euler_chi} != cpp={cpp_chi}")
        if chamfer_mm > 1.2:
            failures.append(f"C++ diff '{pid}': Chamfer={chamfer_mm:.3f} mm > 1.2 mm")
        if abs(cpp_vol) > 1e-9 and vol_diff_pct > 2.0:
            failures.append(f"C++ diff '{pid}': volume diff={vol_diff_pct:.2f}% > 2.0%")

        checked.append(
            {
                "part_id": pid,
                "op": op.op,
                "chamfer_mm": round(chamfer_mm, 4),
                "vol_diff_pct": round(vol_diff_pct, 4),
                "py_euler_chi": py_m.euler_chi,
                "cpp_euler_chi": cpp_chi,
                "chi_match": chi_match,
            }
        )

    return len(failures) == 0, failures, {"enabled": True, "checked_parts": checked}


def _check_glb_external_oracle(
    compiled: CompiledWgpAsset,
    glb_path: Path,
) -> tuple[bool, list[str], dict[str, Any]]:
    failures: list[str] = []
    if not glb_path.is_file() or glb_path.stat().st_size < 64:
        return False, ["exported GLB missing or truncated"], {"validator": "none"}

    raw_header = glb_path.read_bytes()[:4]
    from synapse.io.glb import GLB_MAGIC_BYTES

    if raw_header != GLB_MAGIC_BYTES:
        return False, ["exported GLB lacks valid glTF magic header"], {"validator": "none"}

    validator_name = "numpy_glb"
    try:
        import trimesh
    except ImportError:
        re_v, re_f = load_staged_mesh_file(glb_path)
    else:
        try:
            loaded: Any = trimesh.load(str(glb_path), force="mesh")
            re_v = np.asarray(loaded.vertices, dtype=np.float64)
            re_f = np.asarray(loaded.faces, dtype=np.int64)
            validator_name = "trimesh"
        except Exception as exc:
            return (
                False,
                [f"trimesh failed to parse exported GLB '{glb_path.name}': {exc}"],
                {"validator": "trimesh", "error": str(exc)},
            )

    if len(re_v) != len(compiled.merged_vertices) or len(re_f) != len(compiled.merged_faces):
        failures.append(
            f"GLB roundtrip count mismatch: loaded V={len(re_v)},F={len(re_f)} vs "
            f"compiled V={len(compiled.merged_vertices)},F={len(compiled.merged_faces)}"
        )
    # Lexicographically sort vertices so comparison is invariant to glTF scene-node ordering
    if len(re_v) == len(compiled.merged_vertices) and len(re_v) > 0:
        ref_v = compiled.merged_vertices.astype(np.float64)
        ord_re = np.lexsort(
            (np.round(re_v[:, 2], 5), np.round(re_v[:, 1], 5), np.round(re_v[:, 0], 5))
        )
        ord_ref = np.lexsort(
            (np.round(ref_v[:, 2], 5), np.round(ref_v[:, 1], 5), np.round(ref_v[:, 0], 5))
        )
        max_drift = float(np.max(np.abs(re_v[ord_re] - ref_v[ord_ref])))
    else:
        max_drift = 999.0
    if max_drift > 1e-5:
        failures.append(f"GLB vertex drift {max_drift:.3e} m > 1e-5 m")

    re_m = compute_mesh_mass_and_topology(re_v, re_f)
    ref_m = compute_mesh_mass_and_topology(compiled.merged_vertices, compiled.merged_faces)
    if abs(re_m.surface_area_m2 - ref_m.surface_area_m2) > max(1e-5, 1e-4 * ref_m.surface_area_m2):
        failures.append(
            f"GLB surface area drift: reloaded={re_m.surface_area_m2:.6f} vs compiled={ref_m.surface_area_m2:.6f}"
        )
    if ref_m.boundary_edges == 0 and re_m.boundary_edges != 0:
        failures.append(
            f"GLB watertightness lost on reload: boundary_edges={re_m.boundary_edges} (expected 0)"
        )
    if ref_m.signed_volume_m3 > 1e-9:
        vol_tol = max(1e-7, 1e-3 * abs(ref_m.signed_volume_m3))
        if abs(re_m.signed_volume_m3 - ref_m.signed_volume_m3) > vol_tol:
            failures.append(
                f"GLB signed volume drift: reloaded={re_m.signed_volume_m3:.6e} vs compiled={ref_m.signed_volume_m3:.6e}"
            )

    return (
        len(failures) == 0,
        failures,
        {
            "validator": validator_name,
            "glb_bytes": glb_path.stat().st_size,
            "reloaded_vertices": len(re_v),
            "reloaded_faces": len(re_f),
            "max_vertex_drift_m": max_drift,
            "watertight": re_m.boundary_edges == 0,
            "signed_volume_m3": round(re_m.signed_volume_m3, 8),
        },
    )


def _check_param_sweep_oracle(
    spec: WgpCalibSpec,
) -> tuple[bool, list[str], list[dict[str, Any]]]:
    failures: list[str] = []
    sweep_rows: list[dict[str, Any]] = []
    expect_positive_vol = (
        spec.expected_total_volume_m3 is not None and spec.expected_total_volume_m3 > 0.0
    )
    prev_scale_vol: tuple[float, float] | None = None
    for idx, overrides in enumerate(spec.param_sweep_cases):
        comp = compile_wgp_geo_blueprint(
            spec.blueprint,
            param_overrides=overrides,
            strict_determinism_check=True,
        )
        m = compute_mesh_mass_and_topology(comp.merged_vertices, comp.merged_faces)
        vol_ok = (not expect_positive_vol) or (m.signed_volume_m3 > 0.0)
        ok = comp.all_manifold and m.non_manifold_edges == 0 and m.valid_faces > 0 and vol_ok
        if not ok:
            failures.append(
                f"param_sweep[{idx}] {overrides} failed manifold/positive-volume check "
                f"(vol={m.signed_volume_m3:.6e})"
            )
        if expect_positive_vol and len(overrides) == 1:
            pname, pval = next(iter(overrides.items()))
            if pname.endswith("_scale") or pname in {"scale", "radius_scale", "height_scale"}:
                if (
                    prev_scale_vol is not None
                    and pval > prev_scale_vol[0] + 1e-6
                    and m.signed_volume_m3 <= prev_scale_vol[1]
                ):
                    failures.append(
                        f"param_sweep[{idx}] {pname}={pval} violated volume monotonicity "
                        f"({m.signed_volume_m3:.6e} <= {prev_scale_vol[1]:.6e})"
                    )
                prev_scale_vol = (float(pval), float(m.signed_volume_m3))
        sweep_rows.append(
            {
                "overrides": overrides,
                "all_manifold": comp.all_manifold,
                "signed_volume_m3": round(m.signed_volume_m3, 8),
                "geometry_sha256": comp.geometry_sha256[:12],
                "passed": ok,
            }
        )
    return len(failures) == 0, failures, sweep_rows


@dataclass(frozen=True)
class WgpCalibItemResult:
    """Four-oracle verification outcome for one ``WGP-Calib-v1`` standard calibration model."""

    calib_id: str
    title: str
    category_group: str
    passed: bool
    failures: list[str]
    analytic_oracle: dict[str, Any]
    cpp_diff_oracle: dict[str, Any]
    glb_oracle: dict[str, Any]
    param_sweep_oracle: list[dict[str, Any]]
    glb_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "calib_id": self.calib_id,
            "title": self.title,
            "category_group": self.category_group,
            "passed": self.passed,
            "failures": self.failures,
            "analytic_oracle": self.analytic_oracle,
            "cpp_diff_oracle": self.cpp_diff_oracle,
            "glb_oracle": self.glb_oracle,
            "param_sweep_oracle": self.param_sweep_oracle,
            "glb_path": self.glb_path,
        }


@dataclass(frozen=True)
class WgpCalibSuiteReport:
    """Aggregated four-oracle report across all 10 ``WGP-Calib-v1`` standard models."""

    all_passed: bool
    model_count: int
    passed_count: int
    cpp_oracle_enabled: bool
    elapsed_ms: float
    results: list[WgpCalibItemResult] = field(default_factory=list)
    report_md_path: Path | None = None
    report_html_path: Path | None = None
    report_json_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": "WGP-Calib-v1",
            "spec_ref": "PLAN-WGP-CALIB-V1",
            "all_passed": self.all_passed,
            "model_count": self.model_count,
            "passed_count": self.passed_count,
            "cpp_oracle_enabled": self.cpp_oracle_enabled,
            "elapsed_ms": round(self.elapsed_ms, 2),
            "results": [r.to_dict() for r in self.results],
            "report_md_path": str(self.report_md_path) if self.report_md_path else None,
            "report_html_path": str(self.report_html_path) if self.report_html_path else None,
            "report_json_path": str(self.report_json_path) if self.report_json_path else None,
        }


def run_wgp_calib_verification_suite(
    *,
    aether_oracle_bin: Path | None = None,
    require_aether_oracle: bool = False,
    output_dir: Path | None = None,
    render_html_report: bool = False,
    calib_ids: list[str] | None = None,
    wgp_dir: Path | None = None,
) -> WgpCalibSuiteReport:
    """Run all 4 independent oracles across ``WGP-Calib-v1`` standard models (``WC01..WC10``)."""
    from synapse.recon.wgp_geo.schema import parse_wgp_geo_dsl, verify_wgp_geo_blueprint

    t0 = time.perf_counter()
    specs = build_wgp_calib_v1_models()
    if calib_ids:
        wanted = set(calib_ids)
        specs = [s for s in specs if s.calib_id in wanted]

    resolved_oracle = aether_oracle_bin
    if resolved_oracle is None:
        auto_cand = (
            Path(__file__).resolve().parents[4]
            / "aether"
            / "bazel-bin"
            / "tools"
            / "wgp_profile_sweep_oracle"
        )
        if auto_cand.is_file():
            resolved_oracle = auto_cand

    checked_wgp_dir = (
        wgp_dir
        if wgp_dir is not None
        else Path(__file__).resolve().parents[3] / "benchmarks" / "wgp_calib_v1"
    )

    results: list[WgpCalibItemResult] = []
    compiled_cache: dict[str, CompiledWgpAsset] = {}
    spec_cache: dict[str, WgpCalibSpec] = {}
    cpp_enabled = bool(resolved_oracle is not None and resolved_oracle.is_file())

    with tempfile.TemporaryDirectory(prefix="wgp_calib_") as tmp_s:
        glb_root = (output_dir / "glbs") if output_dir is not None else Path(tmp_s)
        glb_root.mkdir(parents=True, exist_ok=True)

        for spec in specs:
            blueprint_to_compile = spec.blueprint
            dsl_failures: list[str] = []
            if checked_wgp_dir.is_dir():
                matches = sorted(checked_wgp_dir.glob(f"{spec.calib_id}_*.wgp"))
                if matches:
                    try:
                        parsed_bp = parse_wgp_geo_dsl(matches[0].read_text(encoding="utf-8"))
                        verify_wgp_geo_blueprint(parsed_bp)
                        blueprint_to_compile = parsed_bp
                    except Exception as exc:
                        dsl_failures.append(
                            f"checked-in {matches[0].name} failed parse/verify: {exc}"
                        )

            glb_path = glb_root / f"{spec.calib_id}.glb"
            compiled = compile_wgp_geo_blueprint(
                blueprint_to_compile,
                export_glb_path=glb_path,
                strict_determinism_check=True,
            )
            compiled_cache[spec.calib_id] = compiled
            spec_cache[spec.calib_id] = spec

            ok1, f1, rep1 = _check_analytic_oracle(spec, compiled)
            ok2, f2, rep2 = _check_aether_cpp_oracle(
                spec,
                resolved_oracle,
                require_aether_oracle=require_aether_oracle,
            )
            ok3, f3, rep3 = _check_glb_external_oracle(compiled, glb_path)
            ok4, f4, rep4 = _check_param_sweep_oracle(spec)

            all_fail = [*dsl_failures, *f1, *f2, *f3, *f4]
            results.append(
                WgpCalibItemResult(
                    calib_id=spec.calib_id,
                    title=spec.title,
                    category_group=spec.category_group,
                    passed=(len(dsl_failures) == 0 and ok1 and ok2 and ok3 and ok4),
                    failures=all_fail,
                    analytic_oracle=rep1,
                    cpp_diff_oracle=rep2,
                    glb_oracle=rep3,
                    param_sweep_oracle=rep4,
                    glb_path=str(glb_path) if output_dir is not None else None,
                )
            )

    passed_cnt = sum(1 for r in results if r.passed)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    md_out: Path | None = None
    html_out: Path | None = None
    json_out: Path | None = None

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_out = output_dir / "wgp_calib_report.json"
        if render_html_report:
            md_out = output_dir / "wgp_calib_report.md"
            html_out = output_dir / "wgp_calib_report.html"

    rep = WgpCalibSuiteReport(
        all_passed=(passed_cnt == len(results) and len(results) > 0),
        model_count=len(results),
        passed_count=passed_cnt,
        cpp_oracle_enabled=cpp_enabled,
        elapsed_ms=elapsed_ms,
        results=results,
        report_md_path=md_out,
        report_html_path=html_out,
        report_json_path=json_out,
    )
    if json_out is not None:
        json_out.write_text(json.dumps(rep.to_dict(), indent=2), encoding="utf-8")
    if html_out is not None and md_out is not None and output_dir is not None:
        from synapse.bench.wgp_calib_report import (
            render_wgp_calib_inspection_html,
            render_wgp_calib_inspection_markdown,
        )

        md_out.write_text(
            render_wgp_calib_inspection_markdown(
                rep, spec_cache, compiled_cache, output_dir=output_dir
            ),
            encoding="utf-8",
        )
        html_out.write_text(
            render_wgp_calib_inspection_html(rep, spec_cache, compiled_cache),
            encoding="utf-8",
        )
    return rep
