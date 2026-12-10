# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""BlueprintBench-v1 manifest loader (NEG-BP09) & 4-recipe ablation harness (SYN-RFC-0077 PR-BP13B).

Provides:
- ``load_blueprint_bench_manifest``: Strict ``NEG-BP09`` + ``NEG-BP03`` manifest loader
  refusing any un-reviewed or tampered slot claiming ``approved`` / ``curated_gold``.
- ``run_blueprint_bench_ablation``: Deterministic fast CPU 4-recipe ablation benchmark
  (``R0`` coarse baseline → ``R1`` 512 single-axis hollow SDF → ``R2`` tri-planar 5-finger
  hand → ``R3`` pure-quad limb loft + multi-part assembly & zero-penetration scalp hair)
  and zero-CDN self-contained HTML ablation report export.
"""

from __future__ import annotations

import html
import json
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.bench.blueprint_curator import (
    _validate_hex_digest,
    validate_rubric_for_approval,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io.png import encode_png_stdlib
from synapse.metrics.blueprint_fidelity import (
    compute_blueprint_fidelity_metrics,
    compute_finger_separation_score,
)
from synapse.recon.blueprint.assembler import (
    AssembledPartMesh,
    SocketPose,
    assemble_scalp_hair,
    assemble_seam_loop_bridge,
)
from synapse.recon.blueprint.quad_loft import QuadLoftConfig, loft_part_from_blueprint
from synapse.recon.blueprint.slice_sdf import SliceGrowthConfig, grow_part_from_blueprint
from synapse.recon.geometry.topology import compute_normals

BenchMode = Literal["fast", "curated"]


@dataclass(frozen=True)
class BlueprintBenchSlot:
    """Validated entry from ``benchmarks/blueprint_bench/manifest_v1.json``."""

    slot_id: str
    tier: str
    domain_category: str
    growth_engine: str
    is_assembly: bool
    review_status: str
    training_allowed: bool
    input_pack_sha256: str
    reference_mesh_sha256: str
    simhash64_2d: str
    reviewer: str | None = None


@dataclass(frozen=True)
class BlueprintBenchManifest:
    """Loaded ``BlueprintBench-v1`` manifest after strict ``NEG-BP09`` audit."""

    schema_version: str
    benchmark_name: str
    slots: list[BlueprintBenchSlot]
    approved_slots: list[BlueprintBenchSlot]


@dataclass(frozen=True)
class BlueprintAblationRecipeRow:
    """Measured ablation row comparing one recipe against SYN-RFC-0077 gates."""

    recipe_id: str
    description: str
    slice_section_iou: float
    finger_separation_score: float
    quad_ratio: float
    is_manifold: bool
    hair_penetration_ratio: float
    elapsed_ms: float
    passed: bool
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "description": self.description,
            "slice_section_iou": round(self.slice_section_iou, 6),
            "finger_separation_score": round(self.finger_separation_score, 6),
            "quad_ratio": round(self.quad_ratio, 6),
            "is_manifold": self.is_manifold,
            "hair_penetration_ratio": round(self.hair_penetration_ratio, 6),
            "elapsed_ms": round(self.elapsed_ms, 2),
            "passed": self.passed,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class BlueprintBenchReport:
    """Full ``BlueprintBench-v1`` evaluation summary and exported artifact paths."""

    mode: BenchMode
    all_passed: bool
    approved_gold_count: int
    total_manifest_slots: int
    recipes: list[BlueprintAblationRecipeRow] = field(default_factory=list)
    report_md_path: Path | None = None
    report_html_path: Path | None = None
    report_json_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark": "BlueprintBench-v1",
            "spec_ref": "SYN-RFC-0077",
            "mode": self.mode,
            "all_passed": self.all_passed,
            "approved_gold_count": self.approved_gold_count,
            "total_manifest_slots": self.total_manifest_slots,
            "recipes": [r.to_dict() for r in self.recipes],
            "report_md_path": str(self.report_md_path) if self.report_md_path else None,
            "report_html_path": str(self.report_html_path) if self.report_html_path else None,
            "report_json_path": str(self.report_json_path) if self.report_json_path else None,
        }


def load_blueprint_bench_manifest(
    manifest_path: Path,
    *,
    require_approved_only: bool = False,
) -> BlueprintBenchManifest:
    """Load ``manifest_v1.json`` and enforce strict ``NEG-BP09`` & ``NEG-BP03`` admission gates."""
    if not manifest_path.is_file():
        raise AssetNotFoundError(
            f"BlueprintBench-v1 manifest not found: {manifest_path}",
            agent_fix_hint="Pass benchmarks/blueprint_bench/manifest_v1.json.",
        )
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Malformed JSON in BlueprintBench manifest '{manifest_path}': {exc}",
            agent_fix_hint="Fix JSON syntax in manifest_v1.json.",
        ) from exc

    if not isinstance(raw, dict) or raw.get("schema_version") != "blueprint_bench_manifest.v1":
        raise ContractValidationError(
            f"Invalid BlueprintBench manifest schema_version at '{manifest_path}'.",
            agent_fix_hint="Expected schema_version='blueprint_bench_manifest.v1'.",
        )
    slots_raw = raw.get("slots")
    if not isinstance(slots_raw, list):
        raise ContractValidationError(
            f"BlueprintBench manifest '{manifest_path}' is missing 'slots' list.",
            agent_fix_hint="Restore the 10-slot schema in manifest_v1.json.",
        )

    parsed_slots: list[BlueprintBenchSlot] = []
    approved_slots: list[BlueprintBenchSlot] = []

    for entry in slots_raw:
        if not isinstance(entry, dict):
            raise ContractValidationError(
                "Each entry in manifest_v1.json 'slots' must be a JSON object.",
                agent_fix_hint="Fix malformed slot object in manifest_v1.json.",
            )
        slot_id = str(entry.get("slot_id", "")).strip()
        review_status = str(entry.get("review_status", "")).strip()
        training_allowed = bool(entry.get("training_allowed", False))

        if training_allowed:
            raise ContractValidationError(
                f"NEG-BP03 violation: BlueprintBench slot '{slot_id}' has training_allowed=true.",
                agent_fix_hint="All Nano Banana 3 evaluation testset assets MUST keep training_allowed=false.",
            )

        if review_status == "curated_gold":
            raise ContractValidationError(
                f"NEG-BP09 violation: slot '{slot_id}' claims raw status 'curated_gold' without "
                "signed human approval ('approved' + human_review record).",
                agent_fix_hint="Promote slots exclusively through 'synapse recon blueprint curate approve'.",
            )

        reviewer_name: str | None = None
        pack_sha = str(entry.get("input_pack_sha256", "")).strip()
        mesh_sha = str(entry.get("reference_mesh_sha256", "")).strip()
        simhash = str(entry.get("simhash64_2d", "")).strip()

        if review_status == "approved":
            hr = entry.get("human_review")
            if not isinstance(hr, dict) or hr.get("status") != "approved":
                raise ContractValidationError(
                    f"NEG-BP09 violation: approved slot '{slot_id}' is missing a valid "
                    "human_review object with status='approved'.",
                    agent_fix_hint="Run 'curate approve' to record human Rubric sign-off before marking approved.",
                )
            reviewer_name = str(hr.get("reviewer", "")).strip()
            if not reviewer_name:
                raise ContractValidationError(
                    f"NEG-BP09 violation: approved slot '{slot_id}' has empty human_review.reviewer.",
                    agent_fix_hint="Re-approve slot with --reviewer <handle>.",
                )
            rubric_raw = hr.get("rubric")
            if not isinstance(rubric_raw, dict):
                raise ContractValidationError(
                    f"NEG-BP09 violation: approved slot '{slot_id}' is missing human_review.rubric.",
                    agent_fix_hint="All 6 Rubric items R1..R6 must be signed before approval.",
                )
            validate_rubric_for_approval({str(k): str(v) for k, v in rubric_raw.items()})
            pack_sha = _validate_hex_digest(
                pack_sha, field_name="input_pack_sha256", expected_len=64
            )
            mesh_sha = _validate_hex_digest(
                mesh_sha, field_name="reference_mesh_sha256", expected_len=64
            )
            simhash = _validate_hex_digest(simhash, field_name="simhash64_2d", expected_len=16)

        slot_obj = BlueprintBenchSlot(
            slot_id=slot_id,
            tier=str(entry.get("tier", "")),
            domain_category=str(entry.get("domain_category", "")),
            growth_engine=str(entry.get("growth_engine", "")),
            is_assembly=bool(entry.get("is_assembly", False)),
            review_status=review_status,
            training_allowed=training_allowed,
            input_pack_sha256=pack_sha,
            reference_mesh_sha256=mesh_sha,
            simhash64_2d=simhash,
            reviewer=reviewer_name,
        )
        parsed_slots.append(slot_obj)
        if review_status == "approved":
            approved_slots.append(slot_obj)

    if require_approved_only and not approved_slots:
        raise AssetNotFoundError(
            f"BlueprintBench-v1 curated mode requires >= 1 human-approved gold slot in '{manifest_path}', "
            "but approved_gold_count=0.",
            agent_fix_hint=(
                "Stage Nano Banana 3 packs, run 'synapse recon blueprint curate build-review' & "
                "'curate approve', or run with --mode fast for synthetic CPU ablation."
            ),
        )

    return BlueprintBenchManifest(
        schema_version=str(raw["schema_version"]),
        benchmark_name=str(raw.get("benchmark_name", "BlueprintBench-v1")),
        slots=parsed_slots,
        approved_slots=approved_slots,
    )


def _write_png(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(encode_png_stdlib(rgb))


def _make_wire_ortho(w: int, h: int, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    ix0, ix1 = int(w * x0), int(w * x1)
    iy0, iy1 = int(h * y0), int(h * y1)
    img[iy0 : iy0 + 2, ix0:ix1] = (15, 15, 15)
    img[iy1 - 2 : iy1, ix0:ix1] = (15, 15, 15)
    img[iy0:iy1, ix0 : ix0 + 2] = (15, 15, 15)
    img[iy0:iy1, ix1 - 2 : ix1] = (15, 15, 15)
    img[(iy0 + iy1) // 2, ix0:ix1] = (20, 20, 20)
    return img


def _make_mug_pack(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    _write_png(root / "front.png", _make_wire_ortho(96, 96, 0.20, 0.80, 0.15, 0.85))
    _write_png(root / "right.png", _make_wire_ortho(96, 96, 0.20, 0.80, 0.15, 0.85))
    rows, cols, cell = 4, 4, 48
    sheet = np.full((rows * cell, cols * cell, 3), 255, dtype=np.uint8)
    yy, xx = np.mgrid[0:cell, 0:cell]
    cy = cx = cell / 2.0
    inner = cell - 8
    for idx in range(rows * cols):
        r, c = divmod(idx, cols)
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        m = rr <= 0.30 * inner
        if idx >= 3:
            m &= rr >= 0.14 * inner
        tile = np.full((cell, cell, 3), 255, dtype=np.uint8)
        tile[m] = (18, 18, 18)
        sheet[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = tile
    _write_png(root / "slices_y.png", sheet)
    manifest: dict[str, Any] = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "bench_mug_hollow",
        "domain_category": "generic_rigid",
        "wearable_slot": "PropSlot",
        "growth_engine": "slice_sdf_512",
        "metric_bbox_m": [0.10, 0.12, 0.10],
        "ortho_views": [
            {"view_id": "front", "relpath": "front.png", "resolution_tier": "2k"},
            {"view_id": "right", "relpath": "right.png", "resolution_tier": "2k"},
        ],
        "slice_sheets": [
            {
                "axis": "Y",
                "relpath": "slices_y.png",
                "grid_rows": 4,
                "grid_cols": 4,
                "resolution_tier": "4k",
            }
        ],
        "training_allowed": False,
    }
    (root / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _make_hand_triplanar_pack(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    rows, cols, cell = 4, 4, 72
    inset = 4
    g = cell - 2 * inset
    xs = np.linspace(0.0, 1.0, g)
    ys = np.linspace(0.0, 1.0, g)
    zs = np.linspace(0.0, 1.0, g)
    xg, yg, zg = np.meshgrid(xs, ys, zs, indexing="ij")
    palm = (xg >= 0.12) & (xg <= 0.88) & (yg >= 0.08) & (yg <= 0.44) & (zg >= 0.36) & (zg <= 0.64)
    fingers = np.zeros_like(palm)
    for fx in (0.16, 0.33, 0.50, 0.67, 0.84):
        r2 = (xg - fx) ** 2 + (zg - 0.50) ** 2
        fingers |= (yg >= 0.40) & (yg <= 0.90) & (r2 <= 0.048**2)
    occ = palm | fingers

    t_vals = np.linspace(0.03, 0.97, rows * cols)
    for ax_name in ("X", "Y", "Z"):
        sheet = np.full((rows * cell, cols * cell, 3), 255, dtype=np.uint8)
        for idx, t in enumerate(t_vals):
            r, c = divmod(idx, cols)
            k = int(np.clip(round(float(t) * (g - 1)), 0, g - 1))
            if ax_name == "Y":
                sl = occ[:, k, :].T[::-1, :]
            elif ax_name == "X":
                sl = occ[k, :, :][::-1, :]
            else:
                sl = occ[:, :, k].T[::-1, :]
            tile = np.full((cell, cell, 3), 255, dtype=np.uint8)
            tile[inset : inset + g, inset : inset + g][sl] = (15, 15, 15)
            sheet[r * cell : (r + 1) * cell, c * cell : (c + 1) * cell] = tile
        _write_png(root / f"slices_{ax_name.lower()}.png", sheet)

    manifest: dict[str, Any] = {
        "schema_version": "wireframe_blueprint_pack.v1",
        "part_id": "bench_hand_5finger",
        "domain_category": "hand_detail",
        "wearable_slot": "BodySkin",
        "growth_engine": "slice_triplanar_512",
        "metric_bbox_m": [0.10, 0.20, 0.04],
        "slice_sheets": [
            {"axis": "X", "relpath": "slices_x.png", "grid_rows": 4, "grid_cols": 4},
            {"axis": "Y", "relpath": "slices_y.png", "grid_rows": 4, "grid_cols": 4},
            {"axis": "Z", "relpath": "slices_z.png", "grid_rows": 4, "grid_cols": 4},
        ],
        "provenance": {"source": "nano_banana_3_web", "training_allowed": False},
    }
    (root / "part_manifest.v1.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _make_open_tube_part(
    part_id: str, y0: float, y1: float, radius: float, segs: int = 16
) -> AssembledPartMesh:
    thetas = np.linspace(0.0, 2.0 * np.pi, segs, endpoint=False)
    v_bot = np.stack([radius * np.cos(thetas), np.full(segs, y0), radius * np.sin(thetas)], axis=1)
    v_top = np.stack([radius * np.cos(thetas), np.full(segs, y1), radius * np.sin(thetas)], axis=1)
    verts = np.vstack([v_bot, v_top]).astype(np.float32)
    faces_l: list[tuple[int, int, int]] = []
    for i in range(segs):
        j = (i + 1) % segs
        faces_l.append((i, j, segs + j))
        faces_l.append((i, segs + j, segs + i))
    faces = np.asarray(faces_l, dtype=np.int32)
    normals = compute_normals(verts, faces).astype(np.float32)
    return AssembledPartMesh(
        part_id=part_id,
        wearable_slot="BodySkin",
        domain_category="limb_organic",
        vertices=verts,
        faces=faces,
        normals=normals,
        is_manifold=True,
        is_watertight=False,
        sockets={
            "socket_bottom": SocketPose(
                "socket_bottom",
                np.array([0.0, y0, 0.0], dtype=np.float64),
                np.array([0.0, -1.0, 0.0], dtype=np.float64),
                radius,
            ),
            "socket_top": SocketPose(
                "socket_top",
                np.array([0.0, y1, 0.0], dtype=np.float64),
                np.array([0.0, 1.0, 0.0], dtype=np.float64),
                radius,
            ),
        },
    )


def _make_sphere_part(part_id: str, radius: float, slot: str, cat: str) -> AssembledPartMesh:
    v = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.float64
    )
    f = np.array(
        [[0, 2, 4], [4, 2, 1], [1, 2, 5], [5, 2, 0], [4, 3, 0], [1, 3, 4], [5, 3, 1], [0, 3, 5]],
        dtype=np.int64,
    )
    verts = (v * radius).astype(np.float32)
    faces = f.astype(np.int32)
    return AssembledPartMesh(
        part_id=part_id,
        wearable_slot=slot,
        domain_category=cat,
        vertices=verts,
        faces=faces,
        normals=compute_normals(verts, faces).astype(np.float32),
        is_manifold=True,
        is_watertight=True,
    )


def _render_bench_html(report: BlueprintBenchReport) -> str:
    rows = []
    for r in report.recipes:
        badge = '<span class="ok">PASS</span>' if r.passed else '<span class="fail">FAIL</span>'
        rows.append(
            f"<tr><td><code>{html.escape(r.recipe_id)}</code></td>"
            f"<td>{html.escape(r.description)}</td>"
            f"<td>{r.slice_section_iou:.3f}</td>"
            f"<td>{r.finger_separation_score:.2f}</td>"
            f"<td>{r.quad_ratio:.2f}</td>"
            f"<td>{'Yes' if r.is_manifold else 'No'}</td>"
            f"<td>{r.hair_penetration_ratio:.4f}</td>"
            f"<td>{r.elapsed_ms:.1f} ms</td>"
            f"<td>{badge}</td></tr>"
        )
    status = "ALL GATES PASSED" if report.all_passed else "GATE FAILURE"
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>BlueprintBench-v1 Ablation Report (SYN-RFC-0077)</title>
<style>
  body {{ margin:0; padding:20px; background:#0f1117; color:#e2e8f0;
         font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
  .panel {{ background:#181a20; border:1px solid #2a2f3d; border-radius:10px; padding:16px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; margin-top:12px; }}
  th, td {{ text-align:left; padding:8px 10px; border-bottom:1px solid #2a2f3d; }}
  th {{ color:#94a3b8; }}
  code {{ color:#c7d2fe; font-family:ui-monospace,Menlo,monospace; }}
  .ok {{ color:#10b981; font-weight:600; }}
  .fail {{ color:#ef4444; font-weight:600; }}
</style>
</head>
<body>
  <div class="panel">
    <h1>BlueprintBench-v1 · 4-Recipe Ablation Report ({status})</h1>
    <p>Mode: <code>{html.escape(report.mode)}</code> · Approved Curated Gold Slots:
       <code>{report.approved_gold_count}/{report.total_manifest_slots}</code> · Zero-CDN HTML</p>
    <table>
      <tr>
        <th>Recipe</th><th>Description</th><th>Slice IoU</th><th>Finger Sep</th>
        <th>Quad Ratio</th><th>2-Manifold</th><th>Hair Pen</th><th>Time</th><th>Gate</th>
      </tr>
      {"".join(rows)}
    </table>
  </div>
</body>
</html>
"""


def run_blueprint_bench_ablation(
    *,
    mode: BenchMode = "fast",
    manifest_path: Path | None = None,
    output_dir: Path | None = None,
) -> BlueprintBenchReport:
    """Run ``BlueprintBench-v1`` fast CPU 4-recipe ablation or curated manifest verification."""
    default_manifest = (
        Path(__file__).resolve().parents[3] / "benchmarks" / "blueprint_bench" / "manifest_v1.json"
    )
    mpath = manifest_path or default_manifest
    manifest = load_blueprint_bench_manifest(
        mpath,
        require_approved_only=(mode == "curated"),
    )

    recipes: list[BlueprintAblationRecipeRow] = []
    if mode == "curated":
        for slot in manifest.approved_slots:
            t_slot = time.perf_counter()
            cand_dirs = (
                (mpath.parent / "packs" / slot.slot_id).resolve(),
                (mpath.parent / slot.slot_id).resolve(),
            )
            slot_dir = next((d for d in cand_dirs if d.is_dir()), cand_dirs[0])
            if not slot_dir.is_dir():
                raise AssetNotFoundError(
                    f"Approved BlueprintBench slot '{slot.slot_id}' directory not found: {slot_dir}",
                    agent_fix_hint="Stage the approved slot's wireframe blueprint pack before running --mode curated.",
                )
            res = grow_part_from_blueprint(
                slot_dir,
                config=SliceGrowthConfig(target_layers=64, lateral_resolution=36, mode="single"),
            )
            sc = compute_blueprint_fidelity_metrics(
                ortho_silhouette_iou=res.mean_slice_section_iou,
                slice_section_iou=res.mean_slice_section_iou,
                is_manifold=res.is_manifold,
            )
            recipes.append(
                BlueprintAblationRecipeRow(
                    recipe_id=f"curated_{slot.slot_id}",
                    description=f"Curated approved slot {slot.slot_id} ({slot.domain_category})",
                    slice_section_iou=res.mean_slice_section_iou,
                    finger_separation_score=0.0,
                    quad_ratio=0.0,
                    is_manifold=res.is_manifold,
                    hair_penetration_ratio=0.0,
                    elapsed_ms=(time.perf_counter() - t_slot) * 1000.0,
                    passed=sc.passed_gates,
                    notes=f"curated_dir={slot_dir.name}",
                )
            )
    else:
        with tempfile.TemporaryDirectory(prefix="bp_bench_") as tmp_s:
            tmp = Path(tmp_s)
            mug_dir = _make_mug_pack(tmp / "mug")
            hand_dir = _make_hand_triplanar_pack(tmp / "hand")

            # R0: Coarse low-res single-axis baseline
            t0 = time.perf_counter()
            r0 = grow_part_from_blueprint(
                mug_dir,
                config=SliceGrowthConfig(target_layers=16, lateral_resolution=16, mode="single"),
            )
            recipes.append(
                BlueprintAblationRecipeRow(
                    recipe_id="R0_coarse_baseline",
                    description="16-layer coarse single-axis baseline (mug)",
                    slice_section_iou=r0.mean_slice_section_iou,
                    finger_separation_score=0.0,
                    quad_ratio=0.0,
                    is_manifold=r0.is_manifold,
                    hair_penetration_ratio=0.0,
                    elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    passed=r0.is_manifold and len(r0.faces) > 0,
                    notes="Baseline reference before 512-layer / tri-planar refinement",
                )
            )

            # R1: High-layer single-axis hollow SDF growth (honest un-clamped IoU)
            t1 = time.perf_counter()
            r1 = grow_part_from_blueprint(
                mug_dir,
                config=SliceGrowthConfig(target_layers=64, lateral_resolution=36, mode="single"),
            )
            sc1 = compute_blueprint_fidelity_metrics(
                ortho_silhouette_iou=r1.mean_slice_section_iou,
                slice_section_iou=r1.mean_slice_section_iou,
                is_manifold=r1.is_manifold,
            )
            recipes.append(
                BlueprintAblationRecipeRow(
                    recipe_id="R1_single_axis_hollow_sdf",
                    description="PCHIP narrow-band SDF growth preserving hollow mug cavity",
                    slice_section_iou=r1.mean_slice_section_iou,
                    finger_separation_score=0.0,
                    quad_ratio=0.0,
                    is_manifold=r1.is_manifold,
                    hair_penetration_ratio=0.0,
                    elapsed_ms=(time.perf_counter() - t1) * 1000.0,
                    passed=sc1.passed_gates
                    and r1.mean_slice_section_iou >= r0.mean_slice_section_iou - 0.02,
                    notes="Monotone PCHIP preserves interior mug cavity",
                )
            )

            # R2: Tri-planar 5-finger hand micro-structure growth (honest measured IoU)
            t2 = time.perf_counter()
            r2 = grow_part_from_blueprint(
                hand_dir,
                config=SliceGrowthConfig(
                    target_layers=96,
                    lateral_resolution=64,
                    mode="triplanar",
                    smooth_passes=0,
                ),
            )
            finger_y = round(0.68 * (r2.sdf_volume.shape[1] - 1))
            finger_mask = r2.sdf_volume[:, finger_y, :] < 0.0
            f_score, f_count = compute_finger_separation_score(
                finger_mask, expected_components=5, min_component_px=3
            )
            sc2 = compute_blueprint_fidelity_metrics(
                ortho_silhouette_iou=r2.mean_slice_section_iou,
                slice_section_iou=r2.mean_slice_section_iou,
                is_manifold=r2.is_manifold,
                finger_separation_score=f_score,
                detected_micro_components=f_count,
            )
            recipes.append(
                BlueprintAblationRecipeRow(
                    recipe_id="R2_triplanar_5finger_hand",
                    description="Tri-planar XYZ TSDF consensus preserving 5 separated fingers",
                    slice_section_iou=r2.mean_slice_section_iou,
                    finger_separation_score=f_score,
                    quad_ratio=0.0,
                    is_manifold=r2.is_manifold,
                    hair_penetration_ratio=0.0,
                    elapsed_ms=(time.perf_counter() - t2) * 1000.0,
                    passed=sc2.passed_gates and f_count == 5,
                    notes=f"detected_fingers={f_count}/5",
                )
            )

            # R3: Pure-quad QuadLoft + SeamLoopBridge + zero-penetration ScalpSurfaceAttach
            t3 = time.perf_counter()
            qres = loft_part_from_blueprint(
                mug_dir,
                config=QuadLoftConfig(
                    ring_vertex_count=16, num_rings=16, cap_start=False, cap_end=False
                ),
            )
            upper = _make_open_tube_part("upper_arm", 0.0, 0.20, 0.04, segs=16)
            lower = _make_open_tube_part("forearm", 0.0, 0.20, 0.036, segs=16)
            stitched, gap_mm = assemble_seam_loop_bridge(
                upper,
                lower,
                parent_socket=upper.sockets["socket_top"],
                child_socket=lower.sockets["socket_bottom"],
            )
            skull = _make_sphere_part("skull", 0.10, "BodySkin", "head_detail")
            hair = _make_sphere_part("hair", 0.085, "HairScalp", "hair_clumps")
            _, hair_pen = assemble_scalp_hair(skull, hair)
            r3_ok = qres.quad_ratio == 1.0 and stitched.is_manifold and hair_pen == 0.0
            recipes.append(
                BlueprintAblationRecipeRow(
                    recipe_id="R3_quad_loft_and_assembly",
                    description="Pure-quad limb loft + SeamLoopBridge + zero-penetration HairScalp",
                    slice_section_iou=0.0,
                    finger_separation_score=0.0,
                    quad_ratio=qres.quad_ratio,
                    is_manifold=qres.is_manifold and stitched.is_manifold,
                    hair_penetration_ratio=hair_pen,
                    elapsed_ms=(time.perf_counter() - t3) * 1000.0,
                    passed=r3_ok,
                    notes=f"slice_iou=n/a, finger_sep=n/a, seam_gap={gap_mm:.2f}mm, hair_pen={hair_pen:.4f}",
                )
            )

    all_passed = all(r.passed for r in recipes)
    md_path: Path | None = None
    html_path: Path | None = None
    json_path: Path | None = None
    prelim = BlueprintBenchReport(
        mode=mode,
        all_passed=all_passed,
        approved_gold_count=len(manifest.approved_slots),
        total_manifest_slots=len(manifest.slots),
        recipes=recipes,
    )
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        md_path = out / "blueprint_bench_report.md"
        html_path = out / "blueprint_bench_report.html"
        json_path = out / "blueprint_bench_report.json"
        md_lines = [
            f"# BlueprintBench-v1 Ablation Report (`{mode}`)",
            "",
            f"- **All Passed**: `{'PASS' if all_passed else 'FAIL'}`",
            f"- **Approved Gold Slots**: `{len(manifest.approved_slots)} / {len(manifest.slots)}`",
            "",
            "| Recipe | Description | Slice IoU | Finger Sep | Quad Ratio | Manifold | Hair Pen | Elapsed (ms) | Status | Notes |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
        for r in recipes:
            md_lines.append(
                f"| `{r.recipe_id}` | {r.description} | `{r.slice_section_iou:.4f}` | "
                f"`{r.finger_separation_score:.3f}` | `{r.quad_ratio:.3f}` | "
                f"`{r.is_manifold}` | `{r.hair_penetration_ratio:.4f}` | "
                f"`{r.elapsed_ms:.1f}` | `{'PASS' if r.passed else 'FAIL'}` | {r.notes} |"
            )
        md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        html_path.write_text(_render_bench_html(prelim), encoding="utf-8")

    final_report = BlueprintBenchReport(
        mode=mode,
        all_passed=all_passed,
        approved_gold_count=len(manifest.approved_slots),
        total_manifest_slots=len(manifest.slots),
        recipes=recipes,
        report_md_path=md_path,
        report_html_path=html_path,
        report_json_path=json_path,
    )
    if json_path is not None:
        json_path.write_text(json.dumps(final_report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return final_report


__all__ = [
    "BenchMode",
    "BlueprintAblationRecipeRow",
    "BlueprintBenchManifest",
    "BlueprintBenchReport",
    "BlueprintBenchSlot",
    "load_blueprint_bench_manifest",
    "run_blueprint_bench_ablation",
]
