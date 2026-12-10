# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""BlueprintBench-v1 testset curation, review bundle & human sign-off (SYN-RFC-0077 PR-BP13A).

Implements the 3-step Curated Gold Testset workflow:
1. Validate staged Nano Banana 3 blueprint packs (``NEG-BP01/02/03/06``).
2. Generate 3D reference ``.glb`` (single-part SDF/QuadLoft or multi-part assembly) and
   emit a self-contained zero-CDN HTML review dashboard with 6-view renders & slice strips.
3. Enforce the 6-item human Rubric (``R1..R6``) & ``NEG-BP09`` sign-off gate before
   locking ``input_pack_sha256``, ``reference_mesh_sha256``, ``simhash64_2d``, and
   ``training_allowed=false`` into ``benchmarks/blueprint_bench/manifest_v1.json``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.bench._blueprint_review_html import (
    render_blueprint_review_html,
    render_blueprint_review_markdown,
    render_mesh_ortho_preview_png,
    render_slice_montage_png,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.blueprint.assembler import assemble_blueprint_pack
from synapse.recon.blueprint.guide_project import project_blueprint_guides_onto_mesh
from synapse.recon.blueprint.ingest import (
    AssemblyValidationReport,
    PartValidationReport,
    validate_blueprint_pack,
)
from synapse.recon.blueprint.quad_loft import QuadLoftConfig, loft_part_from_blueprint
from synapse.recon.blueprint.schema import load_part_manifest
from synapse.recon.blueprint.slice_sdf import SliceGrowthConfig, grow_part_from_blueprint

RUBRIC_ITEMS: tuple[str, ...] = (
    "R1_blueprint_fidelity",
    "R2_silhouette_and_proportion",
    "R3_cavity_and_micro_separation",
    "R4_surface_smoothness",
    "R5_topology_and_seam_quality",
    "R6_hair_and_slot_isolation",
)

MANDATORY_PASS_RUBRIC_ITEMS: tuple[str, ...] = RUBRIC_ITEMS[:5]
VALID_RUBRIC_VERDICTS: tuple[str, ...] = ("pass", "fail", "not_applicable")
ReviewRejectStatus = Literal["needs_regen", "rejected"]


@dataclass(frozen=True)
class ReviewBundleResult:
    """Outputs produced by Step 2 (``curate build-review``) for human quality inspection."""

    slot_id: str
    is_assembly: bool
    review_status: str
    input_pack_sha256: str
    reference_mesh_sha256: str
    simhash64_2d: str
    glb_path: Path
    dashboard_md_path: Path
    dashboard_html_path: Path
    bundle_json_path: Path
    auto_metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "is_assembly": self.is_assembly,
            "review_status": self.review_status,
            "input_pack_sha256": self.input_pack_sha256,
            "reference_mesh_sha256": self.reference_mesh_sha256,
            "simhash64_2d": self.simhash64_2d,
            "glb_path": str(self.glb_path),
            "dashboard_md_path": str(self.dashboard_md_path),
            "dashboard_html_path": str(self.dashboard_html_path),
            "bundle_json_path": str(self.bundle_json_path),
            "auto_metrics": self.auto_metrics,
        }


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest for a single file."""
    if not path.is_file():
        raise AssetNotFoundError(
            f"Expected file for SHA-256 hashing does not exist: {path}",
            agent_fix_hint="Generate or stage the target artifact before hashing.",
        )
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def compute_directory_sha256(root: Path) -> str:
    """Compute a deterministic SHA-256 over all manifest/image files inside a blueprint pack."""
    base = root.parent if root.is_file() else root
    if not base.is_dir():
        raise AssetNotFoundError(
            f"Blueprint staging directory not found: {base}",
            agent_fix_hint="Stage Nano Banana 3 blueprint files under data/blueprints_staging/<slot_id>/.",
        )
    files = sorted(
        p
        for p in base.rglob("*")
        if p.is_file() and p.suffix.lower() in {".png", ".json", ".yaml", ".yml"}
    )
    if not files:
        raise AssetNotFoundError(
            f"Blueprint staging directory contains no PNG/JSON/YAML files: {base}",
            agent_fix_hint="Ensure orthographic views, contact sheets, and manifest JSON are present.",
        )
    h = hashlib.sha256()
    for fpath in files:
        rel = fpath.relative_to(base).as_posix()
        h.update(rel.encode("utf-8") + b"\x00")
        h.update(fpath.read_bytes() + b"\x00")
    return h.hexdigest()


def _normalize_simhash64(raw: str) -> str:
    s = raw.strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    return s


def _combine_simhashes(part_reports: list[PartValidationReport]) -> str:
    acc = 0
    for idx, pr in enumerate(part_reports):
        val = int(_normalize_simhash64(pr.part_simhash64), 16)
        # Rotate slightly by part index so symmetric parts don't cancel under XOR
        rot = ((val << (idx % 16)) | (val >> (64 - (idx % 16)))) & ((1 << 64) - 1)
        acc ^= rot
    return f"{acc:016x}"


def _merge_mesh_list(
    part_meshes: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray]:
    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    offset = 0
    for v, f in part_meshes:
        all_v.append(np.asarray(v, dtype=np.float32))
        all_f.append(np.asarray(f, dtype=np.int32) + offset)
        offset += len(v)
    if not all_v:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    return np.vstack(all_v), np.vstack(all_f)


def _load_manifest_dict(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise AssetNotFoundError(
            f"BlueprintBench manifest not found: {manifest_path}",
            agent_fix_hint="Pass benchmarks/blueprint_bench/manifest_v1.json.",
        )
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ContractValidationError(
            f"Malformed BlueprintBench manifest JSON at {manifest_path}: {exc}",
            agent_fix_hint="Fix JSON syntax in manifest_v1.json.",
        ) from exc
    if not isinstance(raw, dict) or not isinstance(raw.get("slots"), list):
        raise ContractValidationError(
            f"Invalid BlueprintBench manifest schema at {manifest_path}: missing 'slots' list.",
            agent_fix_hint="Expected blueprint_bench_manifest.v1 JSON with 'slots' array.",
        )
    return raw


def _find_slot(manifest: dict[str, Any], slot_id: str) -> dict[str, Any]:
    for slot in manifest["slots"]:
        if isinstance(slot, dict) and slot.get("slot_id") == slot_id:
            return slot
    raise AssetNotFoundError(
        f"Slot '{slot_id}' not found in BlueprintBench manifest.",
        agent_fix_hint="Check slot_id against benchmarks/blueprint_bench/manifest_v1.json (BP01..BP10).",
    )


def _write_manifest_atomic(manifest_path: Path, manifest: dict[str, Any]) -> None:
    approved_count = sum(
        1 for s in manifest["slots"] if isinstance(s, dict) and s.get("review_status") == "approved"
    )
    manifest["slot_count"] = len(manifest["slots"])
    manifest["approved_gold_count"] = approved_count
    tmp_path = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)


def build_review_bundle(
    slot_id: str,
    staging_dir: Path,
    output_dir: Path,
    *,
    manifest_path: Path | None = None,
    target_layers: int = 128,
    lateral_resolution: int = 44,
    sdf_union_grid_res: int = 32,
    max_view_drift: float = 0.08,
    max_slice_drift: float = 0.10,
    update_manifest_status: bool = False,
) -> ReviewBundleResult:
    """Validate a staged blueprint pack, grow/assemble its 3D mesh, and render a zero-CDN HTML review dashboard."""
    val_report = validate_blueprint_pack(
        staging_dir,
        max_view_drift=max_view_drift,
        max_slice_drift=max_slice_drift,
    )
    out_root = Path(output_dir)
    mesh_dir = out_root / "mesh"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    slice_masks: list[np.ndarray] = []
    auto_metrics: dict[str, Any] = {}

    if isinstance(val_report, AssemblyValidationReport):
        is_assembly = True
        asm_res = assemble_blueprint_pack(
            staging_dir,
            output_dir=mesh_dir,
            growth_config=SliceGrowthConfig(
                target_layers=target_layers,
                lateral_resolution=lateral_resolution,
                max_view_drift=max_view_drift,
                max_slice_drift=max_slice_drift,
            ),
            sdf_union_grid_res=sdf_union_grid_res,
        )
        if asm_res.glb_path is None:
            raise ContractValidationError(
                f"Assembly '{slot_id}' did not emit a GLB artifact under {mesh_dir}.",
                agent_fix_hint="Check assembly manifest parts and connector outputs.",
            )
        glb_path = asm_res.glb_path
        preview_v, preview_f = _merge_mesh_list([(p.vertices, p.faces) for p in asm_res.parts])
        simhash64_2d = _combine_simhashes(val_report.part_reports)
        for pr in val_report.part_reports:
            for st in pr.slice_stacks:
                slice_masks.extend(list(st.masks[:4]))
        auto_metrics = {
            "is_assembly": True,
            "node_count": len(asm_res.parts),
            "all_manifold": asm_res.all_manifold,
            "max_hair_penetration_ratio": round(asm_res.max_hair_penetration_ratio, 6),
            "connector_count": len(asm_res.connectors),
            "total_vertices": len(preview_v),
            "total_faces": len(preview_f),
        }
    else:
        is_assembly = False
        part_manifest, _ = load_part_manifest(staging_dir)
        if part_manifest.growth_engine == "quad_loft":
            qres = loft_part_from_blueprint(
                staging_dir,
                config=QuadLoftConfig(ring_vertex_count=24, num_rings=28),
                output_dir=mesh_dir,
            )
            assert qres.mesh_glb_path is not None
            glb_path = qres.mesh_glb_path
            preview_v, preview_f = qres.vertices, qres.tri_faces
            auto_metrics = {
                "growth_engine": "quad_loft",
                "vertex_count": len(qres.vertices),
                "quad_count": len(qres.quad_faces),
                "quad_ratio": round(qres.quad_ratio, 6),
                "is_manifold": qres.is_manifold,
                "is_watertight": qres.is_watertight,
                "open_boundary_loop_count": len(qres.open_boundary_loops),
            }
        else:
            sres = grow_part_from_blueprint(
                staging_dir,
                config=SliceGrowthConfig(
                    target_layers=target_layers,
                    lateral_resolution=lateral_resolution,
                    max_view_drift=max_view_drift,
                    max_slice_drift=max_slice_drift,
                ),
                output_dir=mesh_dir,
            )
            assert sres.mesh_glb_path is not None
            glb_path = sres.mesh_glb_path
            preview_v, preview_f = sres.vertices, sres.faces
            auto_metrics = {
                "growth_engine": sres.mode_used,
                "target_layers": sres.target_layers,
                "vertex_count": len(sres.vertices),
                "face_count": len(sres.faces),
                "is_manifold": sres.is_manifold,
                "is_watertight": sres.is_watertight,
                "mean_slice_section_iou": round(sres.mean_slice_section_iou, 6),
                "open_boundary_loop_count": len(sres.open_boundary_loops),
            }
        if part_manifest.guides:
            guide_res = project_blueprint_guides_onto_mesh(
                staging_dir,
                glb_path,
                output_dir=out_root / "guides",
            )
            auto_metrics["guide_curves_projected"] = len(guide_res.bundle.curves)
        simhash64_2d = _normalize_simhash64(val_report.part_simhash64)
        for st in val_report.slice_stacks:
            slice_masks.extend(list(st.masks))

    input_pack_sha256 = compute_directory_sha256(staging_dir)
    reference_mesh_sha256 = compute_file_sha256(glb_path)

    previews_dir = out_root / "previews"
    previews_dir.mkdir(parents=True, exist_ok=True)
    view_pngs: dict[str, bytes] = {}
    view_relpaths: dict[str, str] = {}
    for v in ("front", "back", "left", "right", "top", "iso"):
        png_bytes = render_mesh_ortho_preview_png(preview_v, preview_f, view=v, size=240)
        view_pngs[v] = png_bytes
        vpath = previews_dir / f"mesh_{v}.png"
        vpath.write_bytes(png_bytes)
        view_relpaths[v] = vpath.relative_to(out_root).as_posix()

    slice_montage = render_slice_montage_png(slice_masks, max_tiles=8, tile_size=104)
    montage_path = previews_dir / "slice_montage.png"
    montage_path.write_bytes(slice_montage)

    manifest_hint = (
        str(manifest_path) if manifest_path else "benchmarks/blueprint_bench/manifest_v1.json"
    )
    glb_rel = glb_path.relative_to(out_root).as_posix()

    dashboard_md_path = out_root / "review_dashboard.md"
    md_text = render_blueprint_review_markdown(
        slot_id=slot_id,
        is_assembly=is_assembly,
        input_pack_sha256=input_pack_sha256,
        reference_mesh_sha256=reference_mesh_sha256,
        simhash64_2d=simhash64_2d,
        glb_relpath=glb_rel,
        auto_metrics=auto_metrics,
        view_relpaths=view_relpaths,
        slice_montage_relpath=montage_path.relative_to(out_root).as_posix(),
        manifest_hint_path=manifest_hint,
    )
    dashboard_md_path.write_text(md_text, encoding="utf-8")

    dashboard_path = out_root / "review_dashboard.html"
    html_text = render_blueprint_review_html(
        slot_id=slot_id,
        is_assembly=is_assembly,
        input_pack_sha256=input_pack_sha256,
        reference_mesh_sha256=reference_mesh_sha256,
        simhash64_2d=simhash64_2d,
        glb_relpath=glb_rel,
        auto_metrics=auto_metrics,
        view_pngs=view_pngs,
        slice_montage_png=slice_montage,
        manifest_hint_path=manifest_hint,
    )
    dashboard_path.write_text(html_text, encoding="utf-8")

    bundle_json_path = out_root / "review_bundle.json"
    result = ReviewBundleResult(
        slot_id=slot_id,
        is_assembly=is_assembly,
        review_status="mesh_generated_pending_review",
        input_pack_sha256=input_pack_sha256,
        reference_mesh_sha256=reference_mesh_sha256,
        simhash64_2d=simhash64_2d,
        glb_path=glb_path,
        dashboard_md_path=dashboard_md_path,
        dashboard_html_path=dashboard_path,
        bundle_json_path=bundle_json_path,
        auto_metrics=auto_metrics,
    )
    bundle_json_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n", encoding="utf-8")

    if update_manifest_status and manifest_path is not None:
        manifest = _load_manifest_dict(manifest_path)
        slot = _find_slot(manifest, slot_id)
        slot["review_status"] = "mesh_generated_pending_review"
        slot["training_allowed"] = False
        slot["input_pack_sha256"] = input_pack_sha256
        slot["reference_mesh_sha256"] = reference_mesh_sha256
        slot["simhash64_2d"] = simhash64_2d
        _write_manifest_atomic(manifest_path, manifest)

    return result


def validate_rubric_for_approval(rubric: dict[str, str]) -> dict[str, str]:
    """Validate all 6 human Rubric items strictly before promoting a slot to ``approved`` (NEG-BP09)."""
    cleaned: dict[str, str] = {}
    missing = [item for item in RUBRIC_ITEMS if item not in rubric]
    if missing:
        raise ContractValidationError(
            f"NEG-BP09 violation: missing required Rubric items for approval: {missing}.",
            agent_fix_hint="Provide verdicts for all 6 items R1..R6 in human_review rubric.",
        )
    for item in RUBRIC_ITEMS:
        verdict = str(rubric[item]).strip().lower()
        if verdict not in VALID_RUBRIC_VERDICTS:
            raise ContractValidationError(
                f"NEG-BP09 violation: invalid verdict '{verdict}' for {item}.",
                agent_fix_hint="Use 'pass', 'fail', or 'not_applicable' (R6 only).",
            )
        if verdict == "fail":
            raise ContractValidationError(
                f"NEG-BP09 violation: cannot approve slot because Rubric item '{item}' is 'fail'.",
                agent_fix_hint="Use 'curate reject --status needs_regen' to send this slot back for regeneration.",
            )
        if item in MANDATORY_PASS_RUBRIC_ITEMS and verdict != "pass":
            raise ContractValidationError(
                f"NEG-BP09 violation: mandatory Rubric item '{item}' must be 'pass', got '{verdict}'.",
                agent_fix_hint="Only R6_hair_and_slot_isolation may be marked 'not_applicable'.",
            )
        cleaned[item] = verdict
    return cleaned


def _validate_hex_digest(value: str, *, field_name: str, expected_len: int) -> str:
    s = value.strip().lower()
    if field_name == "simhash64_2d" and s.startswith("0x"):
        s = s[2:]
    if len(s) != expected_len or any(c not in "0123456789abcdef" for c in s):
        raise ContractValidationError(
            f"NEG-BP09 violation: '{field_name}' must be a {expected_len}-char hex string, got '{value}'.",
            agent_fix_hint="Run 'curate build-review' first and pass --bundle-dir to lock exact hashes.",
        )
    return s


def approve_slot(
    manifest_path: Path,
    slot_id: str,
    *,
    reviewer: str,
    rubric: dict[str, str],
    bundle_dir: Path | None = None,
    input_pack_sha256: str = "",
    reference_mesh_sha256: str = "",
    simhash64_2d: str = "",
    notes: str = "",
    human_review_out: Path | None = None,
) -> dict[str, Any]:
    """Promote a human-verified slot to ``approved`` (curated gold) and lock hashes into ``manifest_v1.json``."""
    reviewer_clean = reviewer.strip()
    if not reviewer_clean:
        raise ContractValidationError(
            "NEG-BP09 violation: 'reviewer' cannot be empty when approving a testset slot.",
            agent_fix_hint="Pass --reviewer <your_handle> to record human sign-off.",
        )

    validated_rubric = validate_rubric_for_approval(rubric)
    auto_metrics: dict[str, Any] = {}
    if bundle_dir is not None:
        bjson = Path(bundle_dir) / "review_bundle.json"
        if not bjson.is_file():
            raise AssetNotFoundError(
                f"Review bundle metadata not found at {bjson}.",
                agent_fix_hint="Run 'curate build-review' first to generate review_bundle.json.",
            )
        bdata = json.loads(bjson.read_text(encoding="utf-8"))
        bundle_slot = str(bdata.get("slot_id", "")).strip()
        if bundle_slot and bundle_slot != slot_id:
            raise ContractValidationError(
                f"NEG-BP09 violation: review bundle slot_id '{bundle_slot}' does not match "
                f"requested approval slot_id '{slot_id}'.",
                agent_fix_hint="Pass the --bundle-dir generated specifically for this slot_id.",
            )
        input_pack_sha256 = input_pack_sha256 or str(bdata.get("input_pack_sha256", ""))
        reference_mesh_sha256 = reference_mesh_sha256 or str(bdata.get("reference_mesh_sha256", ""))
        simhash64_2d = simhash64_2d or str(bdata.get("simhash64_2d", ""))
        auto_metrics = dict(bdata.get("auto_metrics", {}))

    pack_sha = _validate_hex_digest(
        input_pack_sha256, field_name="input_pack_sha256", expected_len=64
    )
    mesh_sha = _validate_hex_digest(
        reference_mesh_sha256, field_name="reference_mesh_sha256", expected_len=64
    )
    sim_hex = _validate_hex_digest(simhash64_2d, field_name="simhash64_2d", expected_len=16)

    manifest = _load_manifest_dict(manifest_path)
    slot = _find_slot(manifest, slot_id)
    now_iso = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    review_record: dict[str, Any] = {
        "slot_id": slot_id,
        "status": "approved",
        "reviewer": reviewer_clean,
        "reviewed_at": now_iso,
        "rubric": validated_rubric,
        "notes": notes.strip(),
        "training_allowed": False,
        "input_pack_sha256": pack_sha,
        "reference_mesh_sha256": mesh_sha,
        "simhash64_2d": sim_hex,
        "auto_metrics": auto_metrics,
    }

    slot["review_status"] = "approved"
    slot["training_allowed"] = False
    slot["input_pack_sha256"] = pack_sha
    slot["reference_mesh_sha256"] = mesh_sha
    slot["simhash64_2d"] = sim_hex
    slot["human_review"] = {
        "status": "approved",
        "reviewer": reviewer_clean,
        "reviewed_at": now_iso,
        "rubric": validated_rubric,
        "notes": notes.strip(),
    }
    _write_manifest_atomic(manifest_path, manifest)

    out_review = human_review_out or (
        Path(bundle_dir) / "human_review.json" if bundle_dir else None
    )
    if out_review is not None:
        out_review.parent.mkdir(parents=True, exist_ok=True)
        out_review.write_text(
            json.dumps(review_record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    return {
        "slot_id": slot_id,
        "review_status": "approved",
        "approved_gold_count": manifest["approved_gold_count"],
        "training_allowed": False,
        "input_pack_sha256": pack_sha,
        "reference_mesh_sha256": mesh_sha,
        "simhash64_2d": sim_hex,
        "human_review_path": str(out_review) if out_review else None,
    }


def reject_slot(
    manifest_path: Path,
    slot_id: str,
    *,
    reviewer: str,
    status: ReviewRejectStatus = "needs_regen",
    rubric: dict[str, str] | None = None,
    notes: str = "",
    human_review_out: Path | None = None,
) -> dict[str, Any]:
    """Mark a slot as ``needs_regen`` or ``rejected`` after human quality review."""
    reviewer_clean = reviewer.strip()
    if not reviewer_clean:
        raise ContractValidationError(
            "'reviewer' cannot be empty when rejecting a testset slot.",
            agent_fix_hint="Pass --reviewer <your_handle>.",
        )
    if status not in ("needs_regen", "rejected"):
        raise ContractValidationError(
            f"Invalid rejection status '{status}'; expected 'needs_regen' or 'rejected'.",
            agent_fix_hint="Pass --status needs_regen or --status rejected.",
        )

    manifest = _load_manifest_dict(manifest_path)
    slot = _find_slot(manifest, slot_id)
    now_iso = datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    review_payload: dict[str, Any] = {
        "status": status,
        "reviewer": reviewer_clean,
        "reviewed_at": now_iso,
        "rubric": dict(rubric) if rubric else {},
        "notes": notes.strip(),
    }
    slot["review_status"] = status
    slot["training_allowed"] = False
    slot["human_review"] = review_payload
    _write_manifest_atomic(manifest_path, manifest)

    if human_review_out is not None:
        human_review_out.parent.mkdir(parents=True, exist_ok=True)
        human_review_out.write_text(
            json.dumps({"slot_id": slot_id, **review_payload}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    return {
        "slot_id": slot_id,
        "review_status": status,
        "approved_gold_count": manifest["approved_gold_count"],
        "human_review_path": str(human_review_out) if human_review_out else None,
    }


__all__ = [
    "MANDATORY_PASS_RUBRIC_ITEMS",
    "RUBRIC_ITEMS",
    "VALID_RUBRIC_VERDICTS",
    "ReviewBundleResult",
    "approve_slot",
    "build_review_bundle",
    "compute_directory_sha256",
    "compute_file_sha256",
    "reject_slot",
    "validate_rubric_for_approval",
]
