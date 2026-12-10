# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Google Drive 3D Ground-Truth Staging & Quartet Exporter for WGP-RoundTrip-Bench v1.

Implements ``SYN-RFC-0078 PR-WG05``:
  - Pure-NumPy loader for staged ``.obj``, ``.npz``, and binary ``.glb`` (glTF 2.0) meshes.
  - Enforces ``NEG-WG06`` (SPDX compliance, ``training_allowed=false``, bans ``sole_mates``).
  - Exports deterministic ``(I_GT, V_holdout, B_GT)`` PNG contact sheets, ``SHA-256`` digests,
    perceptual ``SimHash64`` decontamination lock entries, and ``quartet_manifest.v1.json``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bench._wgp_mesh_io import (
    _load_glb_mesh as _load_glb_mesh,
)
from synapse.bench._wgp_mesh_io import (
    _load_obj_mesh as _load_obj_mesh,
)
from synapse.bench._wgp_mesh_io import (
    load_staged_mesh_file as load_staged_mesh_file,
)
from synapse.bench.wgp_roundtrip_bench import (
    WgpRoundTripManifest,
    WgpRoundTripSlot,
    load_wgp_roundtrip_manifest,
)
from synapse.bench.wgp_roundtrip_gt import (
    GtVisualAndSliceQuartet,
    extract_gt_quartet,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io.png import encode_png_stdlib
from synapse.models.decontam import DecontamLock, DecontamLockEntry, compute_image_simhash64


def _mesh_geometry_sha256(vertices: np.ndarray, faces: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(np.round(vertices, 6), dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes())
    return h.hexdigest()


def _compose_slice_contact_sheet(slice_masks: np.ndarray) -> np.ndarray:
    """Tile ``(N, S, S)`` boolean slice stack into a square RGB contact sheet."""
    n, s, _ = slice_masks.shape
    cols = max(1, int(np.ceil(np.sqrt(float(n)))))
    rows = max(1, int(np.ceil(float(n) / float(cols))))
    canvas = np.zeros((rows * s, cols * s, 3), dtype=np.uint8)
    for idx in range(n):
        r, c = divmod(idx, cols)
        tile = np.where(slice_masks[idx], 255, 0).astype(np.uint8)
        canvas[r * s : (r + 1) * s, c * s : (c + 1) * s, :] = tile[:, :, None]
    return canvas


def _mask_to_rgb(mask: np.ndarray) -> np.ndarray:
    gray = np.where(mask, 255, 0).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


def _depth_to_rgb(depth: np.ndarray) -> np.ndarray:
    gray = np.clip(np.rint(depth * 255.0), 0.0, 255.0).astype(np.uint8)
    return np.repeat(gray[:, :, None], 3, axis=2)


@dataclass(frozen=True)
class StagedSlotRecord:
    """Exported quartet record for one ``WGP-RoundTrip-Bench v1`` slot."""

    slot_id: str
    tier: str
    source_kind: str
    spdx_license: str
    commercial_allowed: bool
    training_allowed: bool
    vertex_count: int
    face_count: int
    cavity_slice_count: int
    geometry_sha256: str
    front_simhash64: str
    quartet_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "tier": self.tier,
            "source_kind": self.source_kind,
            "spdx_license": self.spdx_license,
            "commercial_allowed": self.commercial_allowed,
            "training_allowed": self.training_allowed,
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
            "cavity_slice_count": self.cavity_slice_count,
            "geometry_sha256": self.geometry_sha256,
            "front_simhash64": self.front_simhash64,
            "quartet_dir": self.quartet_dir,
        }


def stage_single_slot_quartet(
    slot: WgpRoundTripSlot,
    vertices: np.ndarray,
    faces: np.ndarray,
    output_root: Path,
    *,
    source_kind: str = "gdrive_mesh",
    num_slices: int = 16,
    grid_size: int = 64,
) -> tuple[StagedSlotRecord, GtVisualAndSliceQuartet]:
    """Export ``(I_GT, V_holdout, B_GT)`` PNGs + ``gt_mesh.npz`` + provenance JSON for one slot."""
    if slot.training_allowed:
        raise ContractValidationError(
            f"NEG-WG06: slot '{slot.slot_id}' violates training_allowed=false.",
            agent_fix_hint="Keep training_allowed=false for all WGP-RoundTrip-Bench slots.",
        )
    slot_dir = output_root / slot.slot_id
    slot_dir.mkdir(parents=True, exist_ok=True)

    quartet = extract_gt_quartet(
        slot.slot_id,
        vertices,
        faces,
        num_slices=num_slices,
        grid_size=grid_size,
    )
    for vid, mask in quartet.ortho_input_masks.items():
        (slot_dir / f"ortho_{vid}.png").write_bytes(encode_png_stdlib(_mask_to_rgb(mask)))
    for idx, depth_map in enumerate(quartet.holdout_depth_maps):
        (slot_dir / f"holdout_{idx:02d}.png").write_bytes(
            encode_png_stdlib(_depth_to_rgb(depth_map))
        )

    sheet = _compose_slice_contact_sheet(quartet.gt_slice_masks)
    (slot_dir / "slices_contact_sheet.png").write_bytes(encode_png_stdlib(sheet))
    np.savez_compressed(
        slot_dir / "gt_mesh.npz",
        vertices=np.asarray(vertices, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
    )

    geo_sha = _mesh_geometry_sha256(vertices, faces)
    front_rgb = _mask_to_rgb(quartet.ortho_input_masks["front"])
    front_simhash = compute_image_simhash64(front_rgb)

    rec = StagedSlotRecord(
        slot_id=slot.slot_id,
        tier=slot.tier,
        source_kind=source_kind,
        spdx_license=slot.spdx_license,
        commercial_allowed=slot.commercial_allowed,
        training_allowed=False,
        vertex_count=len(vertices),
        face_count=len(faces),
        cavity_slice_count=quartet.cavity_slice_count,
        geometry_sha256=geo_sha,
        front_simhash64=front_simhash,
        quartet_dir=str(slot_dir),
    )
    (slot_dir / "quartet_meta.json").write_text(
        json.dumps(
            {
                **rec.to_dict(),
                "gdrive_source_uri": slot.gdrive_source_uri,
                "quartet_summary": quartet.to_summary_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return rec, quartet


def _discover_staged_mesh(staging_dir: Path, slot_id: str) -> Path | None:
    for ext in (".glb", ".obj", ".npz"):
        direct = staging_dir / f"{slot_id}{ext}"
        if direct.is_file():
            return direct
    sub = staging_dir / slot_id
    if sub.is_dir():
        for ext in (".glb", ".obj", ".npz"):
            matches = sorted(sub.glob(f"*{ext}"))
            if matches:
                return matches[0]
    return None


def stage_wgp_roundtrip_dataset(
    *,
    manifest_path: Path,
    output_dir: Path,
    staging_dir: Path | None = None,
    allow_catalog_fallback: bool = False,
    num_slices: int = 16,
    grid_size: int = 64,
    slot_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Stage all (or filtered) 24 manifest slots into ``quartet_manifest.v1.json`` + DecontamLock."""
    manifest: WgpRoundTripManifest = load_wgp_roundtrip_manifest(manifest_path)
    selected = (
        [s for s in manifest.slots if s.slot_id in set(slot_ids)]
        if slot_ids
        else list(manifest.slots)
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    catalog_map: dict[str, Any] = {}
    if allow_catalog_fallback:
        from synapse.bench.wgp_roundtrip_catalog import build_24slot_reference_catalog

        catalog_map = {c.slot_id: c for c in build_24slot_reference_catalog(output_dir / "_packs")}

    records: list[StagedSlotRecord] = []
    lock_entries: list[DecontamLockEntry] = []
    for slot in selected:
        mesh_file = _discover_staged_mesh(staging_dir, slot.slot_id) if staging_dir else None
        if mesh_file is not None:
            verts, faces = load_staged_mesh_file(mesh_file)
            src_kind = f"gdrive_staged:{mesh_file.suffix.lstrip('.')}"
        elif allow_catalog_fallback and slot.slot_id in catalog_map:
            from synapse.recon.wgp_geo import compile_wgp_geo_blueprint

            compiled = compile_wgp_geo_blueprint(
                catalog_map[slot.slot_id].gt_blueprint,
                base_dir=output_dir / "_packs",
            )
            verts, faces = compiled.merged_vertices, compiled.merged_faces
            src_kind = "wgp_reference_catalog"
        else:
            raise AssetNotFoundError(
                f"Staged 3D mesh missing for slot '{slot.slot_id}' under '{staging_dir}'.",
                agent_fix_hint=(
                    "Sync Google Drive assets to --staging-dir (see manifest_v1.json) "
                    "or pass --allow-catalog-fallback for deterministic CPU smoke staging."
                ),
            )

        rec, _ = stage_single_slot_quartet(
            slot,
            verts,
            faces,
            output_dir,
            source_kind=src_kind,
            num_slices=num_slices,
            grid_size=grid_size,
        )
        records.append(rec)
        lock_entries.append(
            DecontamLockEntry(
                benchmark="wgp_roundtrip_bench_v1",
                task_id=slot.slot_id,
                sha256=rec.geometry_sha256,
                geometry_simhash64=rec.front_simhash64,
                hash_space="image_perceptual_2d",
            )
        )

    lock = DecontamLock(
        locked_benchmarks=["wgp_roundtrip_bench_v1"],
        entries=lock_entries,
    )
    lock_path = output_dir / "decontam_simhash.lock.json"
    lock_path.write_text(lock.model_dump_json(indent=2), encoding="utf-8")

    payload: dict[str, Any] = {
        "schema_version": "wgp_roundtrip_quartet_manifest.v1",
        "spec_ref": "SYN-RFC-0078",
        "training_allowed": False,
        "staged_count": len(records),
        "commercial_count": sum(1 for r in records if r.commercial_allowed),
        "decontam_lock_path": str(lock_path),
        "records": [r.to_dict() for r in records],
    }
    manifest_out = output_dir / "quartet_manifest.v1.json"
    manifest_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["quartet_manifest_path"] = str(manifest_out)
    return payload
