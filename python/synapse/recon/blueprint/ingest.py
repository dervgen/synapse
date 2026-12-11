# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Blueprint pack validation orchestration & ``NEG-BP01..03`` enforcement (SYN-RFC-0077 PR-BP01)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError
from synapse.io.png import DecodedPngImage, decode_png_strict
from synapse.models.decontam import (
    DecontamLock,
    assert_no_decontam_collision,
    load_decontam_lock,
)
from synapse.recon.blueprint._vision import (
    CalibrationBox,
    ColorChannelMasks,
    CrossViewConsistencyReport,
    DecodedSliceStack,
    OrthoEnvelope,
    SliceCellReport,
    check_cross_view_consistency,
    detect_and_crop_calibration_frame,
    extract_ortho_envelope,
    separate_semantic_guide_channels,
    split_contact_sheet_and_align,
)
from synapse.recon.blueprint.nb3_helpers import (
    GuideAlignmentReport,
    align_guide_to_ortho_envelope,
)
from synapse.recon.blueprint.schema import load_assembly_blueprint, load_part_manifest


@dataclass(frozen=True)
class PartValidationReport:
    """End-to-end validation outcome for a single blueprint part."""

    part_id: str
    schema_version: str
    passed: bool
    ortho_envelopes: list[OrthoEnvelope]
    cross_view: CrossViewConsistencyReport
    slice_stacks: list[DecodedSliceStack]
    guide_pixel_counts: dict[str, dict[str, int]]
    part_simhash64: str
    guide_alignments: dict[str, GuideAlignmentReport] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "part_id": self.part_id,
            "schema_version": self.schema_version,
            "passed": self.passed,
            "part_simhash64": self.part_simhash64,
            "ortho_views": [e.to_summary_dict() for e in self.ortho_envelopes],
            "cross_view_consistency": self.cross_view.to_dict(),
            "slice_sheets": [s.to_summary_dict() for s in self.slice_stacks],
            "guide_pixel_counts": self.guide_pixel_counts,
            "guide_alignments": {k: v.to_dict() for k, v in self.guide_alignments.items()},
        }


@dataclass(frozen=True)
class AssemblyValidationReport:
    """End-to-end validation outcome for a multi-part ``assembly_blueprint.v1`` pack."""

    assembly_id: str
    schema_version: str
    passed: bool
    part_reports: list[PartValidationReport]
    mirrored_parts: list[str]
    connection_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "assembly_id": self.assembly_id,
            "schema_version": self.schema_version,
            "passed": self.passed,
            "part_count": len(self.part_reports) + len(self.mirrored_parts),
            "mirrored_parts": list(self.mirrored_parts),
            "connection_count": self.connection_count,
            "parts": [p.to_dict() for p in self.part_reports],
        }


def _to_rgb_u8(decoded: DecodedPngImage) -> np.ndarray:
    """Composite RGBA over pure white ``#FFFFFF`` if alpha is present, returning ``[H, W, 3]``."""
    pix = decoded.pixels
    if pix.shape[-1] == 3:
        return pix
    alpha = pix[..., 3:4].astype(np.float32) / 255.0
    rgb = pix[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)
    out: np.ndarray = np.clip(np.round(rgb), 0, 255).astype(np.uint8)
    return out


def _verify_file_sha256(decoded: DecodedPngImage, expected_sha256: str, label: str) -> None:
    expected = expected_sha256.strip().lower()
    if expected and decoded.sha256.lower() != expected:
        raise AssetNotFoundError(
            f"SHA256 mismatch for '{label}': expected {expected}, got {decoded.sha256}.",
            agent_fix_hint="Recompute and update the manifest sha256 or restore the original PNG.",
        )


def validate_blueprint_part(
    part_path: Path,
    *,
    decontam_lock: DecontamLock | None = None,
    max_view_drift: float = 0.08,
    max_slice_drift: float = 0.10,
    max_guide_drift: float = 0.05,
    enforce_resolution_tier: bool = False,
) -> PartValidationReport:
    """Validate a single ``wireframe_blueprint_pack.v1`` part directory or manifest."""
    manifest, base_dir = load_part_manifest(part_path)
    envelopes: list[OrthoEnvelope] = []
    simhash_candidates: list[str] = []

    for v_spec in manifest.ortho_views:
        img_path = base_dir / v_spec.relpath
        decoded = decode_png_strict(
            img_path,
            resolution_tier=v_spec.resolution_tier if enforce_resolution_tier else None,
            enforce_min_resolution=enforce_resolution_tier,
        )
        _verify_file_sha256(decoded, v_spec.sha256, f"{manifest.part_id}:{v_spec.view_id}")
        rgb_u8 = _to_rgb_u8(decoded)
        env = extract_ortho_envelope(
            rgb_u8,
            view_id=v_spec.view_id,
            calibration_spec=manifest.calibration_frame,
            sha256=decoded.sha256,
        )
        envelopes.append(env)
        simhash_candidates.append(env.simhash64)

    cross_view = check_cross_view_consistency(envelopes, max_view_drift=max_view_drift)

    slice_stacks: list[DecodedSliceStack] = []
    for s_spec in manifest.slice_sheets:
        img_path = base_dir / s_spec.relpath
        decoded = decode_png_strict(
            img_path,
            resolution_tier=s_spec.resolution_tier if enforce_resolution_tier else None,
            enforce_min_resolution=enforce_resolution_tier,
        )
        _verify_file_sha256(decoded, s_spec.sha256, f"{manifest.part_id}:slice:{s_spec.axis}")
        rgb_u8 = _to_rgb_u8(decoded)
        stack = split_contact_sheet_and_align(
            rgb_u8,
            s_spec,
            sha256=decoded.sha256,
            ortho_envelopes=envelopes,
            calibration_spec=manifest.calibration_frame,
            max_slice_drift=max_slice_drift,
        )
        slice_stacks.append(stack)
        simhash_candidates.append(stack.simhash64)

    env_by_view = {env.view_id: env for env in envelopes}
    guide_counts: dict[str, dict[str, int]] = {}
    guide_alignments: dict[str, GuideAlignmentReport] = {}
    for g_spec in manifest.guides:
        img_path = base_dir / g_spec.relpath
        decoded = decode_png_strict(img_path, enforce_min_resolution=False)
        _verify_file_sha256(decoded, g_spec.sha256, f"{manifest.part_id}:guide:{g_spec.view_id}")
        rgb_u8 = _to_rgb_u8(decoded)
        cropped, _ = detect_and_crop_calibration_frame(rgb_u8, manifest.calibration_frame)
        if g_spec.view_id in env_by_view:
            cropped, align_rep = align_guide_to_ortho_envelope(
                cropped,
                env_by_view[g_spec.view_id],
                legend=manifest.color_legend,
                max_guide_drift=max_guide_drift,
            )
            guide_alignments[g_spec.view_id] = align_rep
        masks = separate_semantic_guide_channels(cropped, manifest.color_legend)
        guide_counts[g_spec.view_id] = masks.pixel_counts()

    part_simhash = simhash_candidates[0] if simhash_candidates else ""
    if decontam_lock is not None and part_simhash:
        assert_no_decontam_collision(
            decontam_lock,
            simhash64=part_simhash,
            hash_space="image_perceptual_2d",
            candidate_id=manifest.part_id,
        )

    return PartValidationReport(
        part_id=manifest.part_id,
        schema_version=manifest.schema_version,
        passed=True,
        ortho_envelopes=envelopes,
        cross_view=cross_view,
        slice_stacks=slice_stacks,
        guide_pixel_counts=guide_counts,
        part_simhash64=part_simhash,
        guide_alignments=guide_alignments,
    )


def validate_blueprint_pack(
    pack_path: Path,
    *,
    decontam_lock_path: Path | None = None,
    max_view_drift: float = 0.08,
    max_slice_drift: float = 0.10,
    max_guide_drift: float = 0.05,
    enforce_resolution_tier: bool = False,
) -> PartValidationReport | AssemblyValidationReport:
    """Validate either a single-part pack or a multi-part ``assembly_blueprint.v1`` pack."""
    lock: DecontamLock | None = None
    if decontam_lock_path is not None:
        lock = load_decontam_lock(decontam_lock_path)

    is_assembly = (
        pack_path.is_dir() and (pack_path / "assembly_blueprint.v1.json").is_file()
    ) or pack_path.name == "assembly_blueprint.v1.json"
    if not is_assembly:
        return validate_blueprint_part(
            pack_path,
            decontam_lock=lock,
            max_view_drift=max_view_drift,
            max_slice_drift=max_slice_drift,
            max_guide_drift=max_guide_drift,
            enforce_resolution_tier=enforce_resolution_tier,
        )

    assembly, base_dir = load_assembly_blueprint(pack_path)
    part_reports: list[PartValidationReport] = []
    mirrored: list[str] = []

    for pref in assembly.parts:
        if pref.growth_engine == "mirror_clone":
            mirrored.append(pref.part_id)
            continue
        p_report = validate_blueprint_part(
            base_dir / pref.manifest_relpath,
            decontam_lock=lock,
            max_view_drift=max_view_drift,
            max_slice_drift=max_slice_drift,
            max_guide_drift=max_guide_drift,
            enforce_resolution_tier=enforce_resolution_tier,
        )
        part_reports.append(p_report)

    return AssemblyValidationReport(
        assembly_id=assembly.assembly_id,
        schema_version=assembly.schema_version,
        passed=True,
        part_reports=part_reports,
        mirrored_parts=mirrored,
        connection_count=len(assembly.connections),
    )


__all__ = [
    "AssemblyValidationReport",
    "CalibrationBox",
    "ColorChannelMasks",
    "CrossViewConsistencyReport",
    "DecodedSliceStack",
    "GuideAlignmentReport",
    "OrthoEnvelope",
    "PartValidationReport",
    "SliceCellReport",
    "align_guide_to_ortho_envelope",
    "check_cross_view_consistency",
    "detect_and_crop_calibration_frame",
    "extract_ortho_envelope",
    "separate_semantic_guide_channels",
    "split_contact_sheet_and_align",
    "validate_blueprint_pack",
    "validate_blueprint_part",
]
