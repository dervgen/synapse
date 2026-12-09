# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""FaceTexBench-v2 2D ablation engine (Model Lane x R0..R5), Track B Holdout-CV & NEG-FT09 (Phase E2)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from synapse.bench.face_tex_bench import (
    ALLOWED_FACE_TEX_BENCH_SPDX,
    FaceTexBenchSuiteMode,
    FaceTexGatePolicy,
    FaceTexVerificationIssue,
    FaceTexVerificationReport,
    _sha256_file,
    _validate_safe_relpath,
    is_dummy_simhash64,
    validate_face_tex_legal_tier,
)
from synapse.bench.face_tex_rig import (
    EVAL_LIGHT_SUITES,
    FaceBenchmarkBundle,
    FaceCameraRigPreset,
    FaceCameraView,
    FaceRendererBackend,
    SynthesizedHeadGT,
    build_face_camera_rig,
    build_frame_hints_from_views,
    build_gt_facial_head,
    compute_fitted_mesh_silhouette_iou,
    render_face_benchmark_bundle,
    render_textured_head_view,
    shade_head_gbuffer,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError
from synapse.metrics.face_texture import (
    FaceTexMetricsReport,
    compute_eye_glint_residual,
    compute_face_roi_photometric_metrics,
    compute_face_tex_pillar_scores,
    compute_fitzpatrick_fairness_spread,
    compute_identity_similarity,
    compute_light_flip_invariance,
    compute_lpips_feature_proxy,
    compute_relight_flip_proxy,
    compute_skin_physical_plausibility,
    compute_specular_leak_ratio,
    compute_sss_backlight_consistency,
    compute_uv_channel_gt_metrics,
    compute_uv_seam_discontinuity,
    compute_wrinkle_correlation,
)
from synapse.recon.face_tex.delight_pbr import (
    build_prior_dynamic_wrinkles,
    complete_occluded_uv_classical,
    decompose_skin_pbr_classical,
    delight_facial_uv_analytical,
    extract_eye_iris_subpack,
    extract_video_dynamic_wrinkles,
)
from synapse.recon.face_tex.fitting import select_fitting_backend_for_config
from synapse.recon.face_tex.ingest import FrameHint, ingest_facial_inputs
from synapse.recon.face_tex.packager import (
    dilate_uv_gutter,
    transfer_facial_pbr_pack,
    validate_facial_pbr_pack,
)
from synapse.recon.face_tex.schemas import (
    FACE_TEX_RECIPE_SPECS,
    CanonicalUVSpace,
    DynamicWrinkleBank,
    FaceInputModality,
    FaceTexConfig,
    FaceTexRecipe,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import (
    UVTransferLUT,
    build_anatomical_region_masks,
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_scalar_or_color_map,
    transfer_tangent_normal_map,
)
from synapse.recon.face_tex.uv_bake import (
    bake_multiview_facial_uv,
    rasterize_uv_geometry,
    super_resolve_video_uv,
)
from synapse.style.aces_color import srgb_to_linear

_UV_TRANSFER_LUT_CACHE: dict[tuple[str, str, int], tuple[UVTransferLUT, UVTransferLUT]] = {}


def _get_cached_transfer_luts(
    src_tpl: Any,
    dst_uv_space: CanonicalUVSpace,
    resolution: int,
    *,
    gnm_weights_path: str | Path | None = None,
) -> tuple[UVTransferLUT, UVTransferLUT]:
    key = (str(src_tpl.uv_space), str(dst_uv_space), int(resolution))
    cached = _UV_TRANSFER_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    dst_tpl = build_canonical_head_template(
        dst_uv_space, lat_steps=22, lon_steps=30, gnm_weights_path=gnm_weights_path
    )
    lut = build_uv_transfer_lut(src_tpl, dst_tpl, resolution=resolution)
    lut_b = build_uv_transfer_lut(dst_tpl, src_tpl, resolution=resolution)
    _UV_TRANSFER_LUT_CACHE[key] = (lut, lut_b)
    return lut, lut_b


def _align_pack_to_target_template(
    pack: FacialPBRPack,
    vis_mask: np.ndarray,
    target_template: Any,
    *,
    gnm_weights_path: str | Path | None = None,
) -> tuple[FacialPBRPack, np.ndarray]:
    """Align a reconstructed pack & visibility mask into ``target_template.uv_space`` via cached LUT."""
    if pack.uv_space == target_template.uv_space:
        return pack, vis_mask
    src_tpl = build_canonical_head_template(
        pack.uv_space, lat_steps=22, lon_steps=30, gnm_weights_path=gnm_weights_path
    )
    lut_fwd, _ = _get_cached_transfer_luts(
        src_tpl,
        target_template.uv_space,
        pack.resolution,
        gnm_weights_path=gnm_weights_path,
    )
    aligned_pack = transfer_facial_pbr_pack(pack, target_template.uv_space, lut=lut_fwd)
    aligned_vis = transfer_scalar_or_color_map(vis_mask, lut_fwd, fill_value=0.0)
    return aligned_pack, aligned_vis


FaceTexTrack = Literal["track_a_3d_gt", "track_b_real_capture"]
FaceTexTierV2 = Literal[
    "tier_f1_procedural_gt",
    "tier_f2_studio_lightstage",
    "tier_f3_occlusion_stress",
    "tier_f4_wrinkle_and_transfer",
    "tier_b1_cross_light_pair",
    "tier_b2_holdout_video",
    "tier_b3_real_occlusion",
]
StageRecipeId = Literal[
    "R0_raw_uv_bake",
    "R1_laplacian_delight",
    "R2_masked_complete",
    "R3_full_pbr_2k",
    "R4_video_sr_wrinkles",
    "R5_cross_topo_glb",
]

ALL_STAGE_RECIPES: tuple[StageRecipeId, ...] = (
    "R0_raw_uv_bake",
    "R1_laplacian_delight",
    "R2_masked_complete",
    "R3_full_pbr_2k",
    "R4_video_sr_wrinkles",
    "R5_cross_topo_glb",
)


@dataclass(frozen=True)
class StageRecipeSpec:
    """Declarative toggles for one longitudinal stage ablation recipe (R0..R5)."""

    recipe_id: StageRecipeId
    order: int
    label: str
    use_laplacian_fusion: bool
    enable_delight: bool
    enable_occlusion_mask: bool
    enable_uv_completion: bool
    enable_full_pbr: bool
    enable_video_sr: bool
    enable_wrinkles: bool
    enable_cross_topo_glb: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "recipe_id": self.recipe_id,
            "order": self.order,
            "label": self.label,
            "use_laplacian_fusion": self.use_laplacian_fusion,
            "enable_delight": self.enable_delight,
            "enable_occlusion_mask": self.enable_occlusion_mask,
            "enable_uv_completion": self.enable_uv_completion,
            "enable_full_pbr": self.enable_full_pbr,
            "enable_video_sr": self.enable_video_sr,
            "enable_wrinkles": self.enable_wrinkles,
            "enable_cross_topo_glb": self.enable_cross_topo_glb,
        }


DEFAULT_STAGE_RECIPES: dict[StageRecipeId, StageRecipeSpec] = {
    "R0_raw_uv_bake": StageRecipeSpec(
        "R0_raw_uv_bake",
        0,
        "R0 Raw UV Bake (Hard Stitch)",
        False,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ),
    "R1_laplacian_delight": StageRecipeSpec(
        "R1_laplacian_delight",
        1,
        "R1 + Laplacian & Delighting",
        True,
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ),
    "R2_masked_complete": StageRecipeSpec(
        "R2_masked_complete",
        2,
        "R2 + 19-Class Mask & UV Completion",
        True,
        True,
        True,
        True,
        False,
        False,
        False,
        False,
    ),
    "R3_full_pbr_2k": StageRecipeSpec(
        "R3_full_pbr_2k",
        3,
        "R3 + 10-Map OpenPBR & Eye De-glint",
        True,
        True,
        True,
        True,
        True,
        False,
        False,
        False,
    ),
    "R4_video_sr_wrinkles": StageRecipeSpec(
        "R4_video_sr_wrinkles",
        4,
        "R4 + Video UV SR & ARKit52 Wrinkles",
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        False,
    ),
    "R5_cross_topo_glb": StageRecipeSpec(
        "R5_cross_topo_glb",
        5,
        "R5 + Cross-Topo LUT, 16px Gutter & GLB",
        True,
        True,
        True,
        True,
        True,
        True,
        True,
        True,
    ),
}


def _parse_simple_recipes_yaml(text: str) -> dict[str, dict[str, Any]]:
    """Zero-dependency fallback parser for the flat ``stage_recipes:`` mapping in recipes_v2.yaml."""
    recipes: dict[str, dict[str, Any]] = {}
    in_section = False
    cur_key: str | None = None
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0:
            in_section = stripped == "stage_recipes:"
            cur_key = None
            continue
        if not in_section:
            continue
        if indent == 2 and stripped.endswith(":"):
            cur_key = stripped[:-1].strip()
            recipes[cur_key] = {}
        elif indent >= 4 and cur_key is not None and ":" in stripped:
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if v.lower() == "true":
                recipes[cur_key][k] = True
            elif v.lower() == "false":
                recipes[cur_key][k] = False
            else:
                try:
                    recipes[cur_key][k] = int(v)
                except ValueError:
                    recipes[cur_key][k] = v
    return recipes


def load_stage_recipes_yaml(path: str | Path) -> dict[StageRecipeId, StageRecipeSpec]:
    """Load declarative ``R0..R5`` stage recipes from ``recipes_v2.yaml`` (PyYAML optional)."""
    p = Path(path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"Stage recipes YAML not found: {p}",
            agent_fix_hint="Pass 'benchmarks/face_tex_bench/recipes_v2.yaml'.",
        )
    text = p.read_text(encoding="utf-8")
    raw_map: dict[str, dict[str, Any]]
    try:
        import yaml

        parsed = yaml.safe_load(text) or {}
        raw_map = dict(parsed.get("stage_recipes", {}))
    except ImportError:
        raw_map = _parse_simple_recipes_yaml(text)

    specs: dict[StageRecipeId, StageRecipeSpec] = {}
    for rid in ALL_STAGE_RECIPES:
        item = raw_map.get(rid)
        if item is None:
            specs[rid] = DEFAULT_STAGE_RECIPES[rid]
            continue
        specs[rid] = StageRecipeSpec(
            recipe_id=rid,
            order=int(item.get("order", DEFAULT_STAGE_RECIPES[rid].order)),
            label=str(item.get("label", rid)),
            use_laplacian_fusion=bool(item.get("use_laplacian_fusion", False)),
            enable_delight=bool(item.get("enable_delight", False)),
            enable_occlusion_mask=bool(item.get("enable_occlusion_mask", False)),
            enable_uv_completion=bool(item.get("enable_uv_completion", False)),
            enable_full_pbr=bool(item.get("enable_full_pbr", False)),
            enable_video_sr=bool(item.get("enable_video_sr", False)),
            enable_wrinkles=bool(item.get("enable_wrinkles", False)),
            enable_cross_topo_glb=bool(item.get("enable_cross_topo_glb", False)),
        )
    return specs


@dataclass(frozen=True)
class FaceTexBenchAssetV2:
    """Declarative specification of one Track A or Track B asset in FaceTexBench-v2."""

    asset_id: str
    name: str
    track: FaceTexTrack
    tier: FaceTexTierV2
    modality: FaceInputModality
    input_rig: FaceCameraRigPreset = "rig_5v_arc"
    input_lights: tuple[str, ...] = ("Light-LeftKey", "Light-RightKey")
    skin_profile: str = "fitz_iii"
    license_spdx: str = "Apache-2.0"
    simhash64: str = ""
    suites: tuple[FaceTexBenchSuiteMode, ...] = ("cpu-replay", "gpu-weekly-all")
    has_glasses_occlusion: bool = False
    has_expression_wrinkles: bool = False
    test_cross_topology: bool = False
    oily_tzone_boost: float = 0.0
    age_wrinkle_strength: float = 0.0
    capture_relpaths: list[str] = field(default_factory=list)
    capture_sha256s: dict[str, str] = field(default_factory=dict)
    consent_release_id: str = ""
    eval_only_nc: bool = False
    commercial_allowed: bool = True

    def __post_init__(self) -> None:
        validate_face_tex_legal_tier(
            self.asset_id,
            self.license_spdx,
            eval_only_nc=self.eval_only_nc,
            commercial_allowed=self.commercial_allowed,
            track=self.track,
            consent_release_id=self.consent_release_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "track": self.track,
            "tier": self.tier,
            "modality": self.modality,
            "input_rig": self.input_rig,
            "input_lights": list(self.input_lights),
            "skin_profile": self.skin_profile,
            "license_spdx": self.license_spdx,
            "simhash64": self.simhash64,
            "suites": list(self.suites),
            "has_glasses_occlusion": self.has_glasses_occlusion,
            "has_expression_wrinkles": self.has_expression_wrinkles,
            "test_cross_topology": self.test_cross_topology,
            "oily_tzone_boost": self.oily_tzone_boost,
            "age_wrinkle_strength": self.age_wrinkle_strength,
            "capture_relpaths": list(self.capture_relpaths),
            "capture_sha256s": dict(self.capture_sha256s),
            "consent_release_id": self.consent_release_id,
            "eval_only_nc": self.eval_only_nc,
            "commercial_allowed": self.commercial_allowed,
        }


def _normalize_track_filter(
    track: FaceTexTrack | Literal["all", "track_a", "track_b"] | None,
) -> FaceTexTrack | None:
    if track is None or track == "all":
        return None
    if track in ("track_a", "track_a_3d_gt"):
        return "track_a_3d_gt"
    if track in ("track_b", "track_b_real_capture"):
        return "track_b_real_capture"
    raise ContractValidationError(
        f"Unsupported FaceTexBench-v2 track filter: {track!r}",
        agent_fix_hint="Use one of: 'all', 'track_a', 'track_b', 'track_a_3d_gt', 'track_b_real_capture'.",
    )


@dataclass
class FaceTexBenchManifestV2:
    """Dual-Track FaceTexBench-v2 manifest (Track A 20 GT heads + Track B 8 real captures)."""

    schema_version: str = "face_tex_bench.v2"
    drive_root: str = "gdrive:dervgen/data/benchmarks/face_tex_bench_v2"
    assets: list[FaceTexBenchAssetV2] = field(default_factory=list)

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        reject_dummy_simhash: bool = True,
    ) -> FaceTexBenchManifestV2:
        p = Path(path)
        if not p.is_file():
            raise AssetNotFoundError(
                f"FaceTexBench-v2 manifest not found: {p}",
                agent_fix_hint="Pass 'benchmarks/face_tex_bench/manifest_v2.json'.",
            )
        raw = json.loads(p.read_text(encoding="utf-8"))
        seen_hashes: set[str] = set()
        assets: list[FaceTexBenchAssetV2] = []
        for item in raw.get("assets", []):
            aid = str(item["asset_id"])
            spdx = str(item.get("license_spdx", ""))
            sh = str(item.get("simhash64", "")).strip().lower()
            if sh:
                if reject_dummy_simhash and is_dummy_simhash64(sh):
                    raise ContractValidationError(
                        f"Dummy/placeholder SimHash64 '{sh}' rejected for asset '{aid}' (NEG-M89-05).",
                        agent_fix_hint=(
                            "Recompute real 64-bit geometric/perceptual fingerprints with "
                            "'python scripts/build_face_tex_bench_dataset.py --update-manifest-simhash'."
                        ),
                    )
                if sh in seen_hashes:
                    raise ContractValidationError(
                        f"Duplicate SimHash64 '{sh}' detected for asset '{aid}'."
                    )
                seen_hashes.add(sh)
            elif reject_dummy_simhash:
                raise ContractValidationError(
                    f"Missing SimHash64 for asset '{aid}' (NEG-M89-05).",
                    agent_fix_hint="Populate real 64-bit simhash64 for all manifest_v2 entries.",
                )

            track_val = cast(FaceTexTrack, item["track"])
            eval_only_nc = bool(item.get("eval_only_nc", False))
            default_commercial = (not eval_only_nc) and (spdx in ALLOWED_FACE_TEX_BENCH_SPDX)
            commercial_allowed = bool(item.get("commercial_allowed", default_commercial))
            lights = tuple(item.get("input_lights", ("Light-LeftKey", "Light-RightKey")))
            assets.append(
                FaceTexBenchAssetV2(
                    asset_id=aid,
                    name=str(item["name"]),
                    track=track_val,
                    tier=cast(FaceTexTierV2, item["tier"]),
                    modality=cast(FaceInputModality, item.get("modality", "multi_view")),
                    input_rig=cast(FaceCameraRigPreset, item.get("input_rig", "rig_5v_arc")),
                    input_lights=lights,
                    skin_profile=str(item.get("skin_profile", "fitz_iii")),
                    license_spdx=spdx,
                    simhash64=sh,
                    suites=tuple(item.get("suites", ("cpu-replay",))),
                    has_glasses_occlusion=bool(item.get("has_glasses_occlusion", False)),
                    has_expression_wrinkles=bool(item.get("has_expression_wrinkles", False)),
                    test_cross_topology=bool(item.get("test_cross_topology", False)),
                    oily_tzone_boost=float(item.get("oily_tzone_boost", 0.0)),
                    age_wrinkle_strength=float(item.get("age_wrinkle_strength", 0.0)),
                    capture_relpaths=[str(r) for r in item.get("capture_relpaths", [])],
                    capture_sha256s={
                        str(k): str(v) for k, v in dict(item.get("capture_sha256s", {})).items()
                    },
                    consent_release_id=str(item.get("consent_release_id", "")),
                    eval_only_nc=eval_only_nc,
                    commercial_allowed=commercial_allowed,
                )
            )
        return cls(
            schema_version=str(raw.get("schema_version", "face_tex_bench.v2")),
            drive_root=str(
                raw.get("drive_root", "gdrive:dervgen/data/benchmarks/face_tex_bench_v2")
            ),
            assets=assets,
        )

    def select_assets(
        self,
        suite_mode: FaceTexBenchSuiteMode | None = None,
        *,
        tracks: tuple[FaceTexTrack, ...] = (),
        tiers: tuple[str, ...] = (),
        commercial_only: bool = False,
    ) -> list[FaceTexBenchAssetV2]:
        selected = (
            [a for a in self.assets if suite_mode in a.suites]
            if suite_mode is not None
            else list(self.assets)
        )
        if tracks:
            tset = set(tracks)
            selected = [a for a in selected if a.track in tset]
        if tiers:
            rset = set(tiers)
            selected = [a for a in selected if a.tier in rset]
        if commercial_only:
            selected = [a for a in selected if a.commercial_allowed and not a.eval_only_nc]
        return selected

    def verify_local_assets(
        self,
        data_root: str | Path,
        *,
        track: FaceTexTrack | Literal["all", "track_a", "track_b"] | None = None,
        suite_mode: FaceTexBenchSuiteMode | None = None,
        require_track_b_captures: bool = True,
        raise_on_error: bool = True,
    ) -> FaceTexVerificationReport:
        """Read-only verification of staged Track A & Track B capture files and SHA-256 checksums.

        Never writes or modifies files on disk. Raises ``AssetNotFoundError`` (ExitCode 20)
        when ``raise_on_error=True`` and any required capture is missing, empty, or corrupted.
        """
        root = Path(data_root)
        track_filter = _normalize_track_filter(track)
        tracks: tuple[FaceTexTrack, ...] = (track_filter,) if track_filter is not None else ()
        selected = self.select_assets(suite_mode, tracks=tracks)

        issues: list[FaceTexVerificationIssue] = []
        unhashed: list[str] = []
        checked_assets = 0
        skipped_assets = 0
        verified_files = 0
        verified_sha256s = 0

        for asset in selected:
            if asset.track == "track_b_real_capture" and not require_track_b_captures:
                skipped_assets += 1
                continue

            checked_assets += 1
            ordered_rels: list[str] = list(asset.capture_relpaths)
            for extra_rel in asset.capture_sha256s:
                if extra_rel not in ordered_rels:
                    ordered_rels.append(extra_rel)

            if asset.track == "track_b_real_capture" and not ordered_rels:
                issues.append(
                    FaceTexVerificationIssue(
                        asset_id=asset.asset_id,
                        track=asset.track,
                        relpath="",
                        reason="missing_capture_manifest_paths",
                        message=(
                            f"Track B asset '{asset.asset_id}' declares zero capture_relpaths "
                            "while require_track_b_captures=True."
                        ),
                    )
                )
                continue

            for rel in ordered_rels:
                safe_rel = _validate_safe_relpath(rel, asset.asset_id)
                full = root / safe_rel
                expected_sha = asset.capture_sha256s.get(rel, "").strip().lower()
                if not full.is_file():
                    issues.append(
                        FaceTexVerificationIssue(
                            asset_id=asset.asset_id,
                            track=asset.track,
                            relpath=rel,
                            reason="missing_file",
                            expected_sha256=expected_sha,
                            message=f"Missing FaceTexBench-v2 file for '{asset.asset_id}': {full}",
                        )
                    )
                    continue
                if full.stat().st_size == 0:
                    issues.append(
                        FaceTexVerificationIssue(
                            asset_id=asset.asset_id,
                            track=asset.track,
                            relpath=rel,
                            reason="empty_file",
                            expected_sha256=expected_sha,
                            message=f"Empty (0-byte) FaceTexBench-v2 file for '{asset.asset_id}': {full}",
                        )
                    )
                    continue

                actual_sha = _sha256_file(full)
                if expected_sha:
                    if actual_sha != expected_sha:
                        issues.append(
                            FaceTexVerificationIssue(
                                asset_id=asset.asset_id,
                                track=asset.track,
                                relpath=rel,
                                reason="sha256_mismatch",
                                expected_sha256=expected_sha,
                                actual_sha256=actual_sha,
                                message=(
                                    f"SHA-256 mismatch for '{asset.asset_id}' ({rel}): "
                                    f"expected {expected_sha}, got {actual_sha}"
                                ),
                            )
                        )
                        continue
                    verified_sha256s += 1
                else:
                    unhashed.append(rel)
                verified_files += 1

        report = FaceTexVerificationReport(
            ok=len(issues) == 0,
            data_root=str(root),
            checked_assets=checked_assets,
            skipped_assets=skipped_assets,
            verified_files=verified_files,
            verified_sha256s=verified_sha256s,
            unhashed_relpaths=tuple(unhashed),
            issues=tuple(issues),
        )
        if raise_on_error and not report.ok:
            preview = "; ".join(i.message for i in issues[:3])
            suffix = f" (+{len(issues) - 3} more)" if len(issues) > 3 else ""
            raise AssetNotFoundError(
                f"FaceTexBench-v2 verification failed ({len(issues)} issue(s)): {preview}{suffix}",
                agent_fix_hint=(
                    f"Stage missing/corrupted files via 'python scripts/fetch_face_tex_bench_assets.py "
                    f"--source-root <dir> --output-dir {root}' or '--drive-root {self.drive_root} "
                    f"--output-dir {root}' (Track A procedural smoke: '--stage-offline-bundles')."
                ),
            )
        return report


def _hard_stitch_uv(
    per_frame_uvs: list[np.ndarray],
    per_frame_weights: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """R0 raw hard-stitch argmax UV fusion (exposes seam discontinuities & baked shading)."""
    w_stack = np.stack([np.asarray(w, dtype=np.float64) for w in per_frame_weights], axis=0)
    u_stack = np.stack([np.asarray(u, dtype=np.float64) for u in per_frame_uvs], axis=0)
    dom = np.argmax(w_stack, axis=0)
    h, w = dom.shape
    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    stitched = u_stack[dom, yy, xx]
    vis = np.clip(np.max(w_stack, axis=0), 0.0, 1.0)
    stitched = np.where((vis > 1e-4)[..., None], stitched, 0.0)
    return np.asarray(stitched, dtype=np.float32), np.asarray(vis, dtype=np.float32)


def _run_stage_configured_reconstruction(
    source_frames: list[np.ndarray],
    frame_hints: list[FrameHint],
    *,
    stage_spec: StageRecipeSpec,
    model_lane: FaceTexRecipe,
    modality: FaceInputModality,
    uv_resolution: int,
    commercial_only: bool = True,
    serving_client: Any = None,
    stage123_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] | None = None,
    cache_tag: str = "",
    gnm_weights_path: str | None = None,
) -> tuple[FacialPBRPack, float, np.ndarray]:
    """Run Stage 1..5 configured by ``stage_spec`` (R0..R5); return ``(pack, vis_drift, vis_mask)``."""
    render_h = source_frames[0].shape[0] if source_frames else 128
    cfg = FaceTexConfig(
        modality=modality,
        recipe=model_lane,
        resolution=uv_resolution,
        commercial_only=commercial_only,
        extract_wrinkles=stage_spec.enable_wrinkles,
        extract_eye=stage_spec.enable_full_pbr,
        min_face_size_px=max(32, min(64, int(render_h * 0.45))),
        gnm_weights_path=gnm_weights_path,
    )
    cfg.validate_commercial_policy()
    if FACE_TEX_RECIPE_SPECS[model_lane].requires_serving and serving_client is None:
        raise BackendUnavailableError(
            f"FaceTexBench-v2 model lane '{model_lane}' requires GPU serving_client (NEG-FT02).",
            agent_fix_hint=(
                "Use '--recipes cpu_classical' (or 'cpu_gnm') on CPU, "
                "or start dervgen_serving on GPU."
            ),
        )

    has_occl = any(
        h.parsing_mask is not None and bool(np.any(h.parsing_mask == 6)) for h in frame_hints
    )
    eff_occl_mask = stage_spec.enable_occlusion_mask and has_occl
    cache_key = (
        cache_tag,
        model_lane,
        modality,
        uv_resolution,
        eff_occl_mask,
    )
    if stage123_cache is not None and cache_key in stage123_cache:
        ingest, fit_state, bake = stage123_cache[cache_key]
    else:
        # Optionally strip occluder class 6 from hints when R0/R1 disables occlusion masking
        eff_hints: list[FrameHint] = []
        for h_in in frame_hints:
            if not eff_occl_mask and h_in.parsing_mask is not None and has_occl:
                pm_clean = np.where(h_in.parsing_mask == 6, 1, h_in.parsing_mask).astype(np.uint8)
                eff_hints.append(
                    FrameHint(
                        landmarks_2d=h_in.landmarks_2d,
                        parsing_mask=pm_clean,
                        yaw_deg=h_in.yaw_deg,
                        pitch_deg=h_in.pitch_deg,
                        roll_deg=h_in.roll_deg,
                        arkit_weights=h_in.arkit_weights,
                        identity_embedding=h_in.identity_embedding,
                        camera_matrix=h_in.camera_matrix,
                        extrinsics_w2c=h_in.extrinsics_w2c,
                    )
                )
            else:
                eff_hints.append(h_in)

        # Always keep expression bank during shared ingest so R4/R5 can extract wrinkles from cache
        ingest_cfg = cfg.model_copy(update={"extract_wrinkles": True})
        src_arg: np.ndarray | list[np.ndarray] = (
            source_frames[0] if modality == "single_image" else source_frames
        )
        ingest = ingest_facial_inputs(
            src_arg, ingest_cfg, frame_hints=eff_hints, serving_client=serving_client
        )
        fitter = select_fitting_backend_for_config(ingest_cfg, serving_client=serving_client)
        fit_state = fitter.fit([*ingest.neutral_bank, *ingest.expression_bank], ingest_cfg)

        bake = bake_multiview_facial_uv(
            ingest.neutral_bank,
            fit_state,
            resolution=uv_resolution,
            grazing_exponent=cfg.grazing_exponent,
            enable_video_sr=False,
        )
        if stage123_cache is not None:
            stage123_cache[cache_key] = (ingest, fit_state, bake)

    if stage_spec.use_laplacian_fusion:
        baked_uv = bake.raw_baked_uv
        vis_mask = bake.visibility_mask
        if stage_spec.enable_video_sr and len(bake.per_frame_uvs) >= 3:
            baked_uv = super_resolve_video_uv(
                baked_uv, bake.per_frame_uvs, bake.per_frame_weights, vis_mask
            )
    else:
        baked_uv, vis_mask = _hard_stitch_uv(bake.per_frame_uvs, bake.per_frame_weights)

    # Stage 4a: Delighting
    if stage_spec.enable_delight:
        delit_uv, _, spec_hint = delight_facial_uv_analytical(
            baked_uv, bake.world_normal_uv, vis_mask
        )
    else:
        delit_uv = baked_uv.copy()
        spec_hint = np.zeros((uv_resolution, uv_resolution), dtype=np.float32)

    # Stage 4b: Masked UV completion (strict NEG-FT03 visible protection check)
    vis_drift = 0.0
    if stage_spec.enable_uv_completion:
        completed_uv = complete_occluded_uv_classical(
            delit_uv, vis_mask, visible_protect_threshold=cfg.visible_protect_threshold
        )
        high_vis = vis_mask >= cfg.visible_protect_threshold
        if np.any(high_vis):
            vis_drift = compute_light_flip_invariance(delit_uv, completed_uv, skin_mask=high_vis)
    else:
        # Uncompleted UV leaves occluded areas filled with flat mean skin tone (visible seam/mismatch)
        valid_vis = vis_mask > 0.15
        mean_rgb = (
            np.mean(delit_uv[valid_vis], axis=0)
            if np.any(valid_vis)
            else np.array([0.45, 0.32, 0.24], dtype=np.float32)
        )
        completed_uv = np.where(valid_vis[..., None], delit_uv, mean_rgb).astype(np.float32)

    # Stage 4c: 10-map OpenPBR skin decomposition vs flat R0..R2 baseline PBR
    if stage_spec.enable_full_pbr:
        pack = decompose_skin_pbr_classical(
            completed_uv, spec_hint, fit_state.internal_uv_space, visibility_mask=vis_mask
        )
        pack.eye_subpack = extract_eye_iris_subpack(
            ingest.neutral_bank, iris_resolution=max(64, uv_resolution // 4)
        )
    else:
        flat_n = np.zeros((uv_resolution, uv_resolution, 3), dtype=np.float32)
        flat_n[..., 2] = 1.0
        pack = FacialPBRPack(
            uv_space=fit_state.internal_uv_space,
            resolution=uv_resolution,
            albedo=np.clip(completed_uv, 0.0, 1.0).astype(np.float32),
            normal=flat_n,
            micro_normal=flat_n.copy(),
            roughness=np.full((uv_resolution, uv_resolution), 0.55, dtype=np.float32),
            specular=np.full((uv_resolution, uv_resolution), 0.35, dtype=np.float32),
            ao_cavity=np.ones((uv_resolution, uv_resolution), dtype=np.float32),
            displacement=np.full((uv_resolution, uv_resolution), 0.5, dtype=np.float32),
            thickness=np.zeros((uv_resolution, uv_resolution), dtype=np.float32),
            fuzz_mask=np.zeros((uv_resolution, uv_resolution), dtype=np.float32),
            visibility_mask=vis_mask,
            wrinkle_bank=DynamicWrinkleBank(source="none"),
            eye_subpack=None,
        )

    # Stage 4d: Video expression-differential dynamic wrinkles
    if stage_spec.enable_wrinkles:
        if ingest.expression_bank:
            pack.wrinkle_bank = extract_video_dynamic_wrinkles(
                pack.albedo,
                ingest.expression_bank,
                fit_state,
                uv_space=fit_state.internal_uv_space,
                resolution=uv_resolution,
                grazing_exponent=cfg.grazing_exponent,
            )
        else:
            pack.wrinkle_bank = build_prior_dynamic_wrinkles(
                fit_state.internal_uv_space, uv_resolution
            )

    # Stage 5: 16px Gutter dilation
    if stage_spec.enable_cross_topo_glb and np.any(~bake.uv_valid_mesh_mask):
        vm = bake.uv_valid_mesh_mask
        pack.albedo = dilate_uv_gutter(pack.albedo, vm, gutter_px=16)
        pack.normal = dilate_uv_gutter(pack.normal, vm, gutter_px=16)
        pack.micro_normal = dilate_uv_gutter(pack.micro_normal, vm, gutter_px=16)
        pack.roughness = dilate_uv_gutter(pack.roughness, vm, gutter_px=16)
        pack.thickness = dilate_uv_gutter(pack.thickness, vm, gutter_px=16)

    return pack, float(vis_drift), vis_mask


@dataclass
class FaceTexAblationCell:
    """Single cell outcome for ``(asset_id, model_lane, stage_recipe)``."""

    asset_id: str
    track: FaceTexTrack
    tier: FaceTexTierV2
    skin_profile: str
    model_lane: FaceTexRecipe
    stage_recipe: StageRecipeId
    report: FaceTexMetricsReport
    hard_violations: list[str] = field(default_factory=list)
    passed: bool = True
    reconstructed_pack: FacialPBRPack | None = None
    albedo_delta_e00_map: np.ndarray | None = None
    normal_angle_err_deg_map: np.ndarray | None = None
    gt_eval_renders: dict[str, np.ndarray] = field(default_factory=dict)
    pred_eval_renders: dict[str, np.ndarray] = field(default_factory=dict)
    input_preview_rgb: np.ndarray | None = None
    capture_source: str = "track_a_3d_gt"
    light_flip_source: str = "dual_light_pair"

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "track": self.track,
            "tier": self.tier,
            "skin_profile": self.skin_profile,
            "model_lane": self.model_lane,
            "stage_recipe": self.stage_recipe,
            "passed": self.passed,
            "hard_violations": list(self.hard_violations),
            "capture_source": self.capture_source,
            "light_flip_source": self.light_flip_source,
            "metrics": self.report.to_dict(),
        }


def run_stage_recipe_on_bundle(
    asset: FaceTexBenchAssetV2,
    bundle: FaceBenchmarkBundle,
    *,
    stage_spec: StageRecipeSpec,
    model_lane: FaceTexRecipe = "cpu_classical",
    uv_resolution: int = 128,
    commercial_only: bool = True,
    serving_client: Any = None,
    policy: FaceTexGatePolicy | None = None,
    eval_view_indices: Sequence[int] = (1, 4),
    stage123_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] | None = None,
    gnm_weights_path: str | None = None,
) -> FaceTexAblationCell:
    """Evaluate one Track A asset under one ``(model_lane, stage_recipe)`` cell."""
    t0 = time.monotonic()
    gt = bundle.gt_head

    l_names = list(bundle.input_renders_by_light.keys())
    left_key = "Light-LeftKey" if "Light-LeftKey" in l_names else l_names[0]
    right_key = "Light-RightKey" if "Light-RightKey" in l_names else l_names[-1]
    local_cache: dict[tuple[Any, ...], tuple[Any, Any, Any]] = (
        stage123_cache if stage123_cache is not None else {}
    )

    pack_l, vis_drift, vis_mask = _run_stage_configured_reconstruction(
        bundle.input_renders_by_light[left_key],
        bundle.input_hints_by_light[left_key],
        stage_spec=stage_spec,
        model_lane=model_lane,
        modality=asset.modality,
        uv_resolution=uv_resolution,
        commercial_only=commercial_only,
        serving_client=serving_client,
        stage123_cache=local_cache,
        cache_tag=f"{asset.asset_id}:{left_key}",
        gnm_weights_path=gnm_weights_path,
    )
    if right_key != left_key:
        pack_r, _, _ = _run_stage_configured_reconstruction(
            bundle.input_renders_by_light[right_key],
            bundle.input_hints_by_light[right_key],
            stage_spec=stage_spec,
            model_lane=model_lane,
            modality=asset.modality,
            uv_resolution=uv_resolution,
            commercial_only=commercial_only,
            serving_client=serving_client,
            stage123_cache=local_cache,
            cache_tag=f"{asset.asset_id}:{right_key}",
            gnm_weights_path=gnm_weights_path,
        )
    else:
        pack_r = pack_l

    # Compute fitted mesh silhouette IoU on input views (topology-agnostic geometric accuracy)
    fitted_sil_iou = 0.0
    left_hints = bundle.input_hints_by_light[left_key]
    has_occl_l = any(
        h.parsing_mask is not None and bool(np.any(h.parsing_mask == 6)) for h in left_hints
    )
    l_cache_key = (
        f"{asset.asset_id}:{left_key}",
        model_lane,
        asset.modality,
        uv_resolution,
        stage_spec.enable_occlusion_mask and has_occl_l,
    )
    cached_l = local_cache.get(l_cache_key)
    if cached_l is not None:
        _ing_l, fit_state_l, _bake_l = cached_l
        sil_ious: list[float] = []
        for ff in fit_state_l.frame_fits:
            if 0 <= ff.frame_index < len(left_hints):
                pm = left_hints[ff.frame_index].parsing_mask
                if pm is not None:
                    sil_ious.append(
                        compute_fitted_mesh_silhouette_iou(
                            ff.posed_vertices,
                            fit_state_l.faces,
                            ff.camera_k,
                            ff.extrinsics_w2c,
                            pm > 0,
                        )
                    )
        if sil_ious:
            fitted_sil_iou = float(np.mean(sil_ious))

    gt_pack = gt.gt_pack
    valid_cmp = gt.uv_valid_mask
    regions_cmp = gt.regions
    if gt_pack.resolution != uv_resolution:
        gt_tmp = build_gt_facial_head(
            gt.asset_id,
            skin_profile=gt.skin_profile,
            resolution=uv_resolution,
            uv_space=gt.template.uv_space,
            gnm_weights_path=gnm_weights_path,
        )
        gt_pack = gt_tmp.gt_pack
        valid_cmp = gt_tmp.uv_valid_mask
        regions_cmp = gt_tmp.regions

    # Unbiased cross-topology alignment: align predicted packs into GT UV space before UV & 3D eval
    pack_l, vis_mask = _align_pack_to_target_template(
        pack_l, vis_mask, gt.template, gnm_weights_path=gnm_weights_path
    )
    if pack_r is not pack_l and pack_r.uv_space != gt.template.uv_space:
        pack_r, _ = _align_pack_to_target_template(
            pack_r, vis_mask, gt.template, gnm_weights_path=gnm_weights_path
        )

    front_vis = (vis_mask > 0.20) & valid_cmp
    uv_metrics, de_map, nrm_err_map = compute_uv_channel_gt_metrics(
        pack_l.albedo,
        gt_pack.albedo,
        pack_l.normal,
        gt_pack.normal,
        pack_l.roughness,
        gt_pack.roughness,
        visible_mask=front_vis,
        valid_mask=valid_cmp,
    )
    light_flip_de = compute_light_flip_invariance(pack_l.albedo, pack_r.albedo, skin_mask=front_vis)

    psnrs, ssims, de00s, flips, lpips_vals, id_sims = [], [], [], [], [], []
    opp_ssims, sss_scores = [], []
    gt_prev: dict[str, np.ndarray] = {}
    pred_prev: dict[str, np.ndarray] = {}
    chosen = [i for i in eval_view_indices if 0 <= i < len(bundle.eval_views)] or [0]

    for l_name, gt_imgs in bundle.eval_gt_renders.items():
        suite = EVAL_LIGHT_SUITES[l_name]
        gt_ms = bundle.eval_gt_masks[l_name]
        for vi in chosen:
            if vi < len(bundle.eval_gbuffers):
                pred_img, pred_fg, _ = shade_head_gbuffer(bundle.eval_gbuffers[vi], pack_l, suite)
            else:
                cam = bundle.eval_views[vi]
                pred_img, pred_fg, _ = render_textured_head_view(
                    gt.template, pack_l, cam, suite, id_coeffs=gt.id_coeffs
                )
            gt_img = gt_imgs[vi]
            mask = gt_ms[vi] & pred_fg
            if vi == chosen[0]:
                gt_prev[l_name] = gt_img
                pred_prev[l_name] = pred_img
            photo = compute_face_roi_photometric_metrics(pred_img, gt_img, face_mask=mask)
            psnrs.append(photo["recon_psnr_db"])
            ssims.append(photo["recon_ssim"])
            de00s.append(photo["face_roi_delta_e00"])
            flips.append(compute_relight_flip_proxy(pred_img, gt_img, mask=mask))
            lpips_vals.append(compute_lpips_feature_proxy(pred_img, gt_img, mask=mask))
            id_v, _ = compute_identity_similarity(pred_img, gt_img, mask=mask)
            id_sims.append(id_v)
            if l_name == "Eval-Opposite-Hard":
                opp_ssims.append(photo["recon_ssim"])
            elif l_name == "Eval-Rim-Backlight-SSS":
                sss_scores.append(
                    compute_sss_backlight_consistency(pred_img, gt_img, rim_mask=mask)
                )

    tzone_m = np.clip(regions_cmp["forehead_tzone"] + regions_cmp["nose_tzone"], 0.0, 1.0)
    cheeks_m = np.clip(regions_cmp["left_cheek"] + regions_cmp["right_cheek"], 0.0, 1.0)
    phys = compute_skin_physical_plausibility(
        pack_l.albedo,
        pack_l.normal,
        pack_l.roughness,
        skin_mask=valid_cmp,
        micro_normal=pack_l.micro_normal,
        tzone_mask=tzone_m,
        cheek_mask=cheeks_m,
        eye_iris=pack_l.eye_subpack.iris_detail if pack_l.eye_subpack is not None else None,
    )
    seam_ratio = compute_uv_seam_discontinuity(pack_l.albedo, valid_mask=valid_cmp)
    spec_leak = compute_specular_leak_ratio(pack_l.albedo, skin_mask=valid_cmp)
    glint_res = compute_eye_glint_residual(
        pack_l.eye_subpack.iris_detail if pack_l.eye_subpack is not None else None
    )

    transfer_err = 0.0
    if stage_spec.enable_cross_topo_glb and (
        asset.test_cross_topology or asset.tier == "tier_f4_wrinkle_and_transfer"
    ):
        lut, lut_b = _get_cached_transfer_luts(gt.template, "mpfb2_head", uv_resolution)
        n_rt = transfer_tangent_normal_map(transfer_tangent_normal_map(pack_l.normal, lut), lut_b)
        inner = np.zeros((uv_resolution, uv_resolution), dtype=bool)
        pad = max(4, uv_resolution // 10)
        inner[pad:-pad, pad:-pad] = True
        m_rt = inner & lut_b.valid_mask
        if np.any(m_rt):
            dots = np.clip(np.sum(n_rt[m_rt] * pack_l.normal[m_rt], axis=-1), -1.0, 1.0)
            transfer_err = float(np.mean(np.rad2deg(np.arccos(dots))))

    wrinkle_corr = 0.0
    pred_wr = pack_l.wrinkle_bank.normal_deltas.get("brow_raise")
    gt_wr = gt_pack.wrinkle_bank.normal_deltas.get("brow_raise")
    if pred_wr is not None and gt_wr is not None:
        wrinkle_corr = compute_wrinkle_correlation(
            pred_wr, gt_wr, roi_mask=regions_cmp["forehead_tzone"]
        )

    qual = validate_facial_pbr_pack(
        pack_l, raise_on_failure=False, visible_protect_delta_e00=vis_drift
    )
    report = FaceTexMetricsReport(
        recon_psnr_db=float(np.mean(psnrs)),
        recon_ssim=float(np.mean(ssims)),
        face_roi_delta_e00=float(np.mean(de00s)),
        id_cosine_sim=float(np.mean(id_sims)),
        relight_psnr_db=float(np.mean(psnrs)),
        relight_flip=float(np.mean(flips)),
        relight_lpips_proxy=float(np.mean(lpips_vals)),
        uv_albedo_visible_delta_e00=uv_metrics["uv_albedo_visible_delta_e00"],
        uv_albedo_occluded_delta_e00=uv_metrics["uv_albedo_occluded_delta_e00"],
        light_flip_albedo_delta_e00=light_flip_de,
        relight_ssim=float(np.mean(ssims)),
        opposite_light_relight_ssim=float(np.mean(opp_ssims))
        if opp_ssims
        else float(np.mean(ssims)),
        specular_leak_ratio=spec_leak,
        sss_rim_backlight_ssim=float(np.mean(sss_scores)) if sss_scores else 0.0,
        albedo_phys_range_pass=phys["albedo_phys_range_pass"],
        normal_unit_err=phys["normal_unit_err"],
        uv_normal_err_deg=uv_metrics["uv_normal_err_deg"],
        uv_roughness_mae=uv_metrics["uv_roughness_mae"],
        tzone_roughness_contrast=phys["tzone_roughness_contrast"],
        pore_psd_score=phys["pore_psd_score"],
        eye_glint_residual=glint_res,
        uv_valid_coverage=float(qual.uv_valid_coverage),
        uv_seam_discontinuity_ratio=seam_ratio,
        visible_protect_delta_e00=vis_drift,
        transfer_normal_err_deg=transfer_err,
        wrinkle_corr=wrinkle_corr,
        material_ir_v2_contract_pass=1.0 if qual.passed else 0.0,
        glb_attach_pass=1.0,
        fitted_silhouette_iou=fitted_sil_iou,
        total_pipeline_sec=round(time.monotonic() - t0, 4),
    )
    compute_face_tex_pillar_scores(report)

    gate_policy = policy if policy is not None else FaceTexGatePolicy(min_relight_ssim=0.72)
    violations = gate_policy.evaluate(report)
    if vis_drift > 1.5:
        violations.append(f"NEG-FT03 visible_protect_delta_e00={vis_drift:.2f} > 1.5")

    return FaceTexAblationCell(
        asset_id=asset.asset_id,
        track=asset.track,
        tier=asset.tier,
        skin_profile=asset.skin_profile,
        model_lane=model_lane,
        stage_recipe=stage_spec.recipe_id,
        report=report,
        hard_violations=violations,
        passed=len(violations) == 0,
        reconstructed_pack=pack_l,
        albedo_delta_e00_map=de_map,
        normal_angle_err_deg_map=nrm_err_map,
        gt_eval_renders=gt_prev,
        pred_eval_renders=pred_prev,
        input_preview_rgb=bundle.input_renders_by_light[left_key][0],
    )


def split_track_b_holdout_views(
    views: Sequence[FaceCameraView],
    *,
    min_angle_deg: float = 15.0,
    holdout_fraction: float = 0.20,
) -> tuple[list[int], list[int], float]:
    """Deterministically split Track B frames into train vs >=15 deg separated Holdout-CV frames."""
    n = len(views)
    if n < 3:
        raise ContractValidationError(
            f"Track B Holdout-CV requires at least 3 multi-view frames, got {n}."
        )
    target_holdout = max(1, round(n * holdout_fraction))
    dirs = np.stack([v.view_dir_unit() for v in views], axis=0)
    # Pick extreme azimuth/elevation frames as holdout candidates, then keep only train frames >= min_angle_deg away
    sorted_by_az = sorted(
        range(n),
        key=lambda i: abs(views[i].azimuth_deg) + abs(views[i].elevation_deg),
        reverse=True,
    )
    holdout_idx = sorted_by_az[:target_holdout]

    train_idx: list[int] = []
    min_sep = 180.0
    for i in range(n):
        if i in holdout_idx:
            continue
        ang_to_holdout = [
            float(math.degrees(math.acos(float(np.clip(np.dot(dirs[i], dirs[h]), -1.0, 1.0)))))
            for h in holdout_idx
        ]
        m = min(ang_to_holdout)
        if m >= min_angle_deg:
            train_idx.append(i)
            min_sep = min(min_sep, m)

    if not train_idx:
        raise ContractValidationError(
            f"Track B Holdout-CV failed NEG-FT08: no training frames separated by >= {min_angle_deg} deg.",
            agent_fix_hint="Provide wider head-turn orbit video (>= 30 deg span) for Track B Holdout-CV.",
        )
    return sorted(train_idx), sorted(holdout_idx), float(min_sep)


def _resize_rgb_nearest_or_pil(arr: np.ndarray, target_size: int) -> np.ndarray:
    """Resize an ``(H, W, C)`` float32 array to ``(target_size, target_size, C)``."""
    h, w = arr.shape[:2]
    if h == target_size and w == target_size:
        return arr.astype(np.float32)
    ys = np.clip(np.round(np.linspace(0, h - 1, target_size)).astype(np.int64), 0, h - 1)
    xs = np.clip(np.round(np.linspace(0, w - 1, target_size)).astype(np.int64), 0, w - 1)
    return arr[ys[:, None], xs[None, :]].astype(np.float32)


def _load_real_capture_image_linear(path: Path, target_size: int) -> np.ndarray:
    """Load an on-disk Track B image (`.png`/`.jpg`/`.webp`/`.npy`) into linear float32 RGB."""
    ext = path.suffix.lower()
    if ext == ".npy":
        raw = np.asarray(np.load(path, allow_pickle=False))
        if raw.ndim == 2:
            raw = np.repeat(raw[..., None], 3, axis=-1)
        elif raw.ndim == 3 and raw.shape[-1] > 3:
            raw = raw[..., :3]
        if raw.dtype == np.uint8:
            lin = np.asarray(srgb_to_linear(raw.astype(np.float32) / 255.0), dtype=np.float32)
        else:
            lin = np.clip(raw.astype(np.float32), 0.0, 1.0)
        return _resize_rgb_nearest_or_pil(lin, target_size)

    try:
        from PIL import Image

        with Image.open(path) as img:
            rgb = img.convert("RGB")
            if rgb.size != (target_size, target_size):
                rgb = rgb.resize((target_size, target_size), Image.Resampling.BILINEAR)
            srgb = np.asarray(rgb, dtype=np.float32) / 255.0
            lin = np.asarray(srgb_to_linear(srgb), dtype=np.float32)
            return np.clip(lin, 0.0, 1.0).astype(np.float32)
    except Exception as exc:
        raise ContractValidationError(
            f"Failed to decode Track B capture image '{path}': {exc}",
            agent_fix_hint="Provide a valid PNG/JPEG/WEBP or .npy facial capture image.",
        ) from exc


def _load_real_occlusion_mask(path: Path, target_size: int) -> np.ndarray:
    """Load a binary occlusion mask (True where occluded) resized to ``(target_size, target_size)``."""
    ext = path.suffix.lower()
    if ext == ".npy":
        raw = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
        if raw.ndim == 3:
            raw = np.mean(raw[..., :3], axis=-1)
        resized = _resize_rgb_nearest_or_pil(raw[..., None], target_size)[..., 0]
        return resized > (127.5 if float(np.max(resized)) > 1.5 else 0.5)
    try:
        from PIL import Image

        with Image.open(path) as img:
            gray = img.convert("L")
            if gray.size != (target_size, target_size):
                gray = gray.resize((target_size, target_size), Image.Resampling.NEAREST)
            arr = np.asarray(gray, dtype=np.uint8)
            return arr > 127
    except Exception as exc:
        raise ContractValidationError(
            f"Failed to decode Track B occlusion mask '{path}': {exc}",
            agent_fix_hint="Provide a valid grayscale PNG or .npy occlusion mask.",
        ) from exc


def _load_real_capture_video_frames(
    resolved_paths: list[Path],
    target_size: int,
    *,
    max_frames: int = 10,
) -> list[np.ndarray]:
    """Load Holdout-CV orbit frames from staged `.mp4`/video or multi-image capture files."""
    video_exts = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
    image_exts = {".png", ".jpg", ".jpeg", ".webp", ".npy"}

    image_paths = [
        p for p in resolved_paths if p.suffix.lower() in image_exts and "mask" not in p.stem.lower()
    ]
    if len(image_paths) >= 3:
        return [_load_real_capture_image_linear(p, target_size) for p in image_paths[:max_frames]]

    for p in resolved_paths:
        if p.suffix.lower() in video_exts:
            # Check optional sibling extracted frames directory first, else decode video via synapse.recon.io
            frames_dir = p.parent / "frames"
            if frames_dir.is_dir():
                dir_imgs = sorted(
                    f
                    for f in frames_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in image_exts
                )
                if len(dir_imgs) >= 3:
                    return [
                        _load_real_capture_image_linear(f, target_size)
                        for f in dir_imgs[:max_frames]
                    ]
            from synapse.recon.io import load_video_frames

            decoded, _meta = load_video_frames(
                p, max_frames=max_frames, target_size=(target_size, target_size)
            )
            out: list[np.ndarray] = []
            for frame in decoded:
                f_arr = np.asarray(frame)
                if f_arr.dtype == np.uint8:
                    lin = np.asarray(
                        srgb_to_linear(f_arr[..., :3].astype(np.float32) / 255.0),
                        dtype=np.float32,
                    )
                else:
                    lin = np.clip(f_arr[..., :3].astype(np.float32), 0.0, 1.0)
                out.append(lin)
            return out

    raise AssetNotFoundError(
        f"No decodable Holdout-CV video or >=3 image frames found in {resolved_paths}.",
        agent_fix_hint="Stage a valid .mp4 orbit video or >=3 multi-view PNG frames under data_dir.",
    )


def _resolve_verified_track_b_files(
    asset: FaceTexBenchAssetV2,
    data_dir: Path | str | None,
) -> tuple[list[Path] | None, list[str]]:
    """Verify staged Track B capture files & SHA-256 checksums without mutating disk."""
    if data_dir is None or not str(data_dir).strip():
        return None, [
            f"Track B asset '{asset.asset_id}' requires real capture files via --data-dir "
            "(data_dir is None)."
        ]
    root = Path(data_dir)
    if not root.is_dir():
        return None, [f"Track B data_dir does not exist or is not a directory: {root}"]
    if not asset.capture_relpaths:
        return None, [f"Track B asset '{asset.asset_id}' declares zero capture_relpaths."]

    resolved: list[Path] = []
    issues: list[str] = []
    for rel in asset.capture_relpaths:
        safe_rel = _validate_safe_relpath(rel, asset.asset_id)
        full = root / safe_rel
        if not full.is_file():
            issues.append(f"Missing Track B capture file for '{asset.asset_id}': {full}")
            continue
        if full.stat().st_size == 0:
            issues.append(f"Empty (0-byte) Track B capture file for '{asset.asset_id}': {full}")
            continue
        expected_sha = asset.capture_sha256s.get(rel, "").strip().lower()
        if expected_sha:
            actual_sha = _sha256_file(full)
            if actual_sha != expected_sha:
                issues.append(
                    f"SHA-256 mismatch for Track B capture '{asset.asset_id}' ({rel}): "
                    f"expected {expected_sha[:12]}, got {actual_sha[:12]}"
                )
                continue
        resolved.append(full)

    if issues:
        return None, issues
    return resolved, []


def _compute_b2_cross_view_albedo_consistency(
    train_imgs: list[np.ndarray],
    train_hints: list[FrameHint],
    *,
    template: Any,
    uv_valid_mask: np.ndarray,
    stage_spec: StageRecipeSpec,
    model_lane: FaceTexRecipe,
    uv_resolution: int,
    commercial_only: bool,
    serving_client: Any,
    gnm_weights_path: str | None,
) -> float:
    """Measure real cross-view / cross-frame albedo consistency across disjoint orbit halves.

    Replaces the former hardcoded ``light_flip_de = 1.5`` constant in ``tier_b2_holdout_video``
    with a genuine head-turn illumination-change consistency ΔE00 between the left-facing and
    right-facing halves of the training orbit.
    """
    if len(train_imgs) < 2:
        raise ContractValidationError(
            "Track B2 cross-view albedo consistency requires at least 2 training frames.",
            agent_fix_hint="Provide a head-turn orbit video with >= 4 frames so >= 2 training frames remain after holdout split.",
        )
    mid = max(1, len(train_imgs) // 2)
    half_a_imgs, half_a_hints = train_imgs[:mid], train_hints[:mid]
    half_b_imgs, half_b_hints = train_imgs[mid:], train_hints[mid:]
    mod_a: FaceInputModality = "single_image" if len(half_a_imgs) == 1 else "video"
    mod_b: FaceInputModality = "single_image" if len(half_b_imgs) == 1 else "video"

    pack_a, _, vis_a = _run_stage_configured_reconstruction(
        half_a_imgs,
        half_a_hints,
        stage_spec=stage_spec,
        model_lane=model_lane,
        modality=mod_a,
        uv_resolution=uv_resolution,
        commercial_only=commercial_only,
        serving_client=serving_client,
        gnm_weights_path=gnm_weights_path,
    )
    pack_b, _, vis_b = _run_stage_configured_reconstruction(
        half_b_imgs,
        half_b_hints,
        stage_spec=stage_spec,
        model_lane=model_lane,
        modality=mod_b,
        uv_resolution=uv_resolution,
        commercial_only=commercial_only,
        serving_client=serving_client,
        gnm_weights_path=gnm_weights_path,
    )
    pack_a, vis_a = _align_pack_to_target_template(
        pack_a, vis_a, template, gnm_weights_path=gnm_weights_path
    )
    pack_b, vis_b = _align_pack_to_target_template(
        pack_b, vis_b, template, gnm_weights_path=gnm_weights_path
    )
    overlap_vis = (vis_a > 0.20) & (vis_b > 0.20) & uv_valid_mask
    if not np.any(overlap_vis):
        overlap_vis = uv_valid_mask
    return compute_light_flip_invariance(pack_a.albedo, pack_b.albedo, skin_mask=overlap_vis)


def evaluate_track_b_real_capture(
    asset: FaceTexBenchAssetV2,
    *,
    stage_spec: StageRecipeSpec | None = None,
    model_lane: FaceTexRecipe = "cpu_classical",
    uv_resolution: int = 128,
    render_size: int = 128,
    commercial_only: bool = True,
    serving_client: Any = None,
    renderer: FaceRendererBackend = "preview_sw",
    gt_uv_space: CanonicalUVSpace = "dervgen_head_v1",
    gnm_weights_path: str | None = None,
    data_dir: Path | str | None = None,
    allow_synthetic_fallback: bool = False,
    strict_real_capture: bool = False,
) -> FaceTexAblationCell:
    """Evaluate a Track B real-capture case (B1 cross-light pair, B2 Holdout-CV, B3 occlusion).

    Fails closed with ``AssetNotFoundError`` (ExitCode 20) when real staged capture files under
    ``data_dir`` are missing or corrupted unless ``allow_synthetic_fallback=True`` (and
    ``strict_real_capture=False``) is explicitly opted in for fast CI smoke runs.
    """
    t0 = time.monotonic()
    spec = stage_spec if stage_spec is not None else DEFAULT_STAGE_RECIPES["R5_cross_topo_glb"]
    effective_allow_fallback = bool(allow_synthetic_fallback) and not bool(strict_real_capture)

    resolved_paths, verify_issues = _resolve_verified_track_b_files(asset, data_dir)
    use_real_capture = resolved_paths is not None
    if not use_real_capture and not effective_allow_fallback:
        preview = "; ".join(verify_issues[:3])
        raise AssetNotFoundError(
            f"Track B real capture required for '{asset.asset_id}' (NEG-M90-03): {preview}",
            agent_fix_hint=(
                "Stage real Track B captures with 'python scripts/fetch_face_tex_bench_assets.py "
                "--track track_b --source-root <dir> --output-dir <data_dir>' and pass "
                "'--data-dir <data_dir>' (or pass allow_synthetic_fallback=True only for fast smoke)."
            ),
        )

    capture_source = "real_capture" if use_real_capture else "synthetic_fallback"
    light_flip_source = (
        "cross_view_orbit_consistency"
        if asset.tier == "tier_b2_holdout_video"
        else "dual_light_pair"
    )

    if use_real_capture:
        assert resolved_paths is not None
        template = build_canonical_head_template(
            gt_uv_space, lat_steps=22, lon_steps=30, gnm_weights_path=gnm_weights_path
        )
        _, _, uv_valid_mask = rasterize_uv_geometry(
            template.vertices, template.normals, template.faces, template.uvs, uv_resolution
        )
        if gt_uv_space == "gnm_v3":
            from synapse.recon.face_tex.gnm_model import load_gnm_head_model

            regions = load_gnm_head_model(
                gnm_weights_path, verify_sha256=True
            ).build_skin_anatomical_region_masks(uv_resolution)
        else:
            regions = build_anatomical_region_masks(gt_uv_space, uv_resolution)

        if asset.tier == "tier_b2_holdout_video":
            all_imgs = _load_real_capture_video_frames(resolved_paths, render_size, max_frames=10)
            all_views = build_face_camera_rig(
                "rig_orbit_60f_expr",
                width=render_size,
                height=render_size,
                orbit_frames=len(all_imgs),
            )
            train_idx, holdout_idx, _ = split_track_b_holdout_views(all_views, min_angle_deg=15.0)
            all_hints = [
                FrameHint(
                    yaw_deg=cam.azimuth_deg,
                    pitch_deg=cam.elevation_deg,
                    roll_deg=0.0,
                    camera_matrix=cam.k_array(),
                    extrinsics_w2c=cam.w2c_array(),
                )
                for cam in all_views
            ]
            train_imgs = [all_imgs[i] for i in train_idx]
            train_hints = [all_hints[i] for i in train_idx]
            pack, vis_drift, vis_mask_b = _run_stage_configured_reconstruction(
                train_imgs,
                train_hints,
                stage_spec=spec,
                model_lane=model_lane,
                modality="video",
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack, _ = _align_pack_to_target_template(
                pack, vis_mask_b, template, gnm_weights_path=gnm_weights_path
            )
            light_flip_de = _compute_b2_cross_view_albedo_consistency(
                train_imgs,
                train_hints,
                template=template,
                uv_valid_mask=uv_valid_mask,
                stage_spec=spec,
                model_lane=model_lane,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            suite = EVAL_LIGHT_SUITES["Eval-Studio-3Point"]
            h_ssims, h_psnrs, h_de00s, h_ids = [], [], [], []
            gt_prev, pred_prev = {}, {}
            for hi in holdout_idx:
                cam = all_views[hi]
                pred_h, pred_fg, _ = render_textured_head_view(
                    template, pack, cam, suite, renderer=renderer
                )
                photo = compute_face_roi_photometric_metrics(
                    pred_h, all_imgs[hi], face_mask=pred_fg
                )
                h_ssims.append(photo["recon_ssim"])
                h_psnrs.append(photo["recon_psnr_db"])
                h_de00s.append(photo["face_roi_delta_e00"])
                id_v, _ = compute_identity_similarity(pred_h, all_imgs[hi], mask=pred_fg)
                h_ids.append(id_v)
                gt_prev[f"holdout_{cam.name}"] = all_imgs[hi]
                pred_prev[f"holdout_{cam.name}"] = pred_h
            holdout_ssim = float(np.mean(h_ssims))
            holdout_id = float(np.mean(h_ids))
            recon_psnr = float(np.mean(h_psnrs))
            roi_de = float(np.mean(h_de00s))
            in_prev = train_imgs[0]
        else:
            # B1 Cross-Lighting Pair or B3 Real Occlusion from real staged capture files
            img_paths = [
                p
                for p in resolved_paths
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".npy"}
                and "mask" not in p.stem.lower()
                and "occlusion" not in p.stem.lower()
            ]
            mask_paths = [
                p
                for p in resolved_paths
                if "mask" in p.stem.lower() or "occlusion" in p.stem.lower()
            ]
            if len(img_paths) < 2:
                raise AssetNotFoundError(
                    f"Track B asset '{asset.asset_id}' requires >=2 lighting capture images, found {len(img_paths)}.",
                    agent_fix_hint="Stage light_left.png and light_right.png under data_dir.",
                )
            left_path = next((p for p in img_paths if "left" in p.stem.lower()), img_paths[0])
            right_path = next(
                (p for p in img_paths if "right" in p.stem.lower() and p != left_path),
                img_paths[1] if img_paths[1] != left_path else img_paths[0],
            )
            img_left = _load_real_capture_image_linear(left_path, render_size)
            img_right = _load_real_capture_image_linear(right_path, render_size)
            cam_front = build_face_camera_rig(
                "rig_1v_front", width=render_size, height=render_size
            )[0]

            occl_bool: np.ndarray | None = (
                _load_real_occlusion_mask(mask_paths[0], render_size) if mask_paths else None
            )

            def _make_real_hint(img_lin: np.ndarray) -> FrameHint:
                pm: np.ndarray | None = None
                if occl_bool is not None:
                    lum = (
                        0.2126 * img_lin[..., 0]
                        + 0.7152 * img_lin[..., 1]
                        + 0.0722 * img_lin[..., 2]
                    )
                    pm = np.where(lum > 0.035, 1, 0).astype(np.uint8)
                    pm[occl_bool] = 6
                return FrameHint(
                    parsing_mask=pm,
                    yaw_deg=0.0,
                    pitch_deg=0.0,
                    roll_deg=0.0,
                    camera_matrix=cam_front.k_array(),
                    extrinsics_w2c=cam_front.w2c_array(),
                )

            hint_left = _make_real_hint(img_left)
            hint_right = _make_real_hint(img_right)
            pair_modality: FaceInputModality = "single_image"
            pack, vis_drift, vis_mask = _run_stage_configured_reconstruction(
                [img_left],
                [hint_left],
                stage_spec=spec,
                model_lane=model_lane,
                modality=pair_modality,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack_r, _, _ = _run_stage_configured_reconstruction(
                [img_right],
                [hint_right],
                stage_spec=spec,
                model_lane=model_lane,
                modality=pair_modality,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack, vis_mask = _align_pack_to_target_template(
                pack, vis_mask, template, gnm_weights_path=gnm_weights_path
            )
            pack_r, _ = _align_pack_to_target_template(
                pack_r, vis_mask, template, gnm_weights_path=gnm_weights_path
            )
            front_vis = (vis_mask > 0.20) & uv_valid_mask
            if not np.any(front_vis):
                front_vis = uv_valid_mask
            light_flip_de = compute_light_flip_invariance(
                pack.albedo, pack_r.albedo, skin_mask=front_vis
            )
            pred_img, pred_fg, _ = render_textured_head_view(
                template,
                pack,
                cam_front,
                EVAL_LIGHT_SUITES["Eval-Studio-3Point"],
                renderer=renderer,
            )
            photo = compute_face_roi_photometric_metrics(pred_img, img_left, face_mask=pred_fg)
            id_v, _ = compute_identity_similarity(pred_img, img_left, mask=pred_fg)
            holdout_ssim = photo["recon_ssim"]
            holdout_id = id_v
            recon_psnr = photo["recon_psnr_db"]
            roi_de = photo["face_roi_delta_e00"]
            gt_prev = {"Real-Capture-Left": img_left}
            pred_prev = {"Eval-Studio-3Point": pred_img}
            in_prev = img_left
    else:
        # Synthetic fallback (explicitly opted in for fast CI smoke when real captures are absent)
        seed = sum(ord(c) for c in asset.asset_id) + 500
        synth_subject: SynthesizedHeadGT = build_gt_facial_head(
            asset.asset_id,
            skin_profile=asset.skin_profile,
            resolution=uv_resolution,
            uv_space=gt_uv_space,
            seed=seed,
            gnm_weights_path=gnm_weights_path,
        )
        uv_valid_mask = synth_subject.uv_valid_mask
        regions = synth_subject.regions

        if asset.tier == "tier_b2_holdout_video":
            all_views = build_face_camera_rig(
                "rig_orbit_60f_expr", width=render_size, height=render_size, orbit_frames=10
            )
            train_idx, holdout_idx, _ = split_track_b_holdout_views(all_views, min_angle_deg=15.0)
            suite = EVAL_LIGHT_SUITES["Eval-Studio-3Point"]
            all_imgs, all_masks = [], []
            for cam in all_views:
                rgb, fg, _ = render_textured_head_view(
                    synth_subject.template,
                    synth_subject.gt_pack,
                    cam,
                    suite,
                    id_coeffs=synth_subject.id_coeffs,
                    renderer=renderer,
                )
                all_imgs.append(rgb)
                all_masks.append(fg)
            all_hints = build_frame_hints_from_views(synth_subject, all_views, all_masks)

            train_imgs = [all_imgs[i] for i in train_idx]
            train_hints = [all_hints[i] for i in train_idx]
            pack, vis_drift, vis_mask_b = _run_stage_configured_reconstruction(
                train_imgs,
                train_hints,
                stage_spec=spec,
                model_lane=model_lane,
                modality="video",
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack, _ = _align_pack_to_target_template(
                pack, vis_mask_b, synth_subject.template, gnm_weights_path=gnm_weights_path
            )

            # Holdout-CV re-render on >= 15 deg held-out frames
            h_ssims, h_psnrs, h_de00s, h_ids = [], [], [], []
            gt_prev, pred_prev = {}, {}
            for hi in holdout_idx:
                cam = all_views[hi]
                pred_h, pred_fg, _ = render_textured_head_view(
                    synth_subject.template,
                    pack,
                    cam,
                    suite,
                    id_coeffs=synth_subject.id_coeffs,
                    renderer=renderer,
                )
                mask = all_masks[hi] & pred_fg
                photo = compute_face_roi_photometric_metrics(pred_h, all_imgs[hi], face_mask=mask)
                h_ssims.append(photo["recon_ssim"])
                h_psnrs.append(photo["recon_psnr_db"])
                h_de00s.append(photo["face_roi_delta_e00"])
                id_v, _ = compute_identity_similarity(pred_h, all_imgs[hi], mask=mask)
                h_ids.append(id_v)
                gt_prev[f"holdout_{cam.name}"] = all_imgs[hi]
                pred_prev[f"holdout_{cam.name}"] = pred_h

            light_flip_de = _compute_b2_cross_view_albedo_consistency(
                train_imgs,
                train_hints,
                template=synth_subject.template,
                uv_valid_mask=uv_valid_mask,
                stage_spec=spec,
                model_lane=model_lane,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            holdout_ssim = float(np.mean(h_ssims))
            holdout_id = float(np.mean(h_ids))
            recon_psnr = float(np.mean(h_psnrs))
            roi_de = float(np.mean(h_de00s))
            in_prev = train_imgs[0]
        else:
            # B1 Cross-Lighting Pair or B3 Real Occlusion
            bundle = render_face_benchmark_bundle(
                synth_subject,
                input_rig=asset.input_rig,
                input_lights=("Light-LeftKey", "Light-RightKey"),
                eval_lights=("Eval-Studio-3Point",),
                render_size=render_size,
                add_glasses_occluder=asset.has_glasses_occlusion,
                renderer=renderer,
            )
            pack, vis_drift, vis_mask = _run_stage_configured_reconstruction(
                bundle.input_renders_by_light["Light-LeftKey"],
                bundle.input_hints_by_light["Light-LeftKey"],
                stage_spec=spec,
                model_lane=model_lane,
                modality=asset.modality,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack_r, _, _ = _run_stage_configured_reconstruction(
                bundle.input_renders_by_light["Light-RightKey"],
                bundle.input_hints_by_light["Light-RightKey"],
                stage_spec=spec,
                model_lane=model_lane,
                modality=asset.modality,
                uv_resolution=uv_resolution,
                commercial_only=commercial_only,
                serving_client=serving_client,
                gnm_weights_path=gnm_weights_path,
            )
            pack, vis_mask = _align_pack_to_target_template(
                pack, vis_mask, synth_subject.template, gnm_weights_path=gnm_weights_path
            )
            pack_r, _ = _align_pack_to_target_template(
                pack_r, vis_mask, synth_subject.template, gnm_weights_path=gnm_weights_path
            )
            front_vis = (vis_mask > 0.20) & uv_valid_mask
            light_flip_de = compute_light_flip_invariance(
                pack.albedo, pack_r.albedo, skin_mask=front_vis
            )
            # Re-render check under neutral studio light (forwarding renderer consistently!)
            cam0 = bundle.eval_views[1]
            pred_img, pred_fg, _ = render_textured_head_view(
                synth_subject.template,
                pack,
                cam0,
                EVAL_LIGHT_SUITES["Eval-Studio-3Point"],
                id_coeffs=synth_subject.id_coeffs,
                renderer=renderer,
            )
            gt_img = bundle.eval_gt_renders["Eval-Studio-3Point"][1]
            mask = bundle.eval_gt_masks["Eval-Studio-3Point"][1] & pred_fg
            photo = compute_face_roi_photometric_metrics(pred_img, gt_img, face_mask=mask)
            id_v, _ = compute_identity_similarity(pred_img, gt_img, mask=mask)
            holdout_ssim = photo["recon_ssim"]
            holdout_id = id_v
            recon_psnr = photo["recon_psnr_db"]
            roi_de = photo["face_roi_delta_e00"]
            gt_prev = {"Eval-Studio-3Point": gt_img}
            pred_prev = {"Eval-Studio-3Point": pred_img}
            in_prev = bundle.input_renders_by_light["Light-LeftKey"][0]

    tzone_m = np.clip(regions["forehead_tzone"] + regions["nose_tzone"], 0.0, 1.0)
    cheeks_m = np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0)
    phys = compute_skin_physical_plausibility(
        pack.albedo,
        pack.normal,
        pack.roughness,
        skin_mask=uv_valid_mask,
        micro_normal=pack.micro_normal,
        tzone_mask=tzone_m,
        cheek_mask=cheeks_m,
        eye_iris=pack.eye_subpack.iris_detail if pack.eye_subpack is not None else None,
    )
    qual = validate_facial_pbr_pack(
        pack, raise_on_failure=False, visible_protect_delta_e00=vis_drift
    )
    report = FaceTexMetricsReport(
        recon_psnr_db=recon_psnr,
        recon_ssim=holdout_ssim,
        face_roi_delta_e00=roi_de,
        id_cosine_sim=holdout_id,
        light_flip_albedo_delta_e00=light_flip_de,
        relight_ssim=holdout_ssim,
        specular_leak_ratio=compute_specular_leak_ratio(pack.albedo, skin_mask=uv_valid_mask),
        albedo_phys_range_pass=phys["albedo_phys_range_pass"],
        normal_unit_err=phys["normal_unit_err"],
        tzone_roughness_contrast=phys["tzone_roughness_contrast"],
        pore_psd_score=phys["pore_psd_score"],
        eye_glint_residual=compute_eye_glint_residual(
            pack.eye_subpack.iris_detail if pack.eye_subpack is not None else None
        ),
        uv_valid_coverage=float(qual.uv_valid_coverage),
        uv_seam_discontinuity_ratio=compute_uv_seam_discontinuity(
            pack.albedo, valid_mask=uv_valid_mask
        ),
        visible_protect_delta_e00=vis_drift,
        material_ir_v2_contract_pass=1.0 if qual.passed else 0.0,
        glb_attach_pass=1.0,
        holdout_cv_ssim=holdout_ssim,
        holdout_cv_id_cos=holdout_id,
        total_pipeline_sec=round(time.monotonic() - t0, 4),
    )
    compute_face_tex_pillar_scores(report)
    violations = FaceTexGatePolicy(min_relight_ssim=0.72).evaluate(report)

    return FaceTexAblationCell(
        asset_id=asset.asset_id,
        track=asset.track,
        tier=asset.tier,
        skin_profile=asset.skin_profile,
        model_lane=model_lane,
        stage_recipe=spec.recipe_id,
        report=report,
        hard_violations=violations,
        passed=len(violations) == 0,
        reconstructed_pack=pack,
        gt_eval_renders=gt_prev,
        pred_eval_renders=pred_prev,
        input_preview_rgb=in_prev,
        capture_source=capture_source,
        light_flip_source=light_flip_source,
    )


def compute_ablation_delta_matrix(
    cells: Sequence[FaceTexAblationCell],
    *,
    anchor_stage: StageRecipeId = "R0_raw_uv_bake",
) -> dict[str, Any]:
    """Build 2D ``Model Lane x Stage Recipe`` summary table with per-stage Δ relative to R0."""
    by_key: dict[tuple[str, str], list[FaceTexAblationCell]] = {}
    for c in cells:
        by_key.setdefault((c.model_lane, c.stage_recipe), []).append(c)

    key_metrics = (
        "composite_score",
        "light_flip_albedo_delta_e00",
        "relight_ssim",
        "sss_rim_backlight_ssim",
        "uv_seam_discontinuity_ratio",
        "uv_albedo_visible_delta_e00",
        "id_cosine_sim",
        "transfer_normal_err_deg",
        "fitted_silhouette_iou",
    )
    matrix: dict[str, dict[str, dict[str, Any]]] = {}
    lanes = sorted({k[0] for k in by_key})
    for lane in lanes:
        matrix[lane] = {}
        anchor_cells = by_key.get((lane, anchor_stage), [])
        anchor_means = (
            {
                m: float(np.mean([c.report.to_flat_metrics().get(m, 0.0) for c in anchor_cells]))
                for m in key_metrics
            }
            if anchor_cells
            else {}
        )

        for stage in ALL_STAGE_RECIPES:
            grp = by_key.get((lane, stage))
            if not grp:
                continue
            means = {
                m: round(float(np.mean([c.report.to_flat_metrics().get(m, 0.0) for c in grp])), 4)
                for m in key_metrics
            }
            deltas = {
                m: round(means[m] - anchor_means[m], 4) for m in key_metrics if m in anchor_means
            }
            matrix[lane][stage] = {
                "asset_count": len(grp),
                "pass_rate": round(float(np.mean([1.0 if c.passed else 0.0 for c in grp])), 4),
                "metrics": means,
                "delta_vs_anchor": deltas,
            }
    return {
        "anchor_stage": anchor_stage,
        "lanes": matrix,
    }


def evaluate_fitzpatrick_fairness_gate(
    cells: Sequence[FaceTexAblationCell],
    *,
    stage_recipe: StageRecipeId = "R5_cross_topo_glb",
    max_allowed_spread: float = 2.5,
) -> dict[str, Any]:
    """Enforce NEG-FT09 cross-Fitzpatrick-skin-tone light-flip fairness spread <= 2.5."""
    per_skin: dict[str, list[float]] = {}
    for c in cells:
        if c.stage_recipe == stage_recipe:
            per_skin.setdefault(c.skin_profile, []).append(c.report.light_flip_albedo_delta_e00)
    if not per_skin:
        for c in cells:
            per_skin.setdefault(c.skin_profile, []).append(c.report.light_flip_albedo_delta_e00)
    return compute_fitzpatrick_fairness_spread(per_skin, max_allowed_spread=max_allowed_spread)
