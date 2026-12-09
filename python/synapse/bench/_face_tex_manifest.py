"""FaceTexBench-v2 2D ablation engine (Model Lane x R0..R5), Track B Holdout-CV & NEG-FT09 (Phase E2)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from synapse.bench.face_tex_bench import (
    ALLOWED_FACE_TEX_BENCH_SPDX,
    FaceTexBenchSuiteMode,
    FaceTexVerificationIssue,
    FaceTexVerificationReport,
    _sha256_file,
    _validate_safe_relpath,
    is_dummy_simhash64,
    validate_face_tex_legal_tier,
)
from synapse.bench.face_tex_rig import (
    FaceCameraRigPreset,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.face_tex.packager import (
    transfer_facial_pbr_pack,
)
from synapse.recon.face_tex.schemas import (
    CanonicalUVSpace,
    FaceInputModality,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import (
    UVTransferLUT,
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_scalar_or_color_map,
)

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
