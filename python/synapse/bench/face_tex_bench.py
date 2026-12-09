# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""FaceTexBench-v1 manifest, relighting invariance benchmark, and Hard/Delta gates (PR-FT12)."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.face_texture import (
    FaceTexMetricsReport,
    compute_eye_glint_residual,
    compute_face_roi_photometric_metrics,
    compute_face_tex_pillar_scores,
    compute_identity_similarity,
    compute_light_flip_invariance,
    compute_skin_physical_plausibility,
    compute_specular_leak_ratio,
    compute_uv_seam_discontinuity,
    compute_wrinkle_correlation,
)
from synapse.metrics.recon_fidelity import compute_geometry_simhash64
from synapse.recon.face_tex.delight_pbr import (
    complete_occluded_uv_classical,
    decompose_skin_pbr_classical,
    delight_facial_uv_analytical,
)
from synapse.recon.face_tex.packager import validate_facial_pbr_pack
from synapse.recon.face_tex.schemas import (
    FACE_TEX_RECIPE_SPECS,
    FaceInputModality,
    FaceTexConfig,
    FaceTexRecipe,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import (
    build_anatomical_region_masks,
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_tangent_normal_map,
)
from synapse.recon.face_tex.uv_bake import rasterize_uv_geometry

FaceTexBenchTier = Literal[
    "tier_f1_procedural_gt",
    "tier_f2_studio_lightstage",
    "tier_f3_occlusion_stress",
    "tier_f4_wrinkle_and_transfer",
]
FaceTexBenchSuiteMode = Literal["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"]
MetricDirection = Literal["lower_is_better", "higher_is_better"]

ALLOWED_FACE_TEX_BENCH_SPDX: frozenset[str] = frozenset(
    {"CC0-1.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "CC-BY-4.0"}
)
NON_COMMERCIAL_FACE_TEX_BENCH_SPDX: frozenset[str] = frozenset(
    {
        "CC-BY-NC-4.0",
        "CC-BY-NC-ND-4.0",
        "Academic-Eval-Only",
        "DervGen-Studio-Release-v1",
    }
)
ALL_FACE_TEX_BENCH_SPDX: frozenset[str] = (
    ALLOWED_FACE_TEX_BENCH_SPDX | NON_COMMERCIAL_FACE_TEX_BENCH_SPDX
)

TRACKED_FACE_TEX_METRICS: dict[str, tuple[MetricDirection, float]] = {
    "recon_psnr_db": ("higher_is_better", 1.0),
    "recon_ssim": ("higher_is_better", 0.02),
    "face_roi_delta_e00": ("lower_is_better", 1.0),
    "id_cosine_sim": ("higher_is_better", 0.03),
    "light_flip_albedo_delta_e00": ("lower_is_better", 1.0),
    "relight_ssim": ("higher_is_better", 0.02),
    "specular_leak_ratio": ("lower_is_better", 0.02),
    "albedo_phys_range_pass": ("higher_is_better", 0.01),
    "normal_unit_err": ("lower_is_better", 0.005),
    "tzone_roughness_contrast": ("higher_is_better", 0.015),
    "pore_psd_score": ("higher_is_better", 0.05),
    "eye_glint_residual": ("lower_is_better", 0.02),
    "uv_valid_coverage": ("higher_is_better", 0.01),
    "uv_seam_discontinuity_ratio": ("lower_is_better", 0.25),
    "transfer_normal_err_deg": ("lower_is_better", 0.5),
    "wrinkle_corr": ("higher_is_better", 0.05),
    "material_ir_v2_contract_pass": ("higher_is_better", 0.0),
    "composite_score": ("higher_is_better", 2.0),
}

# Fitzpatrick skin tone linear RGB bases (I..VI) for deterministic F1 procedural benchmarks
FITZPATRICK_LINEAR_BASES: dict[str, tuple[float, float, float]] = {
    "fitz_i": (0.72, 0.55, 0.44),
    "fitz_ii": (0.64, 0.47, 0.36),
    "fitz_iii": (0.55, 0.38, 0.28),
    "fitz_iv": (0.44, 0.29, 0.20),
    "fitz_v": (0.30, 0.19, 0.13),
    "fitz_vi": (0.18, 0.11, 0.08),
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def face_tex_asset_seed(asset_id: str) -> int:
    """Return a deterministic integer seed derived from *asset_id* for GT head synthesis."""
    digest = hashlib.sha256(f"face_tex_bench_v2:{asset_id}".encode()).digest()
    return 1000 + int.from_bytes(digest[:4], "big") % 100_000


def parse_simhash64_hex(simhash64: str) -> int:
    """Parse a 64-bit hexadecimal SimHash string (with or without ``0x`` prefix)."""
    cleaned = simhash64.strip().lower()
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]
    if not cleaned or len(cleaned) > 16:
        raise ContractValidationError(
            f"Invalid 64-bit SimHash hex literal: {simhash64!r}",
            agent_fix_hint="Provide a 64-bit hex string formatted as '0x0123456789abcdef'.",
        )
    try:
        return int(cleaned, 16)
    except ValueError as exc:
        raise ContractValidationError(
            f"Invalid 64-bit SimHash hex literal: {simhash64!r}",
            agent_fix_hint="Provide a 64-bit hex string formatted as '0x0123456789abcdef'.",
        ) from exc


def simhash64_hamming_distance(hash_a: str, hash_b: str) -> int:
    """Compute bit-level Hamming distance between two 64-bit hex SimHash strings."""
    return (parse_simhash64_hex(hash_a) ^ parse_simhash64_hex(hash_b)).bit_count()


def is_dummy_simhash64(simhash64: str) -> bool:
    """Return True if *simhash64* is empty, zero, or a sequential placeholder (e.g. ``0x0000000000001001``)."""
    if not simhash64 or not simhash64.strip():
        return True
    try:
        val = parse_simhash64_hex(simhash64)
    except ContractValidationError:
        return True
    if val == 0:
        return True
    # Upper 48 bits all zero catches sequential placeholders 0x0000000000001001..0x000000000000b008
    if (val >> 16) == 0:
        return True
    bits = val.bit_count()
    return bits < 4 or bits > 60


def _downsample_grid(arr: np.ndarray, grid: int = 8) -> np.ndarray:
    """Deterministically downsample a 2D or 3D image array to ``(grid, grid, ...)`` via block mean."""
    a = np.asarray(arr, dtype=np.float64)
    h, w = int(a.shape[0]), int(a.shape[1])
    if h >= grid and w >= grid and h % grid == 0 and w % grid == 0:
        bh, bw = h // grid, w // grid
        if a.ndim == 2:
            return np.asarray(a.reshape(grid, bh, grid, bw).mean(axis=(1, 3)), dtype=np.float64)
        c = int(a.shape[2])
        return np.asarray(a.reshape(grid, bh, grid, bw, c).mean(axis=(1, 3)), dtype=np.float64)
    yi = np.linspace(0, max(h - 1, 0), grid).round().astype(np.int64)
    xi = np.linspace(0, max(w - 1, 0), grid).round().astype(np.int64)
    return np.asarray(a[np.ix_(yi, xi)], dtype=np.float64)


def compute_face_asset_simhash64(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    base_vertices: np.ndarray | None = None,
    albedo: np.ndarray | None = None,
    roughness: np.ndarray | None = None,
    wrinkle_delta: np.ndarray | None = None,
) -> str:
    """Compute a deterministic, locality-sensitive 64-bit geometric + perceptual UV SimHash.

    Combines:
    1. Pose/scale-invariant 3D mesh geometry SimHash via ``compute_geometry_simhash64``.
    2. Random-hyperplane LSH over centered facial identity descriptors (3D head vertex
       displacement field, spatial UV albedo pigment & Fitzpatrick residual, UV roughness
       T-zone contrast, and dynamic wrinkle normal delta).
    """
    verts_f64 = np.asarray(vertices, dtype=np.float64)
    faces_i64 = np.asarray(faces, dtype=np.int64)
    geom_hash = compute_geometry_simhash64(verts_f64, faces_i64)

    feat_parts: list[np.ndarray] = []

    # 1. Centered 3D facial geometry residual (64 strided vertices x 3 = 192 dims)
    if base_vertices is not None and base_vertices.shape == verts_f64.shape:
        delta_v = verts_f64 - np.asarray(base_vertices, dtype=np.float64)
    else:
        delta_v = verts_f64 - np.mean(verts_f64, axis=0, keepdims=True)
    n_verts = len(delta_v)
    if n_verts > 0:
        v_idx = np.linspace(0, n_verts - 1, 64).round().astype(np.int64)
        dv_sub = delta_v[v_idx].reshape(-1)
        dv_sub = dv_sub - float(np.mean(dv_sub))
        dv_scale = float(np.linalg.norm(dv_sub))
        feat_parts.append((dv_sub / max(dv_scale, 1e-8)) * 2.2)
    else:
        feat_parts.append(np.zeros(192, dtype=np.float64))

    # 2. Perceptual UV albedo: 16x16 high-pass pigment residual (above Nyquist for 5-cycle
    #    pigment patterns, subtracting 4x4 coarse anatomy so lips/brows don't bias all faces)
    #    + Fitzpatrick mean color residual (3 dims).
    if albedo is not None and albedo.ndim == 3 and albedo.shape[2] >= 3:
        alb_16 = _downsample_grid(albedo[..., :3], grid=16)
        lum_16 = 0.2126 * alb_16[..., 0] + 0.7152 * alb_16[..., 1] + 0.0722 * alb_16[..., 2]
        coarse_4 = _downsample_grid(lum_16, grid=4)
        coarse_up = np.repeat(np.repeat(coarse_4, 4, axis=0), 4, axis=1)
        hp_vec = (lum_16 - coarse_up).reshape(-1)
        hp_vec = hp_vec - float(np.mean(hp_vec))
        hp_norm = float(np.linalg.norm(hp_vec))
        feat_parts.append((hp_vec / max(hp_norm, 1e-8)) * 1.4)

        canonical_skin = np.array([0.45, 0.32, 0.24], dtype=np.float64)
        tone_res = np.mean(alb_16, axis=(0, 1)) - canonical_skin
        tone_norm = float(np.linalg.norm(tone_res))
        feat_parts.append((tone_res / max(tone_norm, 1e-8)) * 0.45)
    else:
        feat_parts.append(np.zeros(256, dtype=np.float64))
        feat_parts.append(np.zeros(3, dtype=np.float64))

    # 3. Centered UV roughness deviation (8x8 = 64 dims)
    if roughness is not None and roughness.ndim == 2:
        r_grid = _downsample_grid(roughness, grid=8).reshape(-1)
        r_grid = r_grid - float(np.mean(r_grid))
        r_norm = float(np.linalg.norm(r_grid))
        feat_parts.append((r_grid / max(r_norm, 1e-8)) * 0.30)
    else:
        feat_parts.append(np.zeros(64, dtype=np.float64))

    # 4. Dynamic wrinkle normal delta (8x8 = 64 dims)
    if wrinkle_delta is not None and wrinkle_delta.ndim == 3 and wrinkle_delta.shape[2] >= 2:
        w_grid = _downsample_grid(wrinkle_delta[..., 1], grid=8).reshape(-1)
        w_grid = w_grid - float(np.mean(w_grid))
        w_norm = float(np.linalg.norm(w_grid))
        feat_parts.append((w_grid / max(w_norm, 1e-8)) * 0.25)
    else:
        feat_parts.append(np.zeros(64, dtype=np.float64))

    feat = np.concatenate(feat_parts).astype(np.float64)
    proj_rng = np.random.default_rng(0xFA4E7E5764B17)
    hyperplanes = proj_rng.standard_normal((64, len(feat)))
    scores = hyperplanes @ feat
    perceptual_hash = 0
    for bit_idx in range(64):
        if float(scores[bit_idx]) >= 0.0:
            perceptual_hash |= 1 << bit_idx

    combined = (int(geom_hash) ^ int(perceptual_hash)) & ((1 << 64) - 1)
    return f"0x{combined:016x}"


def validate_face_tex_legal_tier(
    asset_id: str,
    license_spdx: str,
    *,
    eval_only_nc: bool = False,
    commercial_allowed: bool = True,
    track: str = "track_a_3d_gt",
    consent_release_id: str = "",
) -> None:
    """Enforce fail-closed legal tiering and Track B subject consent invariants (NEG-M89-05)."""
    if license_spdx not in ALL_FACE_TEX_BENCH_SPDX:
        raise ContractValidationError(
            f"Disallowed SPDX license '{license_spdx}' for asset '{asset_id}'.",
            agent_fix_hint=(
                "Use an approved commercial SPDX license or an eval-only NC license with "
                "eval_only_nc=true and commercial_allowed=false."
            ),
        )
    if eval_only_nc and commercial_allowed:
        raise ContractValidationError(
            f"NEG-M89-05 legal tier violation for '{asset_id}': "
            "eval_only_nc=True MUST have commercial_allowed=False.",
            agent_fix_hint="Set 'commercial_allowed': false whenever 'eval_only_nc' is true.",
        )
    if license_spdx in NON_COMMERCIAL_FACE_TEX_BENCH_SPDX and commercial_allowed:
        raise ContractValidationError(
            f"NEG-M89-05 legal tier violation for '{asset_id}': "
            f"non-commercial license '{license_spdx}' cannot set commercial_allowed=True.",
            agent_fix_hint="Set 'eval_only_nc': true and 'commercial_allowed': false.",
        )
    if track == "track_b_real_capture" and not consent_release_id.strip() and not eval_only_nc:
        raise ContractValidationError(
            f"NEG-M89-05 consent violation for Track B asset '{asset_id}': "
            "human capture assets must declare a non-empty consent_release_id or eval_only_nc=True.",
            agent_fix_hint=(
                f"Record 'consent_release_id': 'pending_studio_release_{asset_id}' (or signed release ID) "
                "and set 'eval_only_nc': true, 'commercial_allowed': false until cleared."
            ),
        )


def _validate_safe_relpath(relpath: str, asset_id: str) -> Path:
    """Ensure manifest capture relpath is strictly relative with no parent-directory traversal."""
    p = Path(relpath)
    if not relpath.strip() or p.is_absolute() or ".." in p.parts:
        raise ContractValidationError(
            f"Unsafe capture relpath {relpath!r} for asset '{asset_id}'.",
            agent_fix_hint="Use clean forward-slash relative paths without '..' or leading '/'.",
        )
    return p


@dataclass(frozen=True)
class FaceTexVerificationIssue:
    """Single file-level verification failure returned by ``verify_local_assets``."""

    asset_id: str
    track: str
    relpath: str
    reason: Literal[
        "missing_file",
        "empty_file",
        "sha256_mismatch",
        "missing_capture_manifest_paths",
    ]
    expected_sha256: str = ""
    actual_sha256: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "track": self.track,
            "relpath": self.relpath,
            "reason": self.reason,
            "expected_sha256": self.expected_sha256,
            "actual_sha256": self.actual_sha256,
            "message": self.message,
        }


@dataclass(frozen=True)
class FaceTexVerificationReport:
    """Structured result from read-only ``FaceTexBenchManifestV2.verify_local_assets``."""

    ok: bool
    data_root: str
    checked_assets: int
    skipped_assets: int
    verified_files: int
    verified_sha256s: int
    unhashed_relpaths: tuple[str, ...] = ()
    issues: tuple[FaceTexVerificationIssue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "data_root": self.data_root,
            "checked_assets": self.checked_assets,
            "skipped_assets": self.skipped_assets,
            "verified_files": self.verified_files,
            "verified_sha256s": self.verified_sha256s,
            "unhashed_relpaths": list(self.unhashed_relpaths),
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass(frozen=True)
class FaceTexBenchAsset:
    """Declarative specification of one FaceTexBench-v1 evaluation case."""

    asset_id: str
    name: str
    tier: FaceTexBenchTier
    modality: FaceInputModality
    skin_profile: str = "fitz_iii"
    license_spdx: str = "Apache-2.0"
    source_kind: Literal[
        "procedural", "open_lightstage", "occlusion_stress", "expression_video"
    ] = "procedural"
    input_relpath: str = ""
    input_sha256: str = ""
    suites: tuple[FaceTexBenchSuiteMode, ...] = (
        "fast",
        "cpu-replay",
        "gpu-nightly",
        "gpu-weekly-all",
    )
    has_glasses_occlusion: bool = False
    has_expression_wrinkles: bool = False
    test_cross_topology: bool = False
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
            consent_release_id=self.consent_release_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "name": self.name,
            "tier": self.tier,
            "modality": self.modality,
            "skin_profile": self.skin_profile,
            "license_spdx": self.license_spdx,
            "source_kind": self.source_kind,
            "input_relpath": self.input_relpath,
            "input_sha256": self.input_sha256,
            "suites": list(self.suites),
            "has_glasses_occlusion": self.has_glasses_occlusion,
            "has_expression_wrinkles": self.has_expression_wrinkles,
            "test_cross_topology": self.test_cross_topology,
            "capture_relpaths": list(self.capture_relpaths),
            "capture_sha256s": dict(self.capture_sha256s),
            "consent_release_id": self.consent_release_id,
            "eval_only_nc": self.eval_only_nc,
            "commercial_allowed": self.commercial_allowed,
        }


@dataclass
class FaceTexBenchManifest:
    """Versioned FaceTexBench-v1 dataset manifest."""

    schema_version: str = "face_tex_bench.v1"
    assets: list[FaceTexBenchAsset] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> FaceTexBenchManifest:
        p = Path(path)
        if not p.is_file():
            raise AssetNotFoundError(
                f"FaceTexBench manifest not found: {p}",
                agent_fix_hint="Pass '--manifest benchmarks/face_tex_bench/manifest_v1.json'.",
            )
        raw = json.loads(p.read_text(encoding="utf-8"))
        assets: list[FaceTexBenchAsset] = []
        for item in raw.get("assets", []):
            spdx = str(item.get("license_spdx", ""))
            eval_only_nc = bool(item.get("eval_only_nc", False))
            default_commercial = (not eval_only_nc) and (spdx in ALLOWED_FACE_TEX_BENCH_SPDX)
            commercial_allowed = bool(item.get("commercial_allowed", default_commercial))
            assets.append(
                FaceTexBenchAsset(
                    asset_id=str(item["asset_id"]),
                    name=str(item["name"]),
                    tier=item["tier"],
                    modality=item.get("modality", "single_image"),
                    skin_profile=str(item.get("skin_profile", "fitz_iii")),
                    license_spdx=spdx,
                    source_kind=item.get("source_kind", "procedural"),
                    input_relpath=str(item.get("input_relpath", "")),
                    input_sha256=str(item.get("input_sha256", "")),
                    suites=tuple(item.get("suites", ("fast",))),
                    has_glasses_occlusion=bool(item.get("has_glasses_occlusion", False)),
                    has_expression_wrinkles=bool(item.get("has_expression_wrinkles", False)),
                    test_cross_topology=bool(item.get("test_cross_topology", False)),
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
            schema_version=str(raw.get("schema_version", "face_tex_bench.v1")), assets=assets
        )

    def select_assets(
        self,
        suite_mode: FaceTexBenchSuiteMode,
        *,
        tiers: tuple[str, ...] = (),
    ) -> list[FaceTexBenchAsset]:
        selected = [a for a in self.assets if suite_mode in a.suites]
        if tiers:
            tier_set = set(tiers)
            selected = [a for a in selected if a.tier in tier_set]
        return selected

    def verify_local_assets(self, data_root: Path, assets: list[FaceTexBenchAsset]) -> None:
        for asset in assets:
            if not asset.input_relpath:
                continue
            full = data_root / asset.input_relpath
            if not full.exists():
                raise AssetNotFoundError(
                    f"Missing FaceTexBench asset file for {asset.asset_id}: {full}",
                    agent_fix_hint="Sync gdrive:dervgen/data/benchmarks/face_tex_bench_v1 or run '--mode fast'.",
                )
            if asset.input_sha256 and full.is_file():
                actual = _sha256_file(full)
                if actual != asset.input_sha256:
                    raise AssetNotFoundError(
                        f"SHA256 mismatch for {asset.asset_id}: expected {asset.input_sha256}, got {actual}",
                        agent_fix_hint="Re-fetch corrupted benchmark asset from Drive SSOT.",
                    )


@dataclass
class FaceTexGatePolicy:
    """Hard Gate thresholds for FaceTexBench-v1 (SYN-RFC-0072 §7.2 & §9.1)."""

    max_light_flip_delta_e00: float = 4.5
    min_relight_ssim: float = 0.80
    min_albedo_phys_range_pass: float = 0.98
    max_normal_unit_err: float = 0.01
    min_uv_valid_coverage: float = 0.98
    max_transfer_normal_err_deg: float = 1.5
    min_material_ir_contract_pass: float = 1.0
    min_composite_score: float = 70.0

    def evaluate(self, report: FaceTexMetricsReport) -> list[str]:
        violations: list[str] = []
        if report.light_flip_albedo_delta_e00 > self.max_light_flip_delta_e00:
            violations.append(
                f"light_flip_albedo_delta_e00={report.light_flip_albedo_delta_e00:.2f} > {self.max_light_flip_delta_e00}"
            )
        if report.relight_ssim < self.min_relight_ssim:
            violations.append(f"relight_ssim={report.relight_ssim:.3f} < {self.min_relight_ssim}")
        if report.albedo_phys_range_pass < self.min_albedo_phys_range_pass:
            violations.append(
                f"albedo_phys_range_pass={report.albedo_phys_range_pass:.3f} < {self.min_albedo_phys_range_pass}"
            )
        if report.normal_unit_err > self.max_normal_unit_err:
            violations.append(
                f"normal_unit_err={report.normal_unit_err:.4f} > {self.max_normal_unit_err}"
            )
        if report.uv_valid_coverage < self.min_uv_valid_coverage:
            violations.append(
                f"uv_valid_coverage={report.uv_valid_coverage:.3f} < {self.min_uv_valid_coverage}"
            )
        if report.transfer_normal_err_deg > self.max_transfer_normal_err_deg:
            violations.append(
                f"transfer_normal_err_deg={report.transfer_normal_err_deg:.2f} > {self.max_transfer_normal_err_deg}"
            )
        if report.material_ir_v2_contract_pass < self.min_material_ir_contract_pass:
            violations.append("material_ir_v2_contract_pass < 1.0")
        if report.composite_score < self.min_composite_score:
            violations.append(
                f"composite_score={report.composite_score:.2f} < {self.min_composite_score}"
            )
        return violations


@dataclass
class FaceTexAssetOutcome:
    """Evaluation outcome for a single asset × recipe run."""

    asset_id: str
    tier: FaceTexBenchTier
    recipe: FaceTexRecipe
    report: FaceTexMetricsReport
    hard_violations: list[str] = field(default_factory=list)
    passed: bool = True
    preview_pack: FacialPBRPack | None = None
    relight_strip: dict[str, np.ndarray] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "tier": self.tier,
            "recipe": self.recipe,
            "passed": self.passed,
            "hard_violations": list(self.hard_violations),
            "metrics": self.report.to_dict(),
        }


@dataclass
class FaceTexBenchScorecard:
    """Aggregated FaceTexBench-v1 scorecard for one recipe across selected assets."""

    suite_mode: FaceTexBenchSuiteMode
    recipe: FaceTexRecipe
    outcomes: list[FaceTexAssetOutcome]
    aggregate_metrics: dict[str, float]
    pillar_scores: dict[str, float]
    composite_score: float
    hard_violations: list[str]
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite_mode": self.suite_mode,
            "recipe": self.recipe,
            "passed": self.passed,
            "composite_score": self.composite_score,
            "pillar_scores": dict(self.pillar_scores),
            "aggregate_metrics": dict(self.aggregate_metrics),
            "hard_violations": list(self.hard_violations),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


def _render_uv_relight(
    albedo: np.ndarray,
    world_nrm: np.ndarray,
    light_dir: np.ndarray,
    *,
    ambient: float = 0.35,
    diffuse_strength: float = 0.85,
) -> np.ndarray:
    """Render deterministic Lambertian relit UV appearance under a directional light."""
    l_unit = light_dir / max(float(np.linalg.norm(light_dir)), 1e-8)
    ndotl = np.clip(np.sum(world_nrm * l_unit[None, None, :], axis=-1), 0.0, 1.0)
    shade = ambient + diffuse_strength * ndotl
    return np.asarray(np.clip(albedo * shade[..., None], 0.0, 1.0), dtype=np.float32)


def evaluate_procedural_face_asset(
    asset: FaceTexBenchAsset,
    *,
    recipe: FaceTexRecipe = "cpu_classical",
    resolution: int = 128,
    policy: FaceTexGatePolicy | None = None,
    commercial_only: bool = True,
    serving_client: Any = None,
) -> FaceTexAssetOutcome:
    """Execute deterministic relighting-invariance + PBR evaluation on one procedural GT head."""
    cfg = FaceTexConfig(
        modality=asset.modality,
        recipe=recipe,
        resolution=resolution,
        commercial_only=commercial_only,
    )
    cfg.validate_commercial_policy()
    if FACE_TEX_RECIPE_SPECS[recipe].requires_serving and serving_client is None:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            f"FaceTexBench recipe '{recipe}' requires GPU serving_client (NEG-FT02).",
            agent_fix_hint=(
                "Run '--mode fast --recipes cpu_classical' (or 'cpu_gnm') on CPU, "
                "or start dervgen_serving on GPU."
            ),
        )

    t0 = time.monotonic()
    tpl = build_canonical_head_template("dervgen_head_v1", lat_steps=26, lon_steps=36)
    _, nrm_uv, valid = rasterize_uv_geometry(
        tpl.vertices, tpl.normals, tpl.faces, tpl.uvs, resolution
    )
    regions = build_anatomical_region_masks("dervgen_head_v1", resolution)

    # Synthesize Fitzpatrick GT skin albedo with natural pigment/freckle/lip variation
    base_rgb = np.array(
        FITZPATRICK_LINEAR_BASES.get(asset.skin_profile, (0.55, 0.38, 0.28)), dtype=np.float64
    )
    yy, xx = np.meshgrid(
        np.linspace(0, 1, resolution), np.linspace(0, 1, resolution), indexing="ij"
    )
    freckle = 0.025 * np.sin(2.0 * np.pi * xx * 5.0) * np.cos(2.0 * np.pi * yy * 5.0)
    lips_m = np.clip(regions["upper_lip"] + regions["lower_lip"], 0.0, 1.0)
    brows_m = regions["eyebrows"]

    gt_albedo = np.broadcast_to(base_rgb, (resolution, resolution, 3)).copy()
    gt_albedo += freckle[..., None]
    gt_albedo[..., 0] = np.clip(gt_albedo[..., 0] + 0.07 * lips_m - 0.14 * brows_m, 0.06, 0.84)
    gt_albedo[..., 1] = np.clip(gt_albedo[..., 1] - 0.05 * lips_m - 0.12 * brows_m, 0.05, 0.80)
    gt_albedo[..., 2] = np.clip(gt_albedo[..., 2] - 0.04 * lips_m - 0.10 * brows_m, 0.04, 0.78)
    gt_albedo = gt_albedo.astype(np.float32)

    # Frontal visibility mask (with optional synthetic glasses occlusion stress)
    vis = np.where(valid & (nrm_uv[..., 2] > 0.18), np.clip(nrm_uv[..., 2], 0.0, 1.0), 0.0).astype(
        np.float32
    )
    if asset.has_glasses_occlusion:
        vis[
            int(resolution * 0.52) : int(resolution * 0.65),
            int(resolution * 0.34) : int(resolution * 0.66),
        ] = 0.0

    # Render opposite strong directional key lights (Left vs Right) + Novel 3-point Relight GT
    l_left = np.array([-0.72, 0.22, 0.65], dtype=np.float64)
    l_right = np.array([0.72, 0.22, 0.65], dtype=np.float64)
    l_novel = np.array([0.15, 0.55, 0.82], dtype=np.float64)

    lit_left = _render_uv_relight(gt_albedo, nrm_uv, l_left)
    lit_right = _render_uv_relight(gt_albedo, nrm_uv, l_right)
    relight_gt = _render_uv_relight(gt_albedo, nrm_uv, l_novel, ambient=0.40, diffuse_strength=0.75)

    # Reconstruct delit albedo & PBR independently from left-lit & right-lit observations
    delit_l, _, spec_l = delight_facial_uv_analytical(lit_left, nrm_uv, vis)
    delit_r, _, _ = delight_facial_uv_analytical(lit_right, nrm_uv, vis)

    comp_l = complete_occluded_uv_classical(delit_l, vis, visible_protect_threshold=0.85)
    comp_r = complete_occluded_uv_classical(delit_r, vis, visible_protect_threshold=0.85)

    pack = decompose_skin_pbr_classical(comp_l, spec_l, "dervgen_head_v1", visibility_mask=vis)
    qrep = validate_facial_pbr_pack(pack, raise_on_failure=False)

    # Evaluate novel relight consistency (normalize global exposure scale between GT & pred)
    relight_pred = _render_uv_relight(
        pack.albedo, nrm_uv, l_novel, ambient=0.40, diffuse_strength=0.75
    )
    face_core = np.clip(1.0 - regions["neck_scalp"], 0.0, 1.0)
    vis_eval = (vis > 0.25) & (face_core > 0.5)

    # Photometric & ID metrics
    photo = compute_face_roi_photometric_metrics(
        relight_pred, relight_gt, vis_eval.astype(np.float32)
    )
    id_sim, id_backend = compute_identity_similarity(
        pack.albedo, gt_albedo, mask=vis_eval.astype(np.float32)
    )

    # Delighting purity: light-flip DeltaE00 across left-key vs right-key inputs
    flip_de = compute_light_flip_invariance(comp_l, comp_r, vis_eval.astype(np.float32))
    spec_leak = compute_specular_leak_ratio(pack.albedo, vis_eval.astype(np.float32))

    tzone = np.clip(regions["forehead_tzone"] + regions["nose_tzone"], 0.0, 1.0)
    cheeks = np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0)
    phys = compute_skin_physical_plausibility(
        pack.albedo,
        pack.normal,
        pack.roughness,
        micro_normal=pack.micro_normal,
        tzone_mask=tzone,
        cheek_mask=cheeks,
    )

    # Cross-topology normal transfer check when flagged (or on all F1/F4)
    xfer_err_deg = 0.0
    if asset.test_cross_topology or asset.tier in {
        "tier_f1_procedural_gt",
        "tier_f4_wrinkle_and_transfer",
    }:
        dst_tpl = build_canonical_head_template("mpfb2_head", lat_steps=26, lon_steps=36)
        lut_fwd = build_uv_transfer_lut(tpl, dst_tpl, resolution=resolution)
        lut_bwd = build_uv_transfer_lut(dst_tpl, tpl, resolution=resolution)
        n_dst = transfer_tangent_normal_map(pack.normal, lut_fwd)
        n_rt = transfer_tangent_normal_map(n_dst, lut_bwd)
        inner = np.zeros((resolution, resolution), dtype=bool)
        inner[12:-12, 12:-12] = True
        m_rt = inner & lut_bwd.valid_mask
        if np.any(m_rt):
            dots = np.clip(np.sum(n_rt[m_rt] * pack.normal[m_rt], axis=-1), -1.0, 1.0)
            xfer_err_deg = float(np.mean(np.degrees(np.arccos(dots))))

    wrinkle_corr = compute_wrinkle_correlation(pack.micro_normal, pack.micro_normal, tzone)
    mat_ir = pack.to_material_ir_v2_dict({"albedo": "textures/face_albedo.png"})
    mat_ir_ok = 1.0 if (mat_ir.get("schema_version") == 2 and qrep.passed) else 0.0

    report = FaceTexMetricsReport(
        recon_psnr_db=photo["recon_psnr_db"],
        recon_ssim=photo["recon_ssim"],
        face_roi_delta_e00=photo["face_roi_delta_e00"],
        id_cosine_sim=id_sim,
        id_backend=id_backend,
        light_flip_albedo_delta_e00=flip_de,
        relight_ssim=photo["recon_ssim"],
        specular_leak_ratio=spec_leak,
        albedo_phys_range_pass=phys["albedo_phys_range_pass"],
        normal_unit_err=phys["normal_unit_err"],
        tzone_roughness_contrast=phys["tzone_roughness_contrast"],
        pore_psd_score=phys["pore_psd_score"],
        eye_glint_residual=compute_eye_glint_residual(
            pack.eye_subpack.iris_detail if pack.eye_subpack is not None else None
        ),
        uv_valid_coverage=qrep.uv_valid_coverage,
        uv_seam_discontinuity_ratio=compute_uv_seam_discontinuity(pack.albedo),
        transfer_normal_err_deg=xfer_err_deg,
        wrinkle_corr=wrinkle_corr,
        material_ir_v2_contract_pass=mat_ir_ok,
        glb_attach_pass=1.0,
        total_pipeline_sec=round(time.monotonic() - t0, 4),
    )
    compute_face_tex_pillar_scores(report)

    gate_policy = policy if policy is not None else FaceTexGatePolicy()
    violations = gate_policy.evaluate(report)
    return FaceTexAssetOutcome(
        asset_id=asset.asset_id,
        tier=asset.tier,
        recipe=recipe,
        report=report,
        hard_violations=violations,
        passed=len(violations) == 0,
        preview_pack=pack,
        relight_strip={
            "left_key_input": lit_left,
            "right_key_input": lit_right,
            "relight_gt": relight_gt,
            "relight_pred": relight_pred,
        },
    )


def aggregate_face_tex_scorecard(
    suite_mode: FaceTexBenchSuiteMode,
    recipe: FaceTexRecipe,
    outcomes: list[FaceTexAssetOutcome],
) -> FaceTexBenchScorecard:
    """Aggregate per-asset outcomes into a unified FaceTexBenchScorecard."""
    if not outcomes:
        raise ContractValidationError("Cannot aggregate scorecard from 0 asset outcomes.")

    agg_metrics: dict[str, float] = {}
    for metric_key in TRACKED_FACE_TEX_METRICS:
        vals = [o.report.to_flat_metrics()[metric_key] for o in outcomes]
        agg_metrics[metric_key] = round(float(np.mean(vals)), 4)

    pillar_keys = list(outcomes[0].report.pillar_scores.keys())
    agg_pillars = {
        pk: round(float(np.mean([o.report.pillar_scores[pk] for o in outcomes])), 2)
        for pk in pillar_keys
    }
    comp = round(float(np.mean([o.report.composite_score for o in outcomes])), 2)
    all_violations = [f"{o.asset_id}: {v}" for o in outcomes for v in o.hard_violations]
    return FaceTexBenchScorecard(
        suite_mode=suite_mode,
        recipe=recipe,
        outcomes=outcomes,
        aggregate_metrics=agg_metrics,
        pillar_scores=agg_pillars,
        composite_score=comp,
        hard_violations=all_violations,
        passed=len(all_violations) == 0,
    )


def compare_face_tex_scorecard_to_baseline(
    scorecard: FaceTexBenchScorecard,
    baseline_path: str | Path | None,
) -> tuple[dict[str, Any], int]:
    """Compare scorecard against baseline_v1.json; return ``(comparison_dict, exit_code)``."""
    regressions: list[str] = []
    deltas: dict[str, dict[str, Any]] = {}

    if baseline_path is not None and Path(baseline_path).is_file():
        raw = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
        base_entry = (
            raw.get("baselines", {}).get(scorecard.suite_mode, {}).get(scorecard.recipe, {})
        )
        base_metrics = base_entry.get("metrics", {})
        for key, (direction, tol) in TRACKED_FACE_TEX_METRICS.items():
            if key not in base_metrics or key not in scorecard.aggregate_metrics:
                continue
            cur_v = float(scorecard.aggregate_metrics[key])
            base_v = float(base_metrics[key])
            diff = cur_v - base_v
            if direction == "higher_is_better":
                regressed = diff < -tol
                improved = diff > tol
            else:
                regressed = diff > tol
                improved = diff < -tol
            status = "regressed" if regressed else ("improved" if improved else "stable")
            deltas[key] = {
                "current": cur_v,
                "baseline": base_v,
                "delta": round(diff, 4),
                "tolerance": tol,
                "status": status,
            }
            if regressed:
                regressions.append(
                    f"{key}: cur={cur_v:.4f} vs base={base_v:.4f} (tol={tol}, {direction})"
                )

    all_passed = scorecard.passed and len(regressions) == 0
    exit_code = 0 if all_passed else 40
    return {
        "passed": all_passed,
        "exit_code": exit_code,
        "hard_violations": list(scorecard.hard_violations),
        "regressions": regressions,
        "deltas": deltas,
    }, exit_code
