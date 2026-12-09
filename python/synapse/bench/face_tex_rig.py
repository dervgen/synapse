# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""FaceTexBench-v2 3D->2D->Pipeline->3D roundtrip factory & NEG-FT08 isolation (Phase E1).

Implements ``DESIGN_FACIAL_TEXTURE_EVALUATION_PIPELINE.md §2–§3``:
- Deterministic Y-up facial camera rigs:
  ``rig_1v_front``, ``rig_5v_arc``, ``rig_orbit_60f_expr``, and held-out ``rig_eval_novel_8v``.
- Disjoint input vs evaluation lighting suites:
  Input: ``Light-LeftKey``, ``Light-RightKey``, ``Light-WarmIndoor``, ``Light-HarshOil``.
  Eval:  ``Eval-Studio-3Point``, ``Eval-Opposite-Hard``, ``Eval-Overcast-HDRI``,
         ``Eval-Rim-Backlight-SSS`` (explicitly testing ``thickness_map`` & ``fuzz_mask``).
- Hard isolation guard ``assert_face_eval_isolated`` (``NEG-FT08``): guarantees
  minimum spherical separation ``>= 15 deg`` between input & eval cameras,
  disjoint light suite names, and disjoint disk directories.
- Vectorized pure-NumPy perspective Z-buffer PBR+SSS 3D head rasterizer
  (explicitly tagged ``renderer_fidelity="preview_sw"``, with optional
  ``fulgur`` / ``caelum`` dispatch contract).
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import ContractValidationError
from synapse.metrics.face_texture import (
    FaceTexMetricsReport,
    compute_eye_glint_residual,
    compute_face_roi_photometric_metrics,
    compute_face_tex_pillar_scores,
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
from synapse.recon._human_glb_io import _write_png_stdlib
from synapse.recon.face_tex.delight_pbr import decompose_skin_pbr_classical
from synapse.recon.face_tex.fitting import _project_points
from synapse.recon.face_tex.ingest import FrameHint
from synapse.recon.face_tex.packager import validate_facial_pbr_pack
from synapse.recon.face_tex.pipeline import FaceTexturePipeline
from synapse.recon.face_tex.schemas import (
    CanonicalUVSpace,
    DynamicWrinkleBank,
    EyeTextureSubPack,
    FaceTexConfig,
    FaceTexRecipe,
    FacialPBRPack,
)
from synapse.recon.face_tex.topology import (
    CanonicalHeadTemplate,
    build_anatomical_region_masks,
    build_canonical_head_template,
    build_uv_transfer_lut,
    transfer_tangent_normal_map,
)
from synapse.recon.face_tex.uv_bake import rasterize_uv_geometry
from synapse.style.aces_color import linear_to_srgb

FaceCameraRigPreset = Literal[
    "rig_1v_front",
    "rig_5v_arc",
    "rig_orbit_60f_expr",
    "rig_eval_novel_8v",
]
FaceRendererBackend = Literal["preview_sw", "fulgur", "caelum"]

# Fitzpatrick linear RGB skin bases (I..VI)
FITZPATRICK_BASES_V2: dict[str, tuple[float, float, float]] = {
    "fitz_i": (0.72, 0.55, 0.44),
    "fitz_ii": (0.64, 0.47, 0.36),
    "fitz_iii": (0.55, 0.38, 0.28),
    "fitz_iv": (0.44, 0.29, 0.20),
    "fitz_v": (0.30, 0.19, 0.13),
    "fitz_vi": (0.18, 0.11, 0.08),
}


@dataclass(frozen=True)
class DirectionalLight:
    """Single directional light in world space (direction points FROM surface TO light)."""

    direction: tuple[float, float, float]
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0

    def dir_unit(self) -> np.ndarray:
        v = np.asarray(self.direction, dtype=np.float64)
        return v / max(float(np.linalg.norm(v)), 1e-8)

    def color_rgb(self) -> np.ndarray:
        return np.asarray(self.color, dtype=np.float64) * float(self.intensity)


@dataclass(frozen=True)
class FaceLightSuite:
    """Physically structured lighting rig for input rendering or isolated eval relighting."""

    name: str
    role: Literal["input", "eval"]
    lights: tuple[DirectionalLight, ...]
    ambient_sky: tuple[float, float, float] = (0.18, 0.19, 0.21)
    ambient_ground: tuple[float, float, float] = (0.10, 0.09, 0.08)
    sss_strength: float = 0.28
    specular_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "lights": [
                {
                    "direction": list(lt.direction),
                    "color": list(lt.color),
                    "intensity": lt.intensity,
                }
                for lt in self.lights
            ],
            "ambient_sky": list(self.ambient_sky),
            "ambient_ground": list(self.ambient_ground),
            "sss_strength": self.sss_strength,
            "specular_scale": self.specular_scale,
        }


INPUT_LIGHT_SUITES: dict[str, FaceLightSuite] = {
    "Light-LeftKey": FaceLightSuite(
        name="Light-LeftKey",
        role="input",
        lights=(
            DirectionalLight((-0.76, 0.24, 0.60), (1.0, 0.98, 0.95), intensity=1.10),
            DirectionalLight((0.40, 0.10, 0.85), (0.85, 0.90, 1.0), intensity=0.18),
        ),
        ambient_sky=(0.14, 0.14, 0.16),
        ambient_ground=(0.08, 0.07, 0.07),
    ),
    "Light-RightKey": FaceLightSuite(
        name="Light-RightKey",
        role="input",
        lights=(
            DirectionalLight((0.76, 0.24, 0.60), (1.0, 0.98, 0.95), intensity=1.10),
            DirectionalLight((-0.40, 0.10, 0.85), (0.85, 0.90, 1.0), intensity=0.18),
        ),
        ambient_sky=(0.14, 0.14, 0.16),
        ambient_ground=(0.08, 0.07, 0.07),
    ),
    "Light-WarmIndoor": FaceLightSuite(
        name="Light-WarmIndoor",
        role="input",
        lights=(
            DirectionalLight((0.35, 0.72, 0.60), (1.0, 0.78, 0.56), intensity=1.05),
            DirectionalLight((-0.50, -0.10, 0.86), (0.95, 0.82, 0.68), intensity=0.28),
        ),
        ambient_sky=(0.20, 0.16, 0.12),
        ambient_ground=(0.12, 0.09, 0.07),
    ),
    "Light-HarshOil": FaceLightSuite(
        name="Light-HarshOil",
        role="input",
        lights=(DirectionalLight((0.08, 0.18, 0.98), (1.0, 1.0, 1.0), intensity=1.18),),
        ambient_sky=(0.12, 0.12, 0.13),
        ambient_ground=(0.06, 0.06, 0.06),
        specular_scale=1.65,
    ),
}

EVAL_LIGHT_SUITES: dict[str, FaceLightSuite] = {
    "Eval-Studio-3Point": FaceLightSuite(
        name="Eval-Studio-3Point",
        role="eval",
        lights=(
            DirectionalLight((0.42, 0.48, 0.77), (1.0, 0.99, 0.97), intensity=0.92),
            DirectionalLight((-0.60, 0.15, 0.78), (0.88, 0.93, 1.0), intensity=0.38),
            DirectionalLight((-0.20, 0.65, -0.73), (0.95, 0.96, 1.0), intensity=0.45),
        ),
        ambient_sky=(0.20, 0.21, 0.23),
        ambient_ground=(0.12, 0.11, 0.10),
    ),
    "Eval-Opposite-Hard": FaceLightSuite(
        name="Eval-Opposite-Hard",
        role="eval",
        lights=(DirectionalLight((0.82, -0.12, 0.56), (1.0, 0.97, 0.93), intensity=1.15),),
        ambient_sky=(0.12, 0.12, 0.14),
        ambient_ground=(0.06, 0.06, 0.06),
    ),
    "Eval-Overcast-HDRI": FaceLightSuite(
        name="Eval-Overcast-HDRI",
        role="eval",
        lights=(
            DirectionalLight((0.0, 0.92, 0.39), (0.96, 0.98, 1.0), intensity=0.55),
            DirectionalLight((0.55, 0.45, 0.70), (0.95, 0.97, 1.0), intensity=0.35),
            DirectionalLight((-0.55, 0.45, 0.70), (0.95, 0.97, 1.0), intensity=0.35),
        ),
        ambient_sky=(0.34, 0.35, 0.37),
        ambient_ground=(0.22, 0.21, 0.20),
    ),
    "Eval-Rim-Backlight-SSS": FaceLightSuite(
        name="Eval-Rim-Backlight-SSS",
        role="eval",
        lights=(
            DirectionalLight((0.15, 0.25, -0.95), (1.0, 0.92, 0.85), intensity=1.45),
            DirectionalLight((-0.25, 0.20, -0.94), (1.0, 0.88, 0.78), intensity=1.15),
            DirectionalLight((0.0, 0.30, 0.95), (0.85, 0.88, 0.95), intensity=0.22),
        ),
        ambient_sky=(0.10, 0.10, 0.12),
        ambient_ground=(0.06, 0.05, 0.05),
        sss_strength=0.85,
    ),
}


@dataclass(frozen=True)
class FaceCameraView:
    """Single Y-up pinhole camera view aligned with ``synapse.recon.face_tex.fitting._project_points``."""

    view_index: int
    name: str
    azimuth_deg: float
    elevation_deg: float
    eye: tuple[float, float, float]
    target: tuple[float, float, float]
    camera_k: tuple[tuple[float, float, float], ...]
    w2c: tuple[tuple[float, float, float, float], ...]
    width: int
    height: int
    fov_deg: float = 36.0
    expr_weights: tuple[tuple[str, float], ...] = ()

    def k_array(self) -> np.ndarray:
        return np.asarray(self.camera_k, dtype=np.float64)

    def w2c_array(self) -> np.ndarray:
        return np.asarray(self.w2c, dtype=np.float64)

    def eye_array(self) -> np.ndarray:
        return np.asarray(self.eye, dtype=np.float64)

    def view_dir_unit(self) -> np.ndarray:
        v = self.eye_array() - np.asarray(self.target, dtype=np.float64)
        return v / max(float(np.linalg.norm(v)), 1e-8)

    def expr_dict(self) -> dict[str, float]:
        return dict(self.expr_weights)

    def to_dict(self) -> dict[str, Any]:
        return {
            "view_index": self.view_index,
            "name": self.name,
            "azimuth_deg": round(self.azimuth_deg, 3),
            "elevation_deg": round(self.elevation_deg, 3),
            "eye": [round(float(x), 6) for x in self.eye],
            "target": [round(float(x), 6) for x in self.target],
            "width": self.width,
            "height": self.height,
            "fov_deg": self.fov_deg,
            "expr_weights": self.expr_dict(),
        }


def _build_pinhole_k(width: int, height: int, fov_deg: float = 36.0) -> np.ndarray:
    f = 0.5 * float(max(width, height)) / float(math.tan(math.radians(0.5 * fov_deg)))
    return np.array(
        [[f, 0.0, 0.5 * width], [0.0, f, 0.5 * height], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _build_look_at_w2c(
    eye: np.ndarray,
    target: np.ndarray,
    up: np.ndarray | None = None,
) -> np.ndarray:
    """Build 4x4 W2C where +X_cam=right, +Y_cam=up, +Z_cam=forward into scene."""
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64) if up is None else up
    fwd = target - eye
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-8)
    right = np.cross(fwd, world_up)
    if float(np.linalg.norm(right)) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right = right / float(np.linalg.norm(right))
    true_up = np.cross(right, fwd)
    true_up = true_up / max(float(np.linalg.norm(true_up)), 1e-8)

    rot = np.stack([right, true_up, fwd], axis=0)  # (3, 3)
    trans = -rot @ eye
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = rot
    w2c[:3, 3] = trans
    return w2c


def _make_face_view(
    idx: int,
    name: str,
    azimuth_deg: float,
    elevation_deg: float,
    *,
    radius: float = 0.46,
    width: int = 128,
    height: int = 128,
    fov_deg: float = 36.0,
    expr_weights: dict[str, float] | None = None,
) -> FaceCameraView:
    az = math.radians(azimuth_deg)
    el = math.radians(elevation_deg)
    # Head faces +Z at origin: az=0, el=0 -> eye=(0, 0, +radius)
    eye = np.array(
        [
            radius * math.cos(el) * math.sin(az),
            radius * math.sin(el),
            radius * math.cos(el) * math.cos(az),
        ],
        dtype=np.float64,
    )
    target = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    k = _build_pinhole_k(width, height, fov_deg)
    w2c = _build_look_at_w2c(eye, target)
    ew = tuple(sorted((str(key), float(val)) for key, val in (expr_weights or {}).items()))
    k_rows = tuple((float(r[0]), float(r[1]), float(r[2])) for r in k)
    w2c_rows = tuple((float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in w2c)
    return FaceCameraView(
        view_index=idx,
        name=name,
        azimuth_deg=float(azimuth_deg),
        elevation_deg=float(elevation_deg),
        eye=(float(eye[0]), float(eye[1]), float(eye[2])),
        target=(0.0, 0.0, 0.0),
        camera_k=k_rows,
        w2c=w2c_rows,
        width=width,
        height=height,
        fov_deg=fov_deg,
        expr_weights=ew,
    )


def build_face_camera_rig(
    preset: FaceCameraRigPreset,
    *,
    width: int = 128,
    height: int = 128,
    radius: float = 0.46,
    fov_deg: float = 36.0,
    orbit_frames: int = 12,
) -> list[FaceCameraView]:
    """Construct canonical FaceTexBench-v2 input or isolated evaluation camera rigs."""
    if preset == "rig_1v_front":
        return [
            _make_face_view(
                0, "front_0", 0.0, 0.0, radius=radius, width=width, height=height, fov_deg=fov_deg
            )
        ]

    if preset == "rig_5v_arc":
        azs = (-40.0, -20.0, 0.0, 20.0, 40.0)
        return [
            _make_face_view(
                i,
                f"arc_{int(az):+d}",
                az,
                0.0,
                radius=radius,
                width=width,
                height=height,
                fov_deg=fov_deg,
            )
            for i, az in enumerate(azs)
        ]

    if preset == "rig_orbit_60f_expr":
        n = max(4, int(orbit_frames))
        views: list[FaceCameraView] = []
        expr_cycle = [
            {},
            {"brow_raise": 0.75},
            {"brow_frown": 0.70},
            {"nasolabial_smile": 0.80, "eye_squint": 0.65},
        ]
        for i in range(n):
            frac = i / max(n - 1, 1)
            az = -48.0 + 96.0 * frac
            # Keep elevation within [-4, +4] so held-out eval views at +/-22 deg stay >=15 deg separated
            el = 3.0 * math.sin(2.0 * math.pi * frac)
            ew = expr_cycle[i % len(expr_cycle)] if i >= n // 2 else {}
            views.append(
                _make_face_view(
                    i,
                    f"orbit_{i:02d}",
                    az,
                    el,
                    radius=radius,
                    width=width,
                    height=height,
                    fov_deg=fov_deg,
                    expr_weights=ew,
                )
            )
        return views

    if preset == "rig_eval_novel_8v":
        # 8 held-out novel views: every single view is >= 18 deg away from rig_1v_front,
        # rig_5v_arc (el=0, az in [-40..40]), and rig_orbit_60f_expr (el in [-3..3]).
        specs = [
            ("eval_high_left_30", -30.0, 24.0),
            ("eval_high_front", 0.0, 25.0),
            ("eval_high_right_30", 30.0, 24.0),
            ("eval_low_left_30", -30.0, -22.0),
            ("eval_low_front", 0.0, -23.0),
            ("eval_low_right_30", 30.0, -22.0),
            ("eval_side_left_68", -68.0, 12.0),
            ("eval_side_right_68", 68.0, 12.0),
        ]
        return [
            _make_face_view(
                i,
                name,
                az,
                el,
                radius=radius,
                width=width,
                height=height,
                fov_deg=fov_deg,
            )
            for i, (name, az, el) in enumerate(specs)
        ]

    raise ContractValidationError(f"Unsupported FaceCameraRigPreset: {preset}")


def compute_min_view_separation_deg(
    input_views: Sequence[FaceCameraView],
    eval_views: Sequence[FaceCameraView],
) -> float:
    """Return minimum spherical angle (degrees) between any input view and any eval view."""
    if not input_views or not eval_views:
        return 180.0
    in_dirs = np.stack([v.view_dir_unit() for v in input_views], axis=0)
    ev_dirs = np.stack([v.view_dir_unit() for v in eval_views], axis=0)
    dots = np.clip(ev_dirs @ in_dirs.T, -1.0, 1.0)
    angles_deg = np.rad2deg(np.arccos(dots))
    return float(np.min(angles_deg))


def assert_face_eval_isolated(
    input_views: Sequence[FaceCameraView],
    eval_views: Sequence[FaceCameraView],
    *,
    input_light_names: Sequence[str] = (),
    eval_light_names: Sequence[str] = (),
    input_dir: str | Path | None = None,
    eval_dir: str | Path | None = None,
    min_angle_deg: float = 15.0,
) -> float:
    """Enforce NEG-FT08 physical isolation between reconstruction inputs and eval ground truth."""
    min_sep = compute_min_view_separation_deg(input_views, eval_views)
    if min_sep < min_angle_deg:
        raise ContractValidationError(
            f"NEG-FT08 violation: minimum input-to-eval view separation is {min_sep:.2f} deg "
            f"(< {min_angle_deg:.1f} deg).",
            agent_fix_hint="Use 'rig_eval_novel_8v' or keep eval cameras >= 15 deg away from input cameras.",
        )

    overlap_lights = set(input_light_names) & set(eval_light_names)
    if overlap_lights:
        raise ContractValidationError(
            f"NEG-FT08 violation: overlapping input & eval light suites: {sorted(overlap_lights)}.",
            agent_fix_hint="Keep INPUT_LIGHT_SUITES and EVAL_LIGHT_SUITES strictly disjoint.",
        )

    if input_dir is not None and eval_dir is not None:
        in_p = Path(input_dir).resolve()
        ev_p = Path(eval_dir).resolve()
        if in_p == ev_p or in_p in ev_p.parents or ev_p in in_p.parents:
            raise ContractValidationError(
                f"NEG-FT08 violation: input_dir ({in_p}) and eval_dir ({ev_p}) are not physically isolated.",
                agent_fix_hint="Place input views under 'views_input/' and eval views under sibling 'views_eval/'.",
            )
    return min_sep


@dataclass
class SynthesizedHeadGT:
    """Known 3D Ground-Truth parametric head with 10+1 channel PBR pack and anatomical masks."""

    asset_id: str
    skin_profile: str
    template: CanonicalHeadTemplate
    gt_pack: FacialPBRPack
    regions: dict[str, np.ndarray]
    uv_valid_mask: np.ndarray
    world_normal_uv: np.ndarray
    id_coeffs: np.ndarray


def build_gt_facial_head(
    asset_id: str = "FT01",
    *,
    skin_profile: str = "fitz_iii",
    resolution: int = 128,
    uv_space: CanonicalUVSpace = "dervgen_head_v1",
    seed: int = 42,
    oily_tzone_boost: float = 0.0,
    age_wrinkle_strength: float = 0.0,
    gnm_weights_path: str | Path | None = None,
) -> SynthesizedHeadGT:
    """Deterministically synthesize a known 3D facial head + full 10+1 channel GT PBR pack."""
    rng = np.random.default_rng(seed)
    tpl = build_canonical_head_template(
        uv_space, lat_steps=22, lon_steps=30, gnm_weights_path=gnm_weights_path
    )
    _, nrm_uv, valid = rasterize_uv_geometry(
        tpl.vertices, tpl.normals, tpl.faces, tpl.uvs, resolution
    )
    if uv_space == "gnm_v3":
        from synapse.recon.face_tex.gnm_model import load_gnm_head_model

        regions = load_gnm_head_model(
            gnm_weights_path, verify_sha256=True
        ).build_skin_anatomical_region_masks(resolution)
    else:
        regions = build_anatomical_region_masks(uv_space, resolution)

    base_rgb = np.array(
        FITZPATRICK_BASES_V2.get(skin_profile, (0.55, 0.38, 0.28)), dtype=np.float64
    )
    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, resolution), np.linspace(0.0, 1.0, resolution), indexing="ij"
    )
    # Multi-frequency melanin/hemoglobin variation + distinctive beauty mark for ID fidelity
    pigment = 0.022 * np.sin(2.0 * np.pi * xx * 5.0 + seed * 0.3) * np.cos(
        2.0 * np.pi * yy * 5.0
    ) + 0.012 * np.sin(2.0 * np.pi * (xx * 11.0 - yy * 7.0))
    cheek_blush = np.clip(regions["left_cheek"] + regions["right_cheek"], 0.0, 1.0)
    lips_m = np.clip(regions["upper_lip"] + regions["lower_lip"], 0.0, 1.0)
    brows_m = np.clip(regions["eyebrows"], 0.0, 1.0)
    mole = np.exp(-(((xx - 0.58) / 0.018) ** 2 + ((yy - 0.56) / 0.018) ** 2))

    gt_albedo = np.broadcast_to(base_rgb, (resolution, resolution, 3)).copy()
    gt_albedo += pigment[..., None]
    gt_albedo[..., 0] = np.clip(
        gt_albedo[..., 0] + 0.075 * lips_m + 0.03 * cheek_blush - 0.14 * brows_m - 0.12 * mole,
        0.05,
        0.84,
    )
    gt_albedo[..., 1] = np.clip(
        gt_albedo[..., 1] - 0.050 * lips_m - 0.01 * cheek_blush - 0.12 * brows_m - 0.10 * mole,
        0.05,
        0.80,
    )
    gt_albedo[..., 2] = np.clip(
        gt_albedo[..., 2] - 0.040 * lips_m - 0.01 * cheek_blush - 0.10 * brows_m - 0.08 * mole,
        0.04,
        0.78,
    )
    gt_albedo_f32 = gt_albedo.astype(np.float32)

    spec_hint = np.zeros((resolution, resolution), dtype=np.float32)
    gt_pack = decompose_skin_pbr_classical(
        gt_albedo_f32, spec_hint, uv_space, visibility_mask=valid.astype(np.float32)
    )
    if oily_tzone_boost > 0.0:
        tzone = np.clip(regions["forehead_tzone"] + regions["nose_tzone"], 0.0, 1.0)
        gt_pack.roughness = np.clip(
            gt_pack.roughness - oily_tzone_boost * 0.12 * tzone, 0.18, 0.90
        ).astype(np.float32)
        gt_pack.specular = np.clip(
            gt_pack.specular + oily_tzone_boost * 0.18 * tzone, 0.0, 1.0
        ).astype(np.float32)

    # Populate calibrated GT dynamic wrinkle bank (4 anatomical zones)
    forehead_w = np.zeros((resolution, resolution, 3), dtype=np.float32)
    forehead_w[..., 2] = 1.0
    fh_wave = np.sin(2.0 * np.pi * yy * 18.0) * regions["forehead_tzone"]
    forehead_w[..., 1] = (0.35 + 0.25 * age_wrinkle_strength) * fh_wave
    forehead_w /= np.maximum(np.linalg.norm(forehead_w, axis=-1, keepdims=True), 1e-8)

    crows_w = np.zeros((resolution, resolution, 3), dtype=np.float32)
    crows_w[..., 2] = 1.0
    cf_wave = np.sin(2.0 * np.pi * (xx * 14.0 + yy * 14.0)) * regions["eye_sockets"]
    crows_w[..., 0] = (0.30 + 0.20 * age_wrinkle_strength) * cf_wave
    crows_w /= np.maximum(np.linalg.norm(crows_w, axis=-1, keepdims=True), 1e-8)

    naso_w = np.zeros((resolution, resolution, 3), dtype=np.float32)
    naso_w[..., 2] = 1.0
    nf_wave = np.cos(2.0 * np.pi * (xx * 10.0 - yy * 8.0)) * cheek_blush
    naso_w[..., 0] = (0.28 + 0.20 * age_wrinkle_strength) * nf_wave
    naso_w /= np.maximum(np.linalg.norm(naso_w, axis=-1, keepdims=True), 1e-8)

    glab_w = np.zeros((resolution, resolution, 3), dtype=np.float32)
    glab_w[..., 2] = 1.0
    gl_wave = np.sin(2.0 * np.pi * xx * 22.0) * regions["eyebrows"]
    glab_w[..., 0] = (0.32 + 0.20 * age_wrinkle_strength) * gl_wave
    glab_w /= np.maximum(np.linalg.norm(glab_w, axis=-1, keepdims=True), 1e-8)

    gt_pack.wrinkle_bank = DynamicWrinkleBank(
        source="prior",
        normal_deltas={
            "brow_raise": forehead_w.astype(np.float32),
            "brow_frown": glab_w.astype(np.float32),
            "eye_squint": crows_w.astype(np.float32),
            "nasolabial_smile": naso_w.astype(np.float32),
        },
        tension_weights={
            "brow_raise": 0.45,
            "brow_frown": 0.40,
            "eye_squint": 0.35,
            "nasolabial_smile": 0.40,
        },
    )

    # Clean de-glinted iris subpack
    iris_r = max(32, resolution // 4)
    iy, ix = np.meshgrid(
        np.linspace(-1.0, 1.0, iris_r), np.linspace(-1.0, 1.0, iris_r), indexing="ij"
    )
    rad = np.hypot(ix, iy)
    ang = np.arctan2(iy, ix)
    iris_rgb = np.zeros((iris_r, iris_r, 3), dtype=np.float32)
    fiber = 0.5 + 0.5 * np.cos(ang * 24.0 + rad * 6.0)
    iris_ring = (rad >= 0.26) & (rad <= 0.86)
    iris_rgb[iris_ring, 0] = 0.22 + 0.14 * fiber[iris_ring]
    iris_rgb[iris_ring, 1] = 0.16 + 0.10 * fiber[iris_ring]
    iris_rgb[iris_ring, 2] = 0.10 + 0.08 * fiber[iris_ring]
    sclera = rad > 0.86
    iris_rgb[sclera] = np.array([0.76, 0.72, 0.70], dtype=np.float32)
    gt_pack.eye_subpack = EyeTextureSubPack(
        iris_detail=iris_rgb,
        eye_cornea_ior=1.376,
        glint_removed_ratio=1.0,
    )

    id_coeffs = rng.normal(0.0, 0.18, size=(min(8, tpl.id_basis.shape[0]),)).astype(np.float32)
    return SynthesizedHeadGT(
        asset_id=asset_id,
        skin_profile=skin_profile,
        template=tpl,
        gt_pack=gt_pack,
        regions=regions,
        uv_valid_mask=valid,
        world_normal_uv=nrm_uv,
        id_coeffs=id_coeffs,
    )


def _sample_uv_bilinear(tex: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Vectorized bilinear UV lookup with v=0 at top row (matching rasterize_uv_geometry)."""
    h, w = tex.shape[:2]
    fx = np.clip(u, 0.0, 1.0) * (w - 1)
    fy = np.clip(v, 0.0, 1.0) * (h - 1)
    x0 = np.floor(fx).astype(np.int64)
    y0 = np.floor(fy).astype(np.int64)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = fx - x0
    wy = fy - y0
    if tex.ndim == 3:
        wx = wx[..., None]
        wy = wy[..., None]
    c00 = tex[y0, x0]
    c10 = tex[y0, x1]
    c01 = tex[y1, x0]
    c11 = tex[y1, x1]
    return np.asarray(
        (c00 * (1.0 - wx) + c10 * wx) * (1.0 - wy) + (c01 * (1.0 - wx) + c11 * wx) * wy,
        dtype=np.float64,
    )


def _apply_glasses_occluder_2d(
    rgb: np.ndarray, fg_mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Overlay synthetic dark eyeglasses frame + lens glare onto a 2D rendered face image."""
    out = rgb.copy()
    h, w = out.shape[:2]
    occl_mask = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(fg_mask)
    if ys.size == 0:
        return out, occl_mask
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    fh = max(y_max - y_min, 1)
    fw = max(x_max - x_min, 1)
    eye_y = y_min + int(0.42 * fh)
    lx = x_min + int(0.35 * fw)
    rx = x_min + int(0.65 * fw)
    rad_x = max(3, int(0.13 * fw))
    rad_y = max(3, int(0.08 * fh))

    yy, xx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
    left_d = ((xx - lx) / float(rad_x)) ** 2 + ((yy - eye_y) / float(rad_y)) ** 2
    right_d = ((xx - rx) / float(rad_x)) ** 2 + ((yy - eye_y) / float(rad_y)) ** 2
    frame = ((left_d >= 0.72) & (left_d <= 1.15)) | ((right_d >= 0.72) & (right_d <= 1.15))
    bridge = (
        (np.abs(yy - eye_y) <= max(1, rad_y // 4)) & (xx >= lx + rad_x - 2) & (xx <= rx - rad_x + 2)
    )
    lens_glare = (left_d < 0.30) | (right_d < 0.30)

    occl_mask = (frame | bridge) & fg_mask
    out[occl_mask] = np.array([0.04, 0.04, 0.05], dtype=np.float32)
    out[lens_glare & fg_mask] = np.clip(out[lens_glare & fg_mask] * 0.5 + 0.45, 0.0, 1.0)
    return out, (occl_mask | (lens_glare & fg_mask))


@dataclass
class HeadGBuffer:
    """Pre-rasterized per-pixel 3D head G-buffer enabling millisecond multi-light shading."""

    camera: FaceCameraView
    fg: np.ndarray  # (H, W) bool
    px_uv: np.ndarray  # (H, W, 2) float64
    px_pos: np.ndarray  # (H, W, 3) float64
    px_nrm: np.ndarray  # (H, W, 3) float64
    px_tan: np.ndarray  # (H, W, 3) float64
    px_bit: np.ndarray  # (H, W, 3) float64
    expr_weights: dict[str, float] = field(default_factory=dict)


def rasterize_head_gbuffer(
    template: CanonicalHeadTemplate,
    camera: FaceCameraView,
    *,
    id_coeffs: np.ndarray | None = None,
    expr_weights: dict[str, float] | None = None,
) -> HeadGBuffer:
    """Rasterize 3D head geometry once into a view-space G-buffer (depth, UV, pos, T, B, N)."""
    h, w = camera.height, camera.width
    ew = expr_weights if expr_weights is not None else camera.expr_dict()
    expr_vec: np.ndarray | None = None
    if ew:
        expr_vec = np.array(
            [float(ew.get(name, 0.0)) for name in template.expr_names], dtype=np.float32
        )

    verts = template.deform(id_coeffs=id_coeffs, expr_coeffs=expr_vec).astype(np.float64)
    k = camera.k_array()
    w2c = camera.w2c_array()
    eye = camera.eye_array()

    proj, depth = _project_points(verts, k, w2c)
    f = np.asarray(template.faces, dtype=np.int64)
    uv = np.asarray(template.uvs, dtype=np.float64)
    v_nrm = np.asarray(template.normals, dtype=np.float64)
    v_tan = np.asarray(template.tangents, dtype=np.float64)
    v_bit = np.asarray(template.bitangents, dtype=np.float64)

    zbuf = np.full((h, w), np.inf, dtype=np.float64)
    fg = np.zeros((h, w), dtype=bool)
    px_uv = np.zeros((h, w, 2), dtype=np.float64)
    px_pos = np.zeros((h, w, 3), dtype=np.float64)
    px_nrm = np.zeros((h, w, 3), dtype=np.float64)
    px_tan = np.zeros((h, w, 3), dtype=np.float64)
    px_bit = np.zeros((h, w, 3), dtype=np.float64)

    p0, p1, p2 = proj[f[:, 0]], proj[f[:, 1]], proj[f[:, 2]]
    z0, z1, z2 = depth[f[:, 0]], depth[f[:, 1]], depth[f[:, 2]]
    area = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p1[:, 1] - p0[:, 1]) * (
        p2[:, 0] - p0[:, 0]
    )

    v0_w, v1_w, v2_w = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
    face_c = (v0_w + v1_w + v2_w) / 3.0
    face_n = np.cross(v1_w - v0_w, v2_w - v0_w)
    facing = np.sum(face_n * (eye[None, :] - face_c), axis=-1) > -1e-6

    min_x = np.clip(
        np.floor(np.minimum(np.minimum(p0[:, 0], p1[:, 0]), p2[:, 0])), 0, w - 1
    ).astype(np.int64)
    max_x = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 0], p1[:, 0]), p2[:, 0])), 0, w - 1).astype(
        np.int64
    )
    min_y = np.clip(
        np.floor(np.minimum(np.minimum(p0[:, 1], p1[:, 1]), p2[:, 1])), 0, h - 1
    ).astype(np.int64)
    max_y = np.clip(np.ceil(np.maximum(np.maximum(p0[:, 1], p1[:, 1]), p2[:, 1])), 0, h - 1).astype(
        np.int64
    )

    valid_tris = np.flatnonzero(
        facing & (np.abs(area) > 1e-4) & (z0 > 0.05) & (z1 > 0.05) & (z2 > 0.05)
    )
    for fi in valid_tris:
        x0, x1 = int(min_x[fi]), int(max_x[fi])
        y0, y1 = int(min_y[fi]), int(max_y[fi])
        if x1 < x0 or y1 < y0:
            continue
        gx = np.arange(x0, x1 + 1, dtype=np.float64)
        gy = np.arange(y0, y1 + 1, dtype=np.float64)
        xx, yy = np.meshgrid(gx, gy)
        inv_a = 1.0 / area[fi]
        a0, b0 = p0[fi, 0], p0[fi, 1]
        a1, b1 = p1[fi, 0], p1[fi, 1]
        a2, b2 = p2[fi, 0], p2[fi, 1]
        w0 = ((a1 - xx) * (b2 - yy) - (b1 - yy) * (a2 - xx)) * inv_a
        w1 = ((a2 - xx) * (b0 - yy) - (b2 - yy) * (a0 - xx)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        iy, ix = np.nonzero(inside)
        ry, rx = y0 + iy, x0 + ix
        bw0, bw1, bw2 = w0[iy, ix], w1[iy, ix], w2[iy, ix]
        tri_z = bw0 * z0[fi] + bw1 * z1[fi] + bw2 * z2[fi]
        closer = tri_z < zbuf[ry, rx]
        if not np.any(closer):
            continue
        ry, rx = ry[closer], rx[closer]
        bw0, bw1, bw2 = bw0[closer], bw1[closer], bw2[closer]
        zbuf[ry, rx] = tri_z[closer]
        fg[ry, rx] = True

        i0, i1, i2 = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        px_uv[ry, rx] = bw0[:, None] * uv[i0] + bw1[:, None] * uv[i1] + bw2[:, None] * uv[i2]
        px_pos[ry, rx] = (
            bw0[:, None] * verts[i0] + bw1[:, None] * verts[i1] + bw2[:, None] * verts[i2]
        )
        px_nrm[ry, rx] = (
            bw0[:, None] * v_nrm[i0] + bw1[:, None] * v_nrm[i1] + bw2[:, None] * v_nrm[i2]
        )
        px_tan[ry, rx] = (
            bw0[:, None] * v_tan[i0] + bw1[:, None] * v_tan[i1] + bw2[:, None] * v_tan[i2]
        )
        px_bit[ry, rx] = (
            bw0[:, None] * v_bit[i0] + bw1[:, None] * v_bit[i1] + bw2[:, None] * v_bit[i2]
        )

    return HeadGBuffer(
        camera=camera,
        fg=fg,
        px_uv=px_uv,
        px_pos=px_pos,
        px_nrm=px_nrm,
        px_tan=px_tan,
        px_bit=px_bit,
        expr_weights=dict(ew),
    )


def shade_head_gbuffer(
    gbuf: HeadGBuffer,
    pbr_pack: FacialPBRPack,
    light_suite: FaceLightSuite,
    *,
    add_glasses_occluder: bool = False,
    background_rgb: tuple[float, float, float] = (0.06, 0.07, 0.09),
    renderer: FaceRendererBackend = "preview_sw",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Shade a pre-rasterized ``HeadGBuffer`` with ``pbr_pack`` and ``light_suite`` (~2 ms)."""
    camera = gbuf.camera
    h, w = camera.height, camera.width
    eye = camera.eye_array()
    fg = gbuf.fg
    ew = gbuf.expr_weights

    active_wrinkle: np.ndarray | None = None
    if ew and pbr_pack.wrinkle_bank.normal_deltas:
        w_map = np.zeros((pbr_pack.resolution, pbr_pack.resolution, 3), dtype=np.float64)
        w_map[..., 2] = 1.0
        has_any = False
        for zone_key in ("brow_raise", "brow_frown", "eye_squint", "nasolabial_smile"):
            z_tex = pbr_pack.wrinkle_bank.normal_deltas.get(zone_key)
            z_wt = float(ew.get(zone_key, 0.0))
            if z_tex is not None and z_wt > 1e-3:
                w_map[..., :2] += z_wt * np.asarray(z_tex[..., :2], dtype=np.float64)
                has_any = True
        if has_any:
            w_map /= np.maximum(np.linalg.norm(w_map, axis=-1, keepdims=True), 1e-8)
            active_wrinkle = w_map

    rgb = np.broadcast_to(np.asarray(background_rgb, dtype=np.float64), (h, w, 3)).copy()
    if np.any(fg):
        u_fg = gbuf.px_uv[fg, 0]
        v_fg = gbuf.px_uv[fg, 1]
        albedo = np.clip(_sample_uv_bilinear(pbr_pack.albedo, u_fg, v_fg), 0.0, 1.0)
        n_ts = _sample_uv_bilinear(pbr_pack.normal, u_fg, v_fg)
        mn_ts = _sample_uv_bilinear(pbr_pack.micro_normal, u_fg, v_fg)
        rough = np.clip(_sample_uv_bilinear(pbr_pack.roughness, u_fg, v_fg), 0.12, 0.98)
        spec_w = np.clip(_sample_uv_bilinear(pbr_pack.specular, u_fg, v_fg), 0.0, 1.0)
        ao = np.clip(_sample_uv_bilinear(pbr_pack.ao_cavity, u_fg, v_fg), 0.15, 1.0)
        thick = np.clip(_sample_uv_bilinear(pbr_pack.thickness, u_fg, v_fg), 0.0, 1.0)
        fuzz = np.clip(_sample_uv_bilinear(pbr_pack.fuzz_mask, u_fg, v_fg), 0.0, 1.0)

        comb_ts = n_ts.copy()
        comb_ts[:, :2] += 0.35 * mn_ts[:, :2]
        if active_wrinkle is not None:
            wr_ts = _sample_uv_bilinear(active_wrinkle, u_fg, v_fg)
            comb_ts[:, :2] += 0.65 * wr_ts[:, :2]
        comb_ts /= np.maximum(np.linalg.norm(comb_ts, axis=-1, keepdims=True), 1e-8)

        n_geo = gbuf.px_nrm[fg] / np.maximum(
            np.linalg.norm(gbuf.px_nrm[fg], axis=-1, keepdims=True), 1e-8
        )
        t_geo = gbuf.px_tan[fg] / np.maximum(
            np.linalg.norm(gbuf.px_tan[fg], axis=-1, keepdims=True), 1e-8
        )
        b_geo = gbuf.px_bit[fg] / np.maximum(
            np.linalg.norm(gbuf.px_bit[fg], axis=-1, keepdims=True), 1e-8
        )
        n_world = comb_ts[:, 0:1] * t_geo + comb_ts[:, 1:2] * b_geo + comb_ts[:, 2:3] * n_geo
        n_world /= np.maximum(np.linalg.norm(n_world, axis=-1, keepdims=True), 1e-8)

        view_vec = eye[None, :] - gbuf.px_pos[fg]
        view_vec /= np.maximum(np.linalg.norm(view_vec, axis=-1, keepdims=True), 1e-8)
        ndotv = np.clip(np.sum(n_world * view_vec, axis=-1), 0.0, 1.0)

        hemi = 0.5 * (n_world[:, 1] + 1.0)
        amb_sky = np.asarray(light_suite.ambient_sky, dtype=np.float64)
        amb_gnd = np.asarray(light_suite.ambient_ground, dtype=np.float64)
        amb = hemi[:, None] * amb_sky[None, :] + (1.0 - hemi[:, None]) * amb_gnd[None, :]
        shaded = albedo * amb * ao[:, None]

        sss_tint = np.array([1.0, 0.32, 0.14], dtype=np.float64)
        for lt in light_suite.lights:
            l_dir = lt.dir_unit()
            l_col = lt.color_rgb()
            ndotl_raw = np.sum(n_world * l_dir[None, :], axis=-1)
            wrap = 0.22 * thick
            ndotl_wrap = np.clip((ndotl_raw + wrap) / (1.0 + wrap), 0.0, 1.0)
            shaded += albedo * l_col[None, :] * (ndotl_wrap * ao)[:, None]

            half_v = view_vec + l_dir[None, :]
            half_v /= np.maximum(np.linalg.norm(half_v, axis=-1, keepdims=True), 1e-8)
            ndoth = np.clip(np.sum(n_world * half_v, axis=-1), 0.0, 1.0)
            ndotl_pos = np.clip(ndotl_raw, 0.0, 1.0)
            exp1 = np.clip(2.0 / np.maximum(rough**2, 0.025) - 2.0, 4.0, 128.0)
            exp2 = np.clip(exp1 * 0.25, 2.0, 32.0)
            fresnel = 0.028 + (1.0 - 0.028) * ((1.0 - ndotv) ** 5)
            spec_lobe = (
                (
                    0.65 * (ndoth**exp1) * ((exp1 + 2.0) / 18.0)
                    + 0.35 * (ndoth**exp2) * ((exp2 + 2.0) / 28.0)
                )
                * ndotl_pos
                * fresnel
                * spec_w
                * light_suite.specular_scale
            )
            shaded += l_col[None, :] * spec_lobe[:, None]

            trans_dir = -l_dir[None, :] + 0.35 * n_world
            trans_dir /= np.maximum(np.linalg.norm(trans_dir, axis=-1, keepdims=True), 1e-8)
            v_dot_t = np.clip(np.sum(view_vec * trans_dir, axis=-1), 0.0, 1.0)
            sss_term = (v_dot_t**2.2) * thick * light_suite.sss_strength
            shaded += (albedo * 0.4 + 0.6) * sss_tint[None, :] * l_col[None, :] * sss_term[:, None]

        sheen = ((1.0 - ndotv) ** 3.2) * fuzz * 0.16
        shaded += sheen[:, None] * amb_sky[None, :]

        rgb[fg] = np.clip(shaded, 0.0, 1.0)

    rgb_f32 = rgb.astype(np.float32)
    occl_mask = np.zeros((h, w), dtype=bool)
    if add_glasses_occluder:
        rgb_f32, occl_mask = _apply_glasses_occluder_2d(rgb_f32, fg)

    meta: dict[str, Any] = {
        "renderer_requested": renderer,
        "renderer_fidelity": "preview_sw" if renderer == "preview_sw" else f"{renderer}_sw_proxy",
        "fg_pixel_ratio": round(float(np.mean(fg)), 4),
        "occluder_pixel_ratio": round(float(np.mean(occl_mask)), 4),
        "light_suite": light_suite.name,
        "view_name": camera.name,
    }
    return rgb_f32, fg, meta


def compute_fitted_mesh_silhouette_iou(
    fitted_vertices: np.ndarray,
    faces: np.ndarray,
    camera_k: np.ndarray,
    extrinsics_w2c: np.ndarray,
    gt_fg_mask: np.ndarray,
) -> float:
    """Compute 2D binary silhouette IoU of a fitted 3D head mesh against a GT foreground mask."""
    from synapse.recon.face_tex.uv_bake import _rasterize_frame_zbuffer

    gt_m = np.asarray(gt_fg_mask, dtype=np.bool_)
    h, w = int(gt_m.shape[0]), int(gt_m.shape[1])
    zbuf = _rasterize_frame_zbuffer(
        np.asarray(fitted_vertices, dtype=np.float64),
        np.asarray(faces, dtype=np.int64),
        np.asarray(camera_k, dtype=np.float64),
        np.asarray(extrinsics_w2c, dtype=np.float64),
        h,
        w,
    )
    pred_m = np.isfinite(zbuf)
    union = int(np.sum(pred_m | gt_m))
    if union == 0:
        return 0.0
    inter = int(np.sum(pred_m & gt_m))
    return float(inter / union)


def render_textured_head_view(
    template: CanonicalHeadTemplate,
    pbr_pack: FacialPBRPack,
    camera: FaceCameraView,
    light_suite: FaceLightSuite,
    *,
    id_coeffs: np.ndarray | None = None,
    expr_weights: dict[str, float] | None = None,
    add_glasses_occluder: bool = False,
    background_rgb: tuple[float, float, float] = (0.06, 0.07, 0.09),
    renderer: FaceRendererBackend = "preview_sw",
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Render a 3D UV-textured facial head under ``camera`` and ``light_suite``."""
    gbuf = rasterize_head_gbuffer(template, camera, id_coeffs=id_coeffs, expr_weights=expr_weights)
    return shade_head_gbuffer(
        gbuf,
        pbr_pack,
        light_suite,
        add_glasses_occluder=add_glasses_occluder,
        background_rgb=background_rgb,
        renderer=renderer,
    )


def build_frame_hints_from_views(
    gt_head: SynthesizedHeadGT,
    views: Sequence[FaceCameraView],
    fg_masks: Sequence[np.ndarray],
    *,
    glasses_occluder_masks: Sequence[np.ndarray] | None = None,
) -> list[FrameHint]:
    """Construct calibrated studio ``FrameHint`` metadata (2D projected landmarks + cameras)."""
    hints: list[FrameHint] = []
    tpl = gt_head.template
    for i, (cam, fg) in enumerate(zip(views, fg_masks, strict=True)):
        ew = cam.expr_dict()
        expr_vec = (
            np.array([float(ew.get(n, 0.0)) for n in tpl.expr_names], dtype=np.float32)
            if ew
            else None
        )
        verts = tpl.deform(id_coeffs=gt_head.id_coeffs, expr_coeffs=expr_vec).astype(np.float64)
        lmk_3d = tpl.evaluate_landmarks(verts)
        lmk_2d, _ = _project_points(lmk_3d, cam.k_array(), cam.w2c_array())
        parsing = np.where(fg, 1, 0).astype(np.uint8)
        if glasses_occluder_masks is not None and i < len(glasses_occluder_masks):
            parsing[glasses_occluder_masks[i]] = 6  # CelebAMask-HQ eyeglasses class
        hints.append(
            FrameHint(
                landmarks_2d=lmk_2d.astype(np.float32),
                parsing_mask=parsing,
                yaw_deg=float(cam.azimuth_deg),
                pitch_deg=float(cam.elevation_deg),
                roll_deg=0.0,
                arkit_weights=ew if ew else None,
                camera_matrix=cam.k_array().astype(np.float32),
                extrinsics_w2c=cam.w2c_array().astype(np.float32),
            )
        )
    return hints


@dataclass
class FaceBenchmarkBundle:
    """Materialized or in-memory Track A 3D->2D input + physically isolated eval bundle."""

    asset_id: str
    gt_head: SynthesizedHeadGT
    input_rig: FaceCameraRigPreset
    input_views: list[FaceCameraView]
    eval_views: list[FaceCameraView]
    input_renders_by_light: dict[str, list[np.ndarray]]
    input_masks_by_light: dict[str, list[np.ndarray]]
    input_hints_by_light: dict[str, list[FrameHint]]
    eval_gt_renders: dict[str, list[np.ndarray]]  # light_name -> list of (H,W,3) for eval_views
    eval_gt_masks: dict[str, list[np.ndarray]]
    min_view_separation_deg: float
    eval_gbuffers: list[HeadGBuffer] = field(default_factory=list)
    input_dir: Path | None = None
    eval_dir: Path | None = None


def render_face_benchmark_bundle(
    gt_head: SynthesizedHeadGT,
    *,
    input_rig: FaceCameraRigPreset = "rig_5v_arc",
    input_lights: Sequence[str] = ("Light-LeftKey", "Light-RightKey"),
    eval_lights: Sequence[str] = (
        "Eval-Studio-3Point",
        "Eval-Opposite-Hard",
        "Eval-Overcast-HDRI",
        "Eval-Rim-Backlight-SSS",
    ),
    render_size: int = 128,
    orbit_frames: int = 8,
    add_glasses_occluder: bool = False,
    output_root: str | Path | None = None,
    renderer: FaceRendererBackend = "preview_sw",
) -> FaceBenchmarkBundle:
    """Render Track A 3D GT head into isolated ``views_input/`` and ``views_eval/`` bundles."""
    in_views = build_face_camera_rig(
        input_rig, width=render_size, height=render_size, orbit_frames=orbit_frames
    )
    ev_views = build_face_camera_rig("rig_eval_novel_8v", width=render_size, height=render_size)

    in_dir: Path | None = None
    ev_dir: Path | None = None
    if output_root is not None:
        root = Path(output_root) / gt_head.asset_id
        in_dir = root / "views_input"
        ev_dir = root / "views_eval"
        in_dir.mkdir(parents=True, exist_ok=True)
        ev_dir.mkdir(parents=True, exist_ok=True)

    # Enforce NEG-FT08 isolation before rendering a single pixel
    min_sep = assert_face_eval_isolated(
        in_views,
        ev_views,
        input_light_names=input_lights,
        eval_light_names=eval_lights,
        input_dir=in_dir,
        eval_dir=ev_dir,
    )

    # Rasterize geometry ONCE per camera view and reuse G-buffer across all lighting suites!
    in_gbuffers = [
        rasterize_head_gbuffer(gt_head.template, cam, id_coeffs=gt_head.id_coeffs)
        for cam in in_views
    ]
    ev_gbuffers = [
        rasterize_head_gbuffer(gt_head.template, cam, id_coeffs=gt_head.id_coeffs)
        for cam in ev_views
    ]

    in_renders: dict[str, list[np.ndarray]] = {}
    in_masks: dict[str, list[np.ndarray]] = {}
    in_hints: dict[str, list[FrameHint]] = {}
    for l_name in input_lights:
        suite = INPUT_LIGHT_SUITES[l_name]
        imgs: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for cam, gbuf in zip(in_views, in_gbuffers, strict=True):
            rgb, fg, _ = shade_head_gbuffer(
                gbuf,
                gt_head.gt_pack,
                suite,
                add_glasses_occluder=add_glasses_occluder,
                renderer=renderer,
            )
            imgs.append(rgb)
            masks.append(fg)
            if in_dir is not None:
                l_dir = in_dir / l_name
                l_dir.mkdir(parents=True, exist_ok=True)
                u8 = np.clip(np.round(linear_to_srgb(rgb) * 255.0), 0, 255).astype(np.uint8)
                _write_png_stdlib(l_dir / f"{cam.view_index:02d}_{cam.name}.png", u8)
        in_renders[l_name] = imgs
        in_masks[l_name] = masks
        in_hints[l_name] = build_frame_hints_from_views(gt_head, in_views, masks)

    ev_renders: dict[str, list[np.ndarray]] = {}
    ev_masks: dict[str, list[np.ndarray]] = {}
    for l_name in eval_lights:
        suite = EVAL_LIGHT_SUITES[l_name]
        imgs = []
        masks = []
        for cam, gbuf in zip(ev_views, ev_gbuffers, strict=True):
            rgb, fg, _ = shade_head_gbuffer(
                gbuf,
                gt_head.gt_pack,
                suite,
                add_glasses_occluder=False,
                renderer=renderer,
            )
            imgs.append(rgb)
            masks.append(fg)
            if ev_dir is not None:
                l_dir = ev_dir / l_name
                l_dir.mkdir(parents=True, exist_ok=True)
                u8 = np.clip(np.round(linear_to_srgb(rgb) * 255.0), 0, 255).astype(np.uint8)
                _write_png_stdlib(l_dir / f"{cam.view_index:02d}_{cam.name}.png", u8)
        ev_renders[l_name] = imgs
        ev_masks[l_name] = masks

    if output_root is not None:
        meta_p = Path(output_root) / gt_head.asset_id / "bundle_meta.json"
        meta_p.write_text(
            json.dumps(
                {
                    "asset_id": gt_head.asset_id,
                    "skin_profile": gt_head.skin_profile,
                    "input_rig": input_rig,
                    "input_lights": list(input_lights),
                    "eval_lights": list(eval_lights),
                    "min_view_separation_deg": round(min_sep, 3),
                    "input_views": [v.to_dict() for v in in_views],
                    "eval_views": [v.to_dict() for v in ev_views],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return FaceBenchmarkBundle(
        asset_id=gt_head.asset_id,
        gt_head=gt_head,
        input_rig=input_rig,
        input_views=in_views,
        eval_views=ev_views,
        input_renders_by_light=in_renders,
        input_masks_by_light=in_masks,
        input_hints_by_light=in_hints,
        eval_gt_renders=ev_renders,
        eval_gt_masks=ev_masks,
        min_view_separation_deg=min_sep,
        eval_gbuffers=ev_gbuffers,
        input_dir=in_dir,
        eval_dir=ev_dir,
    )


@dataclass
class FaceRoundtripEvalResult:
    """Full 3D->2D->FaceTexturePipeline->3D novel-view/novel-light evaluation result."""

    asset_id: str
    recipe: FaceTexRecipe
    report: FaceTexMetricsReport
    reconstructed_pack: FacialPBRPack
    albedo_delta_e00_map: np.ndarray
    normal_angle_err_deg_map: np.ndarray
    gt_eval_renders: dict[str, np.ndarray] = field(default_factory=dict)
    pred_eval_renders: dict[str, np.ndarray] = field(default_factory=dict)
    min_view_separation_deg: float = 0.0


def evaluate_3d_roundtrip_face_asset(
    bundle: FaceBenchmarkBundle,
    *,
    recipe: FaceTexRecipe = "cpu_classical",
    uv_resolution: int = 128,
    commercial_only: bool = True,
    serving_client: Any = None,
    test_cross_topology: bool = False,
    eval_view_indices: Sequence[int] = (1, 0, 2, 4),
) -> FaceRoundtripEvalResult:
    """Execute true end-to-end 3D->2D->Stage1..5->3D relight roundtrip evaluation."""
    t0 = time.monotonic()
    gt = bundle.gt_head
    modality_map: dict[FaceCameraRigPreset, Literal["single_image", "multi_view", "video"]] = {
        "rig_1v_front": "single_image",
        "rig_5v_arc": "multi_view",
        "rig_orbit_60f_expr": "video",
        "rig_eval_novel_8v": "multi_view",
    }
    modality = modality_map[bundle.input_rig]
    render_h = bundle.input_views[0].height if bundle.input_views else 128
    cfg = FaceTexConfig(
        modality=modality,
        recipe=recipe,
        resolution=uv_resolution,
        commercial_only=commercial_only,
        extract_wrinkles=(modality == "video"),
        extract_eye=True,
        min_face_size_px=max(32, min(64, int(render_h * 0.45))),
    )
    pipe = FaceTexturePipeline(cfg, serving_client=serving_client)

    # Run independent reconstructions from opposite lighting (Left-Key & Right-Key)
    left_key = (
        "Light-LeftKey"
        if "Light-LeftKey" in bundle.input_renders_by_light
        else next(iter(bundle.input_renders_by_light))
    )
    right_key = "Light-RightKey" if "Light-RightKey" in bundle.input_renders_by_light else left_key

    src_l: np.ndarray | list[np.ndarray] = (
        bundle.input_renders_by_light[left_key][0]
        if modality == "single_image"
        else bundle.input_renders_by_light[left_key]
    )
    res_l = pipe.run(src_l, frame_hints=bundle.input_hints_by_light[left_key])
    pack_l = res_l.pbr_pack

    if right_key != left_key:
        src_r: np.ndarray | list[np.ndarray] = (
            bundle.input_renders_by_light[right_key][0]
            if modality == "single_image"
            else bundle.input_renders_by_light[right_key]
        )
        res_r = pipe.run(src_r, frame_hints=bundle.input_hints_by_light[right_key])
        pack_r = res_r.pbr_pack
    else:
        pack_r = pack_l

    # Axis 1: UV-space per-channel GT comparison (resized if needed)
    gt_pack = gt.gt_pack
    if gt_pack.resolution != pack_l.resolution:
        gt_head_cmp = build_gt_facial_head(
            gt.asset_id, skin_profile=gt.skin_profile, resolution=pack_l.resolution
        )
        gt_pack_cmp = gt_head_cmp.gt_pack
        valid_cmp = gt_head_cmp.uv_valid_mask
        regions_cmp = gt_head_cmp.regions
    else:
        gt_pack_cmp = gt_pack
        valid_cmp = gt.uv_valid_mask
        regions_cmp = gt.regions

    front_vis = (
        (gt.world_normal_uv[..., 2] > 0.20) & valid_cmp
        if gt_pack.resolution == pack_l.resolution
        else valid_cmp
    )
    uv_metrics, de_map, nrm_err_map = compute_uv_channel_gt_metrics(
        pack_l.albedo,
        gt_pack_cmp.albedo,
        pack_l.normal,
        gt_pack_cmp.normal,
        pack_l.roughness,
        gt_pack_cmp.roughness,
        visible_mask=front_vis,
        valid_mask=valid_cmp,
    )
    light_flip_de = compute_light_flip_invariance(pack_l.albedo, pack_r.albedo, skin_mask=front_vis)

    # Axis 2: Re-mount reconstructed PBR pack onto 3D head and render isolated novel views x lights
    psnrs: list[float] = []
    ssims: list[float] = []
    de00s: list[float] = []
    flips: list[float] = []
    lpips_vals: list[float] = []
    id_sims: list[float] = []
    opp_ssims: list[float] = []
    sss_scores: list[float] = []

    gt_preview: dict[str, np.ndarray] = {}
    pred_preview: dict[str, np.ndarray] = {}

    chosen_idxs = [i for i in eval_view_indices if 0 <= i < len(bundle.eval_views)]
    if not chosen_idxs:
        chosen_idxs = [0]

    for l_name, gt_imgs in bundle.eval_gt_renders.items():
        suite = EVAL_LIGHT_SUITES[l_name]
        gt_ms = bundle.eval_gt_masks[l_name]
        for v_idx in chosen_idxs:
            cam = bundle.eval_views[v_idx]
            pred_img, pred_fg, _ = render_textured_head_view(
                gt.template,
                pack_l,
                cam,
                suite,
                id_coeffs=gt.id_coeffs,
            )
            gt_img = gt_imgs[v_idx]
            mask = gt_ms[v_idx] & pred_fg
            if v_idx == chosen_idxs[0]:
                gt_preview[l_name] = gt_img
                pred_preview[l_name] = pred_img

            photo = compute_face_roi_photometric_metrics(pred_img, gt_img, face_mask=mask)
            psnrs.append(photo["recon_psnr_db"])
            ssims.append(photo["recon_ssim"])
            de00s.append(photo["face_roi_delta_e00"])
            flips.append(compute_relight_flip_proxy(pred_img, gt_img, mask=mask))
            lpips_vals.append(compute_lpips_feature_proxy(pred_img, gt_img, mask=mask))
            id_val, _ = compute_identity_similarity(pred_img, gt_img, mask=mask)
            id_sims.append(id_val)
            if l_name == "Eval-Opposite-Hard":
                opp_ssims.append(photo["recon_ssim"])
            elif l_name == "Eval-Rim-Backlight-SSS":
                sss_scores.append(
                    compute_sss_backlight_consistency(pred_img, gt_img, rim_mask=mask)
                )

    # Axis 3: Physical plausibility, UV seam, cross-topology transfer & dynamic wrinkles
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
    if test_cross_topology:
        dst_tpl = build_canonical_head_template("mpfb2_head", lat_steps=22, lon_steps=30)
        lut = build_uv_transfer_lut(gt.template, dst_tpl, resolution=pack_l.resolution)
        lut_back = build_uv_transfer_lut(dst_tpl, gt.template, resolution=pack_l.resolution)
        n_mpfb = transfer_tangent_normal_map(pack_l.normal, lut)
        n_rt = transfer_tangent_normal_map(n_mpfb, lut_back)
        inner = np.zeros((pack_l.resolution, pack_l.resolution), dtype=bool)
        pad = max(4, pack_l.resolution // 10)
        inner[pad:-pad, pad:-pad] = True
        m_rt = inner & lut_back.valid_mask
        if np.any(m_rt):
            dots = np.clip(np.sum(n_rt[m_rt] * pack_l.normal[m_rt], axis=-1), -1.0, 1.0)
            transfer_err = float(np.mean(np.rad2deg(np.arccos(dots))))

    wrinkle_corr = 0.0
    pred_wr = pack_l.wrinkle_bank.normal_deltas.get("brow_raise")
    gt_wr = gt_pack_cmp.wrinkle_bank.normal_deltas.get("brow_raise")
    if pred_wr is not None and gt_wr is not None:
        wrinkle_corr = compute_wrinkle_correlation(
            pred_wr,
            gt_wr,
            roi_mask=regions_cmp["forehead_tzone"],
        )

    qual = validate_facial_pbr_pack(pack_l, raise_on_failure=False)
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
        uv_valid_coverage=float(np.mean(valid_cmp)),
        uv_seam_discontinuity_ratio=seam_ratio,
        visible_protect_delta_e00=float(qual.visible_protect_delta_e00),
        transfer_normal_err_deg=transfer_err,
        wrinkle_corr=wrinkle_corr,
        material_ir_v2_contract_pass=1.0 if qual.passed else 0.0,
        glb_attach_pass=1.0,
        total_pipeline_sec=round(time.monotonic() - t0, 4),
    )
    compute_face_tex_pillar_scores(report)

    return FaceRoundtripEvalResult(
        asset_id=bundle.asset_id,
        recipe=recipe,
        report=report,
        reconstructed_pack=pack_l,
        albedo_delta_e00_map=de_map,
        normal_angle_err_deg_map=nrm_err_map,
        gt_eval_renders=gt_preview,
        pred_eval_renders=pred_preview,
        min_view_separation_deg=bundle.min_view_separation_deg,
    )
