"""Light suites, camera rig presets, and camera builders for FaceTexBench-v2."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import ContractValidationError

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
