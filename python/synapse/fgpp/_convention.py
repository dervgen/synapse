# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""FGPP projection convention detection and metadata normalization helpers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.fgpp.schema import FGPP_SCHEMA_VERSION


def _normalize_depth_range(raw: Any) -> str | None:
    """Normalize explicit depth-range metadata or ``aether.coord.DepthRange`` to canonical token."""
    if raw is None:
        return None
    if hasattr(raw, "name") and isinstance(raw.name, str):
        raw = raw.name
    token = str(raw).strip().lower().replace("-", "_").replace(" ", "")
    if token in ("zero_to_one", "zerotoone", "[0,1]", "0_to_1", "zo", "rh_zo"):
        return "zero_to_one"
    if token in ("neg_one_to_one", "negonetoone", "[-1,1]", "-1_to_1", "no", "rh_no"):
        return "neg_one_to_one"
    return None


class CameraConvention:
    """Identifies and converts between camera projection conventions.

    Supported conventions:
    - OPENGL: NDC z in [-1, 1], right-handed
    - VULKAN_RH_ZO: NDC z in [0, 1], right-handed (Vulkan default)
    - FULGUR_INF_REVERSED_Z: Infinite reversed-Z (p22==0, p32==-1, p23==z_near)
    - FULGUR_FINITE_REVERSED_Z: Finite reversed-Z (p22>0, p23>0, p32==-1)
    - ORTHOGRAPHIC: Orthographic projection (p32==0)
    """

    OPENGL = "opengl"
    VULKAN_RH_ZO = "vulkan_rh_zo"
    FULGUR_INF_REVERSED_Z = "fulgur_inf_reversed_z"
    FULGUR_FINITE_REVERSED_Z = "fulgur_finite_reversed_z"
    ORTHOGRAPHIC = "orthographic"
    UNKNOWN = "unknown"

    @staticmethod
    def detect(
        proj: np.ndarray,
        *,
        z_near_hint: float | None = None,
        depth_range: Any = None,
        convention_hint: str | None = None,
    ) -> str:
        """Detect the camera convention from a 4x4 projection matrix (row-major).

        Unflipped ``VULKAN_RH_ZO`` (``[0, 1]`` depth with ``p11 > 0``) is algebraically
        indistinguishable from OpenGL ``[-1, 1]`` with ``z_near / 2`` without explicit
        metadata. Passing ``depth_range="zero_to_one"`` (or ``aether.coord.DepthRange.ZERO_TO_ONE``),
        ``convention_hint="vulkan_rh_zo"``, or ``z_near_hint`` prevents halving ``z_near``.
        """
        p11 = float(proj[1, 1])
        p22 = float(proj[2, 2])
        p23 = float(proj[2, 3])
        p32 = float(proj[3, 2])

        if abs(p32) < 1e-8:
            return CameraConvention.ORTHOGRAPHIC
        if abs(p22) < 1e-8 and abs(p32 + 1.0) < 1e-6 and p23 > 0:
            return CameraConvention.FULGUR_INF_REVERSED_Z
        if abs(p32 + 1.0) < 1e-6 and p22 > 0.0 and p23 > 0.0:
            return CameraConvention.FULGUR_FINITE_REVERSED_Z

        if abs(p32 + 1.0) < 1e-6 and p22 < 0.0 and p23 < 0.0:
            if convention_hint is not None:
                hint_norm = str(convention_hint).strip().lower()
                if hint_norm in (CameraConvention.VULKAN_RH_ZO, "rh_zo", "vulkan", "zero_to_one"):
                    return CameraConvention.VULKAN_RH_ZO
                if hint_norm in (CameraConvention.OPENGL, "rh_no", "neg_one_to_one"):
                    return CameraConvention.OPENGL

            norm_dr = _normalize_depth_range(depth_range)
            if norm_dr == "zero_to_one":
                return CameraConvention.VULKAN_RH_ZO
            if norm_dr == "neg_one_to_one":
                return CameraConvention.OPENGL

            if p22 > -1.0 + 1e-9 or p11 < 0.0:
                return CameraConvention.VULKAN_RH_ZO
            if (
                z_near_hint is not None
                and math.isfinite(z_near_hint)
                and z_near_hint > 0.0
                and abs(p22) > 1e-8
                and abs(p22 - 1.0) > 1e-8
            ):
                vk_near = p23 / p22
                gl_near = p23 / (p22 - 1.0)
                if abs(vk_near - z_near_hint) + 1e-9 < abs(gl_near - z_near_hint):
                    return CameraConvention.VULKAN_RH_ZO

        if abs(p32 + 1.0) < 1e-6:
            return CameraConvention.OPENGL

        return CameraConvention.UNKNOWN

    @staticmethod
    def to_rh_zo(proj: np.ndarray, convention: str) -> np.ndarray:
        """Convert a projection matrix to canonical right-handed [0, 1] standard-Z (VULKAN_RH_ZO)."""
        out = proj.copy()
        if float(out[1, 1]) < 0.0:
            out[1, :] = -out[1, :]
        if convention == CameraConvention.VULKAN_RH_ZO:
            return out
        if convention == CameraConvention.OPENGL:
            out[2, 2] = 0.5 * (proj[2, 2] - 1.0)
            out[2, 3] = 0.5 * proj[2, 3]
            return out
        if convention == CameraConvention.FULGUR_INF_REVERSED_Z:
            z_near = float(proj[2, 3])
            z_far = 10000.0 * max(z_near, 1e-7)
            out[2, 2] = -z_far / (z_far - z_near)
            out[2, 3] = -(z_far * z_near) / (z_far - z_near)
            return out
        if convention == CameraConvention.FULGUR_FINITE_REVERSED_Z:
            p22, p23 = float(proj[2, 2]), float(proj[2, 3])
            if p22 > 1e-12 and p23 > 0.0:
                z_near, z_far = p23 / (1.0 + p22), p23 / p22
                if z_far > z_near > 0.0:
                    out[2, 2] = -z_far / (z_far - z_near)
                    out[2, 3] = -(z_far * z_near) / (z_far - z_near)
            return out
        return out

    @staticmethod
    def to_opengl(proj: np.ndarray, convention: str) -> np.ndarray:
        """Convert a projection matrix to OpenGL convention [-1, 1] z range."""
        out = proj.copy()
        if convention == CameraConvention.OPENGL:
            return out
        if convention == CameraConvention.VULKAN_RH_ZO:
            if float(out[1, 1]) < 0.0:
                out[1, :] = -out[1, :]
            out[2, 2] = 2.0 * proj[2, 2] + 1.0
            out[2, 3] = 2.0 * proj[2, 3]
            return out
        if convention == CameraConvention.FULGUR_INF_REVERSED_Z:
            if float(out[1, 1]) < 0.0:
                out[1, :] = -out[1, :]
            z_near = float(proj[2, 3])
            z_far = 10000.0 * max(z_near, 1e-7)
            out[2, 2] = -(z_far + z_near) / (z_far - z_near)
            out[2, 3] = -2.0 * z_far * z_near / (z_far - z_near)
            return out
        if convention == CameraConvention.FULGUR_FINITE_REVERSED_Z:
            if float(out[1, 1]) < 0.0:
                out[1, :] = -out[1, :]
            p22, p23 = float(proj[2, 2]), float(proj[2, 3])
            if p22 > 1e-12 and p23 > 0.0:
                z_near, z_far = p23 / (1.0 + p22), p23 / p22
                if z_far > z_near > 0.0:
                    out[2, 2] = -(z_far + z_near) / (z_far - z_near)
                    out[2, 3] = -2.0 * z_far * z_near / (z_far - z_near)
            return out
        return out


def normalize_fgpp_metadata_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize an FGPP ``metadata.json`` payload from ``fgpp.v1`` or ``fgpp.v1.0``."""
    if not isinstance(raw, dict):
        raise ContractValidationError(
            f"Invalid FGPP metadata payload: expected JSON object, got {type(raw).__name__}.",
            agent_fix_hint="Provide a valid FGPP metadata.json dictionary.",
        )

    schema_version = raw.get("schema_version")
    if schema_version not in (FGPP_SCHEMA_VERSION, "fgpp.v1"):
        raise ContractValidationError(
            f"Unsupported FGPP schema_version: {schema_version!r}. Expected {FGPP_SCHEMA_VERSION!r}.",
            agent_fix_hint=f"Ensure metadata.json specifies schema_version='{FGPP_SCHEMA_VERSION}'.",
        )

    frames_raw = raw.get("frames", [])
    if not isinstance(frames_raw, list):
        raise ContractValidationError(
            f"Invalid FGPP 'frames' entry: expected list, got {type(frames_raw).__name__}.",
            agent_fix_hint="Regenerate metadata.json with a list under 'frames'.",
        )

    norm: dict[str, Any] = dict(raw)
    if schema_version == "fgpp.v1":
        norm.setdefault("original_schema_version", "fgpp.v1")
    norm["schema_version"] = FGPP_SCHEMA_VERSION
    norm.setdefault("fps", 24.0)
    norm.setdefault("scene_id", "")

    if "num_frames" not in norm and "total_frames" not in norm:
        norm["num_frames"] = len(frames_raw)
        norm["total_frames"] = len(frames_raw)
    elif "num_frames" in norm and "total_frames" not in norm:
        norm["total_frames"] = norm["num_frames"]
    elif "total_frames" in norm and "num_frames" not in norm:
        norm["num_frames"] = norm["total_frames"]

    norm_frames: list[dict[str, Any]] = []
    for idx, fr_raw in enumerate(frames_raw):
        if not isinstance(fr_raw, dict):
            raise ContractValidationError(
                f"Invalid FGPP frame record at index {idx}: expected object.",
                agent_fix_hint="Ensure every item in metadata['frames'] is a JSON object.",
            )
        fr = dict(fr_raw)
        fr_idx = int(fr.get("frame_index", idx))
        fr.setdefault("frame_index", fr_idx)
        fr.setdefault("is_physical_anchor", fr_idx % 48 == 0)

        if "view_matrix_col_major" not in fr and "world_to_camera" in fr:
            wtc = fr["world_to_camera"]
            if not isinstance(wtc, (list, tuple)) or len(wtc) != 16:
                raise ContractValidationError(
                    f"Frame {fr_idx}: 'world_to_camera' must have 16 elements.",
                    agent_fix_hint="Export a row-major 4x4 matrix with 16 floats in 'world_to_camera'.",
                )
            fr["view_matrix_col_major"] = (
                np.asarray(wtc, dtype=np.float64).reshape(4, 4).T.reshape(-1).tolist()
            )

        if "proj_matrix_col_major" not in fr and "projection_matrix" in fr:
            pm = fr["projection_matrix"]
            if not isinstance(pm, (list, tuple)) or len(pm) != 16:
                raise ContractValidationError(
                    f"Frame {fr_idx}: 'projection_matrix' must have 16 elements.",
                    agent_fix_hint="Export a row-major 4x4 matrix with 16 floats in 'projection_matrix'.",
                )
            fr["proj_matrix_col_major"] = (
                np.asarray(pm, dtype=np.float64).reshape(4, 4).T.reshape(-1).tolist()
            )

        if "fov_y_deg" not in fr:
            fov_val = fr.get("fov_degrees", fr.get("fov_deg"))
            if fov_val is None:
                pm_flat = fr.get("proj_matrix_col_major") or fr.get("projection_matrix")
                if isinstance(pm_flat, (list, tuple)) and len(pm_flat) == 16:
                    sy = abs(float(pm_flat[5]))
                    if sy > 1e-8 and math.isfinite(sy):
                        fov_val = 2.0 * math.degrees(math.atan(1.0 / sy))
            if fov_val is not None:
                fr["fov_y_deg"] = float(fov_val)

        norm_frames.append(fr)

    norm["frames"] = norm_frames

    if "resolution" not in norm:
        w = int(norm.get("width", 0) or 0)
        h = int(norm.get("height", 0) or 0)
        if (w <= 0 or h <= 0) and norm_frames:
            w = int(norm_frames[0].get("width", 0) or 0)
            h = int(norm_frames[0].get("height", 0) or 0)
        norm["resolution"] = [w, h]

    return norm


def _validate_view_matrix_so3(view_row: np.ndarray, frame_id: int | str) -> None:
    """Validate that a 4x4 view matrix has valid SO(3) rotation and [0,0,0,1] bottom row."""
    if view_row.shape != (4, 4):
        return
    if not np.all(np.isfinite(view_row)):
        raise ContractValidationError(
            f"Frame {frame_id}: view_matrix contains NaN or Inf values.",
            agent_fix_hint="Ensure all view_matrix elements are finite numbers.",
        )
    if not np.allclose(view_row[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
        raise ContractValidationError(
            f"Frame {frame_id}: bottom row of view_matrix {view_row[3]} deviates from [0, 0, 0, 1].",
            agent_fix_hint="Ensure view_matrix has homogeneous last row [0, 0, 0, 1].",
        )
    r_mat = view_row[:3, :3]
    det = float(np.linalg.det(r_mat))
    if abs(det - 1.0) > 1e-5:
        raise ContractValidationError(
            f"Frame {frame_id}: rotation determinant {det:.6f} deviates from 1.0 by more than 1e-5.",
            agent_fix_hint="Ensure camera rotation is a proper orthogonal matrix with det(R) = +1.0.",
        )
    ortho_err = float(np.linalg.norm(r_mat.T @ r_mat - np.eye(3)))
    if ortho_err > 1e-5:
        raise ContractValidationError(
            f"Frame {frame_id}: rotation matrix orthogonality error ||R^T R - I||_F = {ortho_err:.6e} > 1e-5.",
            agent_fix_hint="Ensure camera rotation matrix R satisfies R^T R = I.",
        )


def extract_intrinsics_from_proj_row(
    proj_row: np.ndarray,
    width: int,
    height: int,
    *,
    default_fov_deg: float = 60.0,
) -> tuple[float, float, float, float, float]:
    """Recover pinhole ``(fx, fy, cx, cy, fov_y_deg)`` from a 4x4 row-major projection matrix."""
    fov_deg = float(default_fov_deg) if default_fov_deg > 0 else 60.0
    half_rad = math.radians(fov_deg) * 0.5
    fy = (float(height) * 0.5) / max(math.tan(half_rad), 1e-8) if height > 0 else 0.0
    fx = fy
    cx = float(width) * 0.5 if width > 0 else 0.0
    cy = float(height) * 0.5 if height > 0 else 0.0

    p00, p11, p02, p12 = (
        float(proj_row[0, 0]),
        float(proj_row[1, 1]),
        float(proj_row[0, 2]),
        float(proj_row[1, 2]),
    )
    if abs(p00) > 1e-8 and math.isfinite(p00) and width > 0:
        fx = abs(p00) * float(width) * 0.5
        if math.isfinite(p02):
            cx = (1.0 - p02) * float(width) * 0.5
    if abs(p11) > 1e-8 and math.isfinite(p11) and height > 0:
        fy = abs(p11) * float(height) * 0.5
        fov_deg = math.degrees(2.0 * math.atan(float(height) / (2.0 * fy)))
        if math.isfinite(p12):
            cy = ((1.0 - p12) if p11 < 0.0 else (1.0 + p12)) * float(height) * 0.5

    return fx, fy, cx, cy, fov_deg
