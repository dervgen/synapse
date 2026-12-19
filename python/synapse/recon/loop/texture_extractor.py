# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""UV texture extraction, seam repair, and OpenPBR packing (RFC 0062 §4.3).

Provides utilities for extracting PBR texture maps from optimised material
results, baking tangent-space UV normal maps from world-space normals, and
packing them into a standard OpenPBR-compatible texture set.

The ``compute_tv_gradient`` function implements a *symmetric divergence*
total-variation gradient that sums to exactly zero across the UV domain
(conservation).  It is public so that the optimizer and unit tests can
share a single canonical implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from synapse.bridge.aether_classical_ops import (
    native_bake_high_to_low_pbr,
    native_compute_mikktspace_tangents,
)


@dataclass
class PBRTextureSet:
    """Extracted PBR texture set.

    Attributes:
        albedo: Base colour map, ``(R, R, 3)`` float32 linear sRGB.
        normal: Normal map, ``(R, R, 3)`` float32 tangent-space.
        roughness: Roughness map, ``(R, R)`` float32.
        metallic: Metallic map, ``(R, R)`` float32.
        resolution: Texture resolution (width = height).
    """

    albedo: np.ndarray
    normal: np.ndarray
    roughness: np.ndarray
    metallic: np.ndarray
    resolution: int = 256


# ---------------------------------------------------------------------------
# Public: symmetric divergence TV gradient
# ---------------------------------------------------------------------------


def compute_tv_gradient(img: np.ndarray) -> np.ndarray:
    """Compute the symmetric divergence TV gradient for a 2-D image.

    For isotropic (L2) total variation the gradient at pixel ``(i, j)`` is
    the *negative divergence* of the normalised gradient field.  Using
    un-normalised TV, this reduces to the discrete Laplacian-like operator::

        div_x = (a[i,j] - a[i,j-1]) + (a[i,j] - a[i,j+1])
        div_y = (a[i,j] - a[i-1,j]) + (a[i,j] - a[i+1,j])

    Implemented via forward differences with symmetric scatter so that the
    global sum of the gradient is **exactly zero** (conservation / zero-sum).

    Args:
        img: ``(H, W, C)`` float image (any dtype convertible to float64).

    Returns:
        ``(H, W, C)`` float64 TV gradient with ``grad.sum() ≈ 0``.
    """
    alb_f64 = np.asarray(img, dtype=np.float64)
    tv_grad = np.zeros_like(alb_f64, dtype=np.float64)

    # Vertical (row) axis — forward differences along axis 0
    dy_fwd = alb_f64[:-1, :, :] - alb_f64[1:, :, :]
    tv_grad[:-1, :, :] += dy_fwd  # positive at source
    tv_grad[1:, :, :] -= dy_fwd  # negative at destination

    # Horizontal (column) axis — forward differences along axis 1
    dx_fwd = alb_f64[:, :-1, :] - alb_f64[:, 1:, :]
    tv_grad[:, :-1, :] += dx_fwd  # positive at source
    tv_grad[:, 1:, :] -= dx_fwd  # negative at destination

    return tv_grad


# ---------------------------------------------------------------------------
# UV normal map baking
# ---------------------------------------------------------------------------


def bake_uv_normal_map(
    world_normals: np.ndarray,
    uv_coords: np.ndarray,
    resolution: int = 256,
    *,
    low_vertices: np.ndarray | None = None,
    low_faces: np.ndarray | None = None,
    low_uvs: np.ndarray | None = None,
    high_vertices: np.ndarray | None = None,
    high_faces: np.ndarray | None = None,
    high_normals: np.ndarray | None = None,
    strict_native: bool = False,
) -> np.ndarray:
    """Bake world-space normals into a MikkTSpace-aligned tangent-space UV normal map.

    When low/high mesh geometry is provided and ``aether_geo>=0.23.1`` is installed,
    delegates directly to C++20 ``MeshBaker`` Cage + ``MikkTSpace`` baking
    (``use_mikktspace_tangents=True``, PLAN-0239 ``G239-10``).
    """
    if (
        low_vertices is not None
        and low_faces is not None
        and low_uvs is not None
        and high_vertices is not None
        and high_faces is not None
    ):
        baked = native_bake_high_to_low_pbr(
            low_vertices,
            low_faces,
            low_uvs,
            high_vertices,
            high_faces,
            high_normals=high_normals,
            resolution=resolution,
            use_mikktspace_tangents=True,
        )
        if baked is not None and "tangent_normal" in baked:
            # aether_geo encodes tangent normals in [0, 1]; convert to [-1, 1] unit vectors
            tn = baked["tangent_normal"].astype(np.float32) * 2.0 - 1.0
            tn_norm = np.linalg.norm(tn, axis=-1, keepdims=True)
            tn = tn / np.maximum(tn_norm, 1e-8)
            cov = baked.get("coverage")
            if cov is not None:
                tn[cov <= 0.5] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            res_tn: np.ndarray = np.asarray(tn, dtype=np.float32)
            return res_tn
        if strict_native:
            from synapse.errors import BackendUnavailableError

            raise BackendUnavailableError(
                "strict_native=True bake_uv_normal_map requires native aether_geo MeshBaker.",
                agent_fix_hint="Build aether_geo via 'just build-native' or disable strict_native.",
            )
    elif strict_native:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "strict_native=True bake_uv_normal_map requires low/high mesh geometry and native aether_geo.",
            agent_fix_hint="Provide low/high mesh buffers with aether_geo or disable strict_native.",
        )
    # Promote to 4-D if single-view
    if world_normals.ndim == 3:
        world_normals = world_normals[np.newaxis, ...]
    if uv_coords.ndim == 3:
        uv_coords = uv_coords[np.newaxis, ...]

    n_views = world_normals.shape[0]

    # Accumulation buffers
    accum_normal = np.zeros((resolution, resolution, 3), dtype=np.float64)
    accum_weight = np.zeros((resolution, resolution), dtype=np.float64)

    for v in range(n_views):
        uv = uv_coords[v].astype(np.float64)
        tx = np.clip(
            (uv[..., 0] * (resolution - 1)).astype(np.intp),
            0,
            resolution - 1,
        )
        ty = np.clip(
            (uv[..., 1] * (resolution - 1)).astype(np.intp),
            0,
            resolution - 1,
        )
        wn = world_normals[v].astype(np.float64)

        # Strip [0,0,0] background pixels — these carry no geometry info
        # and would bias the accumulated normals toward zero.
        pixel_energy = np.sum(wn**2, axis=-1)
        fg_mask = pixel_energy > 1e-6

        flat_idx_all = ty.ravel() * resolution + tx.ravel()
        wn_flat_all = wn.reshape(-1, 3)
        fg_flat = fg_mask.ravel()

        # Only accumulate foreground pixels
        flat_idx = flat_idx_all[fg_flat]
        wn_flat = wn_flat_all[fg_flat]

        accum_flat = accum_normal.reshape(-1, 3)
        weight_flat = accum_weight.reshape(-1)
        for c in range(3):
            np.add.at(accum_flat[:, c], flat_idx, wn_flat[:, c])
        np.add.at(weight_flat, flat_idx, np.ones(flat_idx.shape[0]))

    # Normalise accumulated normals
    valid = accum_weight > 0.5
    for c in range(3):
        accum_normal[:, :, c][valid] /= accum_weight[valid]

    # Re-normalise to unit length
    norms = np.linalg.norm(accum_normal, axis=-1, keepdims=True)
    norms = np.maximum(norms, 1e-8)
    accum_normal /= norms

    # Convert to tangent-space: approximate tangent frame from UV finite
    # differences.  For a flat surface the world-space Z maps directly to
    # tangent-space Z, so the conversion is simply the identity for planar
    # geometry.  For general surfaces we compute a per-texel tangent frame
    # from the UV gradient of the accumulated world-space position.
    #
    # Since we only have normals (not positions), we use the convention
    # that tangent-space = [right, up, normal] where right ≈ [1,0,0],
    # up ≈ [0,1,0] in object space and construct the tangent frame via
    # Gram–Schmidt orthonormalisation.
    tangent_map = _world_to_mikktspace_uv_tangent(
        accum_normal,
        low_vertices=low_vertices,
        low_faces=low_faces,
        low_uvs=low_uvs,
    )

    # Set uncovered texels to flat normal [0, 0, 1]
    tangent_map[~valid] = np.array([0.0, 0.0, 1.0])

    return tangent_map.astype(np.float32)


def _world_to_mikktspace_uv_tangent(
    normals: np.ndarray,
    *,
    low_vertices: np.ndarray | None = None,
    low_faces: np.ndarray | None = None,
    low_uvs: np.ndarray | None = None,
    strict_native: bool = False,
) -> np.ndarray:
    """Project world-space normals into a UV-aligned MikkTSpace ``(T, B, N)`` frame.

    When mesh geometry is available, queries C++20 ``aether_geo.compute_mikktspace_tangents``
    for exact vertex ``(T, sign)`` frames; otherwise aligns ``T`` with ``+U`` and ``B`` with
    ``+V`` via Gram-Schmidt orthogonalization against the smoothed macro normal ``N_base``
    (eliminating arbitrary UV-unaligned orthonormal basis drift).
    """
    h, w, _ = normals.shape
    n = normals

    pad = 4
    n_padded = np.pad(n, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    kernel_size = 2 * pad + 1
    n_base = np.zeros_like(n)
    for dy in range(-pad, pad + 1):
        for dx in range(-pad, pad + 1):
            n_base += n_padded[pad + dy : pad + dy + h, pad + dx : pad + dx + w]
    n_base /= float(kernel_size * kernel_size)
    n_base = n_base / np.maximum(np.linalg.norm(n_base, axis=-1, keepdims=True), 1e-8)

    if low_vertices is not None and low_faces is not None and low_uvs is not None:
        lv = np.asarray(low_vertices, dtype=np.float64)
        lf = np.asarray(low_faces, dtype=np.int32)
        lu = np.asarray(low_uvs, dtype=np.float64)
        # Compute real area-weighted vertex normals (never hardcoded [0, 0, 1])
        v_nrm = np.zeros_like(lv, dtype=np.float64)
        if len(lf) > 0:
            e1 = lv[lf[:, 1]] - lv[lf[:, 0]]
            e2 = lv[lf[:, 2]] - lv[lf[:, 0]]
            fn = np.cross(e1, e2)
            for corner in range(3):
                np.add.at(v_nrm, lf[:, corner], fn)
        n_len = np.linalg.norm(v_nrm, axis=-1, keepdims=True)
        v_nrm = np.where(n_len > 1e-12, v_nrm / np.maximum(n_len, 1e-12), np.array([0.0, 0.0, 1.0]))
        mikk = native_compute_mikktspace_tangents(lv, v_nrm, lu, lf)
        if mikk is not None and len(mikk["tangents"]) > 0:
            # Splat per-vertex MikkTSpace (T, sign, N) frames into UV texels instead of global averaging
            t_grid = np.zeros((h, w, 3), dtype=np.float64)
            b_grid = np.zeros((h, w, 3), dtype=np.float64)
            w_grid = np.zeros((h, w), dtype=np.float64)
            m_uv = np.asarray(mikk["uvs"], dtype=np.float64)
            m_tan = np.asarray(mikk["tangents"], dtype=np.float64)
            m_nrm = np.asarray(mikk["normals"], dtype=np.float64)
            tx = np.clip(np.rint(m_uv[:, 0] * (w - 1)).astype(np.intp), 0, w - 1)
            ty = np.clip(np.rint(m_uv[:, 1] * (h - 1)).astype(np.intp), 0, h - 1)
            m_bitan = np.cross(m_nrm, m_tan[:, :3]) * m_tan[:, 3:4]
            for c in range(3):
                np.add.at(t_grid[:, :, c], (ty, tx), m_tan[:, c])
                np.add.at(b_grid[:, :, c], (ty, tx), m_bitan[:, c])
            np.add.at(w_grid, (ty, tx), 1.0)
            has_mikk = w_grid > 0.0
            if np.any(has_mikk):
                t_grid[has_mikk] /= w_grid[has_mikk, None]
                b_grid[has_mikk] /= w_grid[has_mikk, None]
                t_norm = np.linalg.norm(t_grid, axis=-1, keepdims=True)
                b_norm = np.linalg.norm(b_grid, axis=-1, keepdims=True)
                valid_tb = has_mikk & (t_norm[..., 0] > 1e-6) & (b_norm[..., 0] > 1e-6)
                t_grid = np.where(valid_tb[..., None], t_grid / np.maximum(t_norm, 1e-8), 0.0)
                b_grid = np.where(valid_tb[..., None], b_grid / np.maximum(b_norm, 1e-8), 0.0)
                # Build fallback basis for uncovered UV texels, override covered texels with MikkTSpace
                alt_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                u_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                dot_u = np.sum(n_base * u_ref[None, None, :], axis=-1, keepdims=True)
                ref_vec = np.where(
                    np.abs(dot_u) > 0.98, alt_ref[None, None, :], u_ref[None, None, :]
                )
                fb_t = ref_vec - np.sum(ref_vec * n_base, axis=-1, keepdims=True) * n_base
                fb_t /= np.maximum(np.linalg.norm(fb_t, axis=-1, keepdims=True), 1e-8)
                fb_b = np.cross(n_base, fb_t)
                fb_b /= np.maximum(np.linalg.norm(fb_b, axis=-1, keepdims=True), 1e-8)
                tangent = np.where(valid_tb[..., None], t_grid, fb_t)
                bitangent = np.where(valid_tb[..., None], b_grid, fb_b)
                ts_x = np.sum(n * tangent, axis=-1)
                ts_y = np.sum(n * bitangent, axis=-1)
                ts_z = np.sum(n * n_base, axis=-1)
                result = np.stack([ts_x, ts_y, ts_z], axis=-1)
                result /= np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-8)
                return result
        if strict_native:
            from synapse.errors import BackendUnavailableError

            raise BackendUnavailableError(
                "strict_native=True MikkTSpace tangent projection requires native aether_geo.",
                agent_fix_hint="Build aether_geo via 'just build-native' or disable strict_native.",
            )
    elif strict_native:
        from synapse.errors import BackendUnavailableError

        raise BackendUnavailableError(
            "strict_native=True MikkTSpace tangent projection requires mesh geometry and native aether_geo.",
            agent_fix_hint="Provide low_vertices/low_faces/low_uvs with aether_geo or disable strict_native.",
        )

    # Align T with +U axis (or fallback +Y at poles where N_base is collinear with +U)
    u_ref = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    alt_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    dot_u = np.sum(n_base * u_ref[None, None, :], axis=-1, keepdims=True)
    ref_vec = np.where(np.abs(dot_u) > 0.98, alt_ref[None, None, :], u_ref[None, None, :])
    tangent = ref_vec - np.sum(ref_vec * n_base, axis=-1, keepdims=True) * n_base
    tangent /= np.maximum(np.linalg.norm(tangent, axis=-1, keepdims=True), 1e-8)
    bitangent = np.cross(n_base, tangent)
    bitangent /= np.maximum(np.linalg.norm(bitangent, axis=-1, keepdims=True), 1e-8)

    ts_x = np.sum(n * tangent, axis=-1)
    ts_y = np.sum(n * bitangent, axis=-1)
    ts_z = np.sum(n * n_base, axis=-1)
    result = np.stack([ts_x, ts_y, ts_z], axis=-1)
    result /= np.maximum(np.linalg.norm(result, axis=-1, keepdims=True), 1e-8)
    return result


def extract_and_pack_pbr_textures(
    albedo_map: np.ndarray,
    normal_map: np.ndarray | None = None,
    roughness: float = 0.5,
    metallic: float = 0.0,
    output_dir: str | Path | None = None,
) -> PBRTextureSet:
    """Extract and pack PBR textures from inverse optimisation results.

    Performs UV-space total-variation smoothing on the albedo map and
    constructs a minimal OpenPBR-compatible texture set.

    Args:
        albedo_map: ``(R, R, 3)`` float32 recovered albedo from the
            inverse optimiser.
        normal_map: ``(R, R, 3)`` float32 normal map, or ``None`` to
            generate a flat normal map.
        roughness: Uniform roughness value (default 0.5).
        metallic: Uniform metallic value (default 0.0).
        output_dir: Optional output directory for saving textures as
            NumPy files.

    Returns:
        :class:`PBRTextureSet` with the extracted textures.
    """
    res = albedo_map.shape[0]

    # Seam repair: apply TV smoothing to reduce UV seam artefacts
    albedo = _tv_smooth(np.asarray(albedo_map, dtype=np.float32), iterations=5)
    albedo = np.clip(albedo, 0.0, 1.0)

    # Normal map
    if normal_map is not None:
        normals = np.asarray(normal_map, dtype=np.float32)
    else:
        # Flat normal map (tangent space: [0, 0, 1])
        normals = np.zeros((res, res, 3), dtype=np.float32)
        normals[..., 2] = 1.0

    # Roughness and metallic maps
    rough_map = np.full((res, res), roughness, dtype=np.float32)
    metal_map = np.full((res, res), metallic, dtype=np.float32)

    texture_set = PBRTextureSet(
        albedo=albedo,
        normal=normals,
        roughness=rough_map,
        metallic=metal_map,
        resolution=res,
    )

    # Save if output directory provided
    if output_dir is not None:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(str(out / "albedo.npy"), albedo)
        np.save(str(out / "normal.npy"), normals)
        np.save(str(out / "roughness.npy"), rough_map)
        np.save(str(out / "metallic.npy"), metal_map)

    return texture_set


def _tv_smooth(
    img: np.ndarray,
    iterations: int = 5,
    weight: float = 0.1,
) -> np.ndarray:
    """Apply total-variation smoothing (Chambolle-like denoising).

    Uses the canonical :func:`compute_tv_gradient` for the TV gradient
    computation.
    """
    result = img.copy()
    for _ in range(iterations):
        grad = compute_tv_gradient(result)
        result = result - weight * grad.astype(np.float32)
    return np.asarray(result)
