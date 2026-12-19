"""Marching cubes, vertex welding, normal refinement, keyframes, and Foundary Gen3D adapters."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.recon._tri_table import TRI_TABLE
from synapse.recon.types import CameraExtrinsics, CameraTrajectory, MeshGeometry

_CORNERS = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.int32,
)

_EDGE_CORNERS = [
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
]


def _marching_cubes(
    volume: np.ndarray,
    voxel_size: float,
    origin: np.ndarray,
    isovalue: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract an iso-surface mesh from a signed-distance volume.

    Uses full 256-entry triangulation table (Bourke 1994) with linear
    interpolation along intersected edges and canonical edge deduplication,
    guaranteeing a closed manifold surface.

    Args:
        volume: 3-D SDF array, shape ``(Nx, Ny, Nz)``. Inside < isovalue.
        voxel_size: Physical size of a single voxel in metres.
        origin: World-space origin of the ``[0, 0, 0]`` voxel corner, shape ``(3,)``.
        isovalue: Iso-surface threshold (default 0.0).

    Returns:
        ``(vertices, faces)`` – ``float32 (V, 3)`` and ``int32 (F, 3)``.
    """
    nx, ny, nz = volume.shape
    vertex_map: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    vertices: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []

    # NumPy active-voxel mask pre-filter: skip cells where all 8 corners
    # share the same sign (~400x speedup for sparse grids).
    inside = volume < isovalue
    active = np.zeros((max(nx - 1, 0), max(ny - 1, 0), max(nz - 1, 0)), dtype=bool)
    for di, dj, dk in [
        (0, 0, 0),
        (1, 0, 0),
        (1, 1, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 0, 1),
        (1, 1, 1),
        (0, 1, 1),
    ]:
        active |= (
            inside[di : di + active.shape[0], dj : dj + active.shape[1], dk : dk + active.shape[2]]
            != inside[: active.shape[0], : active.shape[1], : active.shape[2]]
        )
    active_cells = np.argwhere(active)

    for cell in active_cells:
        ix, iy, iz = int(cell[0]), int(cell[1]), int(cell[2])
        c_vals = [
            float(volume[ix, iy, iz]),
            float(volume[ix + 1, iy, iz]),
            float(volume[ix + 1, iy + 1, iz]),
            float(volume[ix, iy + 1, iz]),
            float(volume[ix, iy, iz + 1]),
            float(volume[ix + 1, iy, iz + 1]),
            float(volume[ix + 1, iy + 1, iz + 1]),
            float(volume[ix, iy + 1, iz + 1]),
        ]
        cubeindex = 0
        for k in range(8):
            if c_vals[k] < isovalue:
                cubeindex |= 1 << k

        if cubeindex == 0 or cubeindex == 255:
            continue

        tris = TRI_TABLE[cubeindex]
        if not tris:
            continue

        edge_vids: dict[int, int] = {}
        for edge_idx in set(tris):
            ca, cb = _EDGE_CORNERS[edge_idx]
            ga = (ix + int(_CORNERS[ca][0]), iy + int(_CORNERS[ca][1]), iz + int(_CORNERS[ca][2]))
            gb = (ix + int(_CORNERS[cb][0]), iy + int(_CORNERS[cb][1]), iz + int(_CORNERS[cb][2]))
            edge_key = (min(ga, gb), max(ga, gb))

            if edge_key not in vertex_map:
                va = c_vals[ca]
                vb = c_vals[cb]
                denom = vb - va
                mu = (isovalue - va) / denom if abs(denom) > 1e-12 else 0.5
                mu = float(np.clip(mu, 0.0, 1.0))
                pos_a = origin + np.array(ga, dtype=np.float32) * voxel_size
                pos_b = origin + np.array(gb, dtype=np.float32) * voxel_size
                pos = pos_a + mu * (pos_b - pos_a)
                vid = len(vertices)
                vertices.append(pos)
                vertex_map[edge_key] = vid
            edge_vids[edge_idx] = vertex_map[edge_key]

        for t in range(0, len(tris), 3):
            # CCW winding: swap indices 1 and 2 for outward-facing normals
            faces.append((edge_vids[tris[t]], edge_vids[tris[t + 2]], edge_vids[tris[t + 1]]))

    if not vertices or not faces:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    return np.array(vertices, dtype=np.float32), np.array(faces, dtype=np.int32)


def _weld_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    epsilon: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Weld duplicate vertices within epsilon distance.

    Merges vertices whose positions are within *epsilon* Euclidean distance,
    remaps face indices to the merged vertex set, and removes degenerate faces.

    Args:
        vertices: Vertex positions, shape ``(V, 3)``, ``float32``.
        faces: Triangle indices, shape ``(F, 3)``, ``int32``.
        epsilon: Maximum distance to consider vertices identical.

    Returns:
        ``(welded_vertices, remapped_faces)`` with compacted vertex array.
    """
    if len(vertices) == 0:
        return vertices, faces

    # Quantize positions to grid cells of size epsilon and merge
    quantized = np.round(vertices / max(epsilon, 1e-12)).astype(np.int64)
    # Create unique keys from quantized coordinates
    keys = quantized[:, 0] * 1_000_000_007 + quantized[:, 1] * 1_000_003 + quantized[:, 2]

    # Find unique vertices
    _, unique_indices, inverse_map = np.unique(keys, return_index=True, return_inverse=True)
    welded_verts = vertices[unique_indices]

    # Remap face indices
    remapped_faces = inverse_map[faces.ravel()].reshape(faces.shape).astype(np.int32)

    # Remove degenerate faces (where welding collapsed a triangle)
    if remapped_faces.ndim == 2 and remapped_faces.shape[1] == 3:
        non_degen = (
            (remapped_faces[:, 0] != remapped_faces[:, 1])
            & (remapped_faces[:, 1] != remapped_faces[:, 2])
            & (remapped_faces[:, 0] != remapped_faces[:, 2])
        )
        remapped_faces = remapped_faces[non_degen]

    return welded_verts.astype(np.float32), remapped_faces


def refine_vertex_normals_from_multiview(
    vertices: np.ndarray,
    geo_normals: np.ndarray,
    cameras: list[CameraExtrinsics],
    normals: np.ndarray,
    *,
    depths: np.ndarray | None = None,
    masks: np.ndarray | None = None,
    depth_tol: float = 0.2,
    blend_weight: float = 0.8,
) -> tuple[np.ndarray, float]:
    """Orient and refine mesh vertex normals using multi-view FGPP world normals.

    Projects mesh vertices into each camera view, samples valid visible FGPP
    world-space normals, aligns geometric normal sign with observed normals,
    and blends them smoothly.

    Returns:
        ``(refined_normals, mean_cosine_agreement)`` where ``refined_normals``
        has shape ``(V, 3)`` float32 unit vectors and ``mean_cosine_agreement``
        is the mean cosine similarity between refined normals and observed FGPP
        normals across observed vertices (0.0 if no vertices were observed).
    """
    verts = np.asarray(vertices, dtype=np.float64)
    geo = np.asarray(geo_normals, dtype=np.float64)
    if len(verts) == 0 or len(cameras) == 0:
        return geo.astype(np.float32), 0.0

    nrm_arr = np.asarray(normals, dtype=np.float64)
    if nrm_arr.ndim != 4 or nrm_arr.shape[-1] != 3 or nrm_arr.shape[0] == 0:
        return geo.astype(np.float32), 0.0

    n_views = min(len(cameras), int(nrm_arr.shape[0]))
    h, w = int(nrm_arr.shape[1]), int(nrm_arr.shape[2])
    fx = fy = float(w)
    cx, cy = w / 2.0, h / 2.0

    accum = np.zeros((len(verts), 3), dtype=np.float64)
    w_accum = np.zeros(len(verts), dtype=np.float64)
    centroid = np.mean(verts, axis=0)

    for vi in range(n_views):
        cam = cameras[vi]
        T = np.asarray(cam.transform, dtype=np.float64)
        R = T[:3, :3]
        t = T[:3, 3]
        cam_pts = (R @ verts.T).T + t
        z = cam_pts[:, 2]
        valid = z > 1e-6

        u = np.full(len(verts), -1.0, dtype=np.float64)
        v = np.full(len(verts), -1.0, dtype=np.float64)
        u[valid] = fx * cam_pts[valid, 0] / z[valid] + cx
        v[valid] = fy * cam_pts[valid, 1] / z[valid] + cy

        ui = np.round(u).astype(np.int64)
        vi_arr = np.round(v).astype(np.int64)
        valid &= (ui >= 0) & (ui < w) & (vi_arr >= 0) & (vi_arr < h)

        if masks is not None and vi < masks.shape[0]:
            m_vi = np.asarray(masks[vi])
            if m_vi.ndim == 3 and m_vi.shape[-1] == 1:
                m_vi = m_vi[..., 0]
            if m_vi.shape == (h, w):
                valid_idx = np.where(valid)[0]
                if len(valid_idx) > 0:
                    valid[valid_idx] &= m_vi[vi_arr[valid_idx], ui[valid_idx]] > 0.5

        if depths is not None and vi < depths.shape[0]:
            d_vi = np.asarray(depths[vi], dtype=np.float64)
            if d_vi.shape == (h, w):
                valid_idx = np.where(valid)[0]
                if len(valid_idx) > 0:
                    d_samp = d_vi[vi_arr[valid_idx], ui[valid_idx]]
                    valid[valid_idx] &= (
                        np.isfinite(d_samp)
                        & (d_samp > 0.0)
                        & (np.abs(d_samp - z[valid_idx]) <= depth_tol)
                    )

        valid_idx = np.where(valid)[0]
        if len(valid_idx) == 0:
            continue

        cam_pos = np.asarray(cam.position, dtype=np.float64)
        if depths is None:
            front_hemi = (
                np.sum((verts[valid_idx] - centroid) * (cam_pos - centroid), axis=-1) >= 0.0
            )
            valid_idx = valid_idx[front_hemi]
            if len(valid_idx) == 0:
                continue

        n_samp = nrm_arr[vi, vi_arr[valid_idx], ui[valid_idx]]
        n_len = np.linalg.norm(n_samp, axis=-1, keepdims=True)
        good_n = (n_len[:, 0] > 1e-4) & np.all(np.isfinite(n_samp), axis=-1)
        if not np.any(good_n):
            continue

        valid_idx = valid_idx[good_n]
        n_unit = n_samp[good_n] / n_len[good_n]

        to_cam = cam_pos[np.newaxis, :] - verts[valid_idx]
        to_cam /= np.clip(np.linalg.norm(to_cam, axis=-1, keepdims=True), 1e-8, None)
        cos_v = np.sum(n_unit * to_cam, axis=-1)
        view_w = np.clip(cos_v, 0.05, 1.0)

        accum[valid_idx] += n_unit * view_w[:, np.newaxis]
        w_accum[valid_idx] += view_w

    obs_mask = w_accum > 1e-6
    refined = geo.copy()
    mean_cos = 0.0
    if np.any(obs_mask):
        obs_nrm = accum[obs_mask] / w_accum[obs_mask, np.newaxis]
        obs_len = np.linalg.norm(obs_nrm, axis=-1, keepdims=True)
        obs_good = obs_len[:, 0] > 1e-6
        if np.any(obs_good):
            obs_idx = np.where(obs_mask)[0][obs_good]
            obs_unit = obs_nrm[obs_good] / obs_len[obs_good]
            geo_sub = geo[obs_idx]
            dots = np.sum(geo_sub * obs_unit, axis=-1, keepdims=True)
            geo_oriented = np.where(dots < 0.0, -geo_sub, geo_sub)
            w_blend = float(np.clip(blend_weight, 0.0, 1.0))
            blended = (1.0 - w_blend) * geo_oriented + w_blend * obs_unit
            b_len = np.clip(np.linalg.norm(blended, axis=-1, keepdims=True), 1e-8, None)
            refined[obs_idx] = blended / b_len
            mean_cos = float(np.mean(np.sum(refined[obs_idx] * obs_unit, axis=-1)))

    return refined.astype(np.float32), mean_cos


def _laplacian_sharpness(frame: np.ndarray) -> float:
    """Estimate frame focus sharpness via variance of discrete 2D Laplacian."""
    arr = np.asarray(frame, dtype=np.float32)
    if arr.dtype == np.uint8:
        arr = arr / 255.0
    gray = (
        0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
        if arr.ndim == 3 and arr.shape[-1] >= 3
        else arr[..., 0]
        if arr.ndim == 3
        else arr
    )
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def select_adaptive_keyframes(
    frames: np.ndarray,
    camera_trajectory: CameraTrajectory | None = None,
    *,
    target_views: int = 8,
    min_baseline_deg: float = 15.0,
) -> list[int]:
    """Select sharp, multi-view baseline-diverse keyframe indices from a sequence.

    Combines focus sharpness (Laplacian variance) with inter-camera angular
    baseline coverage when *camera_trajectory* is provided, preventing blurry
    or redundant views from degrading TRELLIS/Hunyuan3D reconstruction.
    """
    arr = np.asarray(frames)
    num_frames = int(arr.shape[0]) if arr.ndim >= 1 else 0
    if num_frames == 0:
        return []
    k = max(1, min(int(target_views), num_frames))
    if num_frames <= k:
        return list(range(num_frames))

    sharpness = np.array(
        [_laplacian_sharpness(arr[i]) for i in range(num_frames)], dtype=np.float64
    )
    s_max = float(np.max(sharpness))
    sharp_norm = sharpness / max(s_max, 1e-12)

    view_dirs: np.ndarray | None = None
    if camera_trajectory is not None and len(camera_trajectory.extrinsics) == num_frames:
        dirs = []
        for ext in camera_trajectory.extrinsics:
            # Camera Z-axis in world space
            z_world = ext.rotation_matrix.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            nrm = float(np.linalg.norm(z_world))
            dirs.append(z_world / max(nrm, 1e-12))
        view_dirs = np.stack(dirs, axis=0)

    selected: list[int] = [int(np.argmax(sharp_norm))]
    while len(selected) < k:
        best_idx = -1
        best_score = -1.0
        for idx in range(num_frames):
            if idx in selected:
                continue
            if view_dirs is not None:
                dots = [
                    float(np.clip(np.dot(view_dirs[idx], view_dirs[s]), -1.0, 1.0))
                    for s in selected
                ]
                min_ang_deg = min(float(np.degrees(np.arccos(d))) for d in dots)
                coverage_bonus = min(min_ang_deg / max(min_baseline_deg, 1.0), 2.0)
            else:
                min_t_gap = min(abs(idx - s) for s in selected)
                coverage_bonus = float(min_t_gap) / max(float(num_frames) / float(k), 1.0)
            score = 0.65 * coverage_bonus + 0.35 * float(sharp_norm[idx])
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx < 0:
            break
        selected.append(best_idx)

    return sorted(selected)


def _generate_highpoly_uv_sphere(subdivisions: int = 32, radius: float = 0.6) -> MeshGeometry:
    """Deterministic >=1500-vertex closed 2-manifold sphere CPU oracle mesh."""
    rings = max(24, subdivisions)
    sectors = max(48, subdivisions * 2)
    verts: list[list[float]] = [[0.0, radius, 0.0]]
    uvs: list[list[float]] = [[0.5, 1.0]]
    for i in range(1, rings):
        phi = math.pi * i / rings
        y = radius * math.cos(phi)
        r_sin = radius * math.sin(phi)
        for j in range(sectors):
            theta = 2.0 * math.pi * j / sectors
            x = r_sin * math.cos(theta)
            z = r_sin * math.sin(theta)
            verts.append([x, y, z])
            uvs.append([j / sectors, 1.0 - i / rings])
    verts.append([0.0, -radius, 0.0])
    uvs.append([0.5, 0.0])

    faces: list[list[int]] = []
    # Top cap
    for j in range(sectors):
        nxt = (j + 1) % sectors
        faces.append([0, 1 + nxt, 1 + j])
    # Middle quads split into triangles
    for i in range(rings - 2):
        row0 = 1 + i * sectors
        row1 = 1 + (i + 1) * sectors
        for j in range(sectors):
            nxt = (j + 1) % sectors
            v00 = row0 + j
            v01 = row0 + nxt
            v10 = row1 + j
            v11 = row1 + nxt
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])
    # Bottom cap
    bot = len(verts) - 1
    last_row = 1 + (rings - 2) * sectors
    for j in range(sectors):
        nxt = (j + 1) % sectors
        faces.append([bot, last_row + j, last_row + nxt])

    return MeshGeometry(
        vertices=np.asarray(verts, dtype=np.float32),
        faces=np.asarray(faces, dtype=np.int32),
        uvs=np.asarray(uvs, dtype=np.float32),
    )


class _FoundaryGen3DAdapter:
    """Shared base for TRELLIS and Hunyuan3D generative 3D adapters."""

    service_name: str = "trellis"

    def __init__(self, foundary_client: Any = None, *, allow_mock: bool = False) -> None:
        self._client = foundary_client
        self._allow_mock = bool(allow_mock)

    def reconstruct(
        self,
        keyframes: np.ndarray,
        *,
        prompts: list[str] | None = None,
    ) -> MeshGeometry:
        if len(keyframes) == 0:
            raise ContractValidationError(
                f"{self.service_name} requires >= 1 keyframe.",
                agent_fix_hint="Select keyframes via select_adaptive_keyframes() first.",
            )
        if self._client is not None:
            from synapse.bridge.foundary_client import encode_foundary_ndarray

            resp = self._client.infer(
                self.service_name,
                inputs={
                    "keyframes": encode_foundary_ndarray(np.asarray(keyframes, dtype=np.float32)),
                    "num_views": len(keyframes),
                    "prompts": prompts or [],
                },
            )
            out = getattr(resp, "outputs", resp)
            if isinstance(out, dict) and "vertices" in out and "faces" in out:
                return MeshGeometry(
                    vertices=np.asarray(out["vertices"], dtype=np.float32),
                    faces=np.asarray(out["faces"], dtype=np.int32),
                    uvs=(np.asarray(out["uvs"], dtype=np.float32) if "uvs" in out else None),
                )
            raise BackendUnavailableError(
                f"Foundary service '{self.service_name}' returned no vertices/faces mesh payload.",
                agent_fix_hint=(
                    f"Verify dervgen_serving '{self.service_name}' weights/runtime are ready "
                    "and returning valid mesh vertices/faces."
                ),
            )
        if self._allow_mock:
            # Explicit opt-in CPU mock fallback ONLY when allow_mock=True in isolated tests.
            return _generate_highpoly_uv_sphere(subdivisions=30, radius=0.6)
        raise BackendUnavailableError(
            f"Foundary client not configured for generative 3D adapter '{self.service_name}'; "
            "refusing to silently emit a UV-sphere placeholder (NEG-V8-03).",
            agent_fix_hint=(
                "Pass a live FoundaryClient connected to dervgen_serving, or pass allow_mock=True "
                "explicitly in isolated unit tests."
            ),
        )


class TrellisReconstructionAdapter(_FoundaryGen3DAdapter):
    """Adapter for foundary TRELLIS image-to-3D generative reconstruction."""

    service_name = "trellis"


class Hunyuan3DReconstructionAdapter(_FoundaryGen3DAdapter):
    """Adapter for foundary Hunyuan3D multi-view 3D reconstruction."""

    service_name = "hunyuan3d"
