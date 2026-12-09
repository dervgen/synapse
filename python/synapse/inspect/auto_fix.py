"""Deterministic Tier-0/Tier-1 mesh auto-remediation for ``inspect_refine`` (PLAN-M88 PR-M88-05).

Provides :func:`default_mesh_auto_fix` and :func:`build_mesh_auto_fix_callbacks`
so both :func:`synapse.pipeline.stages.inspect.handle_inspect_refine` and
``synapse inspect refine`` execute real geometric remediation (duplicate vertex
welding, degenerate triangle culling, non-manifold edge/vertex cleanup, floating
island pruning, optional hole capping, and volume-guarded Taubin smoothing) via
``@aether//geo`` or ``synapse.recon.geometry`` instead of failing with Exit 50.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.bridge.aether_bridge import get_aether_geo, has_aether_geo
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    NotImplementedStageError,
)
from synapse.inspect.geometry_gate import validate_mesh_geometry
from synapse.recon.geometry.metrics import (
    count_non_manifold_edges,
    count_non_manifold_vertices,
)
from synapse.recon.geometry.topology import find_connected_components, prune_floating_islands
from synapse.recon.geometry.uv import _generate_uvs

MIN_TRIANGLE_AREA = 1e-8
MAX_ASPECT_RATIO = 100.0


def _load_raw_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Parse a Wavefront ``.obj`` preserving raw vertices and triangle faces without auto-stripping."""
    raw_verts: list[list[float]] = []
    raw_faces: list[list[int]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            key = parts[0]
            if key == "v" and len(parts) >= 4:
                raw_verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif key == "f" and len(parts) >= 4:
                poly: list[int] = []
                for token in parts[1:]:
                    vi_raw = int(token.split("/")[0])
                    if vi_raw == 0:
                        raise ContractValidationError(
                            f"OBJ file '{path}' contains invalid 0 vertex index.",
                            agent_fix_hint="OBJ vertex indices must be 1-based or negative relative.",
                        )
                    idx = vi_raw - 1 if vi_raw > 0 else len(raw_verts) + vi_raw
                    if idx < 0 or idx >= len(raw_verts):
                        raise ContractValidationError(
                            f"OBJ file '{path}' has out-of-range vertex index {vi_raw}.",
                            agent_fix_hint="Verify face indices in the OBJ file.",
                        )
                    poly.append(idx)
                for k in range(1, len(poly) - 1):
                    raw_faces.append([poly[0], poly[k], poly[k + 1]])
    verts = (
        np.asarray(raw_verts, dtype=np.float64) if raw_verts else np.zeros((0, 3), dtype=np.float64)
    )
    faces = np.asarray(raw_faces, dtype=np.int64) if raw_faces else np.zeros((0, 3), dtype=np.int64)
    return verts, faces


def _load_mesh_for_remediation(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices ``(V, 3) float64`` and faces ``(F, 3) int64`` from ``.obj``, ``.npz``, or trimesh."""
    if not path.is_file():
        raise AssetNotFoundError(
            f"Mesh file not found for auto-fix: {path}",
            agent_fix_hint="Provide an existing .obj, .npz, .glb, or .ply mesh file.",
        )
    ext = path.suffix.lower()
    if ext == ".obj":
        return _load_raw_obj(path)
    if ext == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "vertices" not in data.files or "faces" not in data.files:
                raise ContractValidationError(
                    f"Mesh archive '{path}' is missing 'vertices' or 'faces'.",
                    agent_fix_hint="Save mesh archives with vertices and faces arrays.",
                )
            return (
                np.asarray(data["vertices"], dtype=np.float64),
                np.asarray(data["faces"], dtype=np.int64),
            )
    try:
        import trimesh

        mesh_obj: Any = trimesh.load(str(path), force="mesh")
        return (
            np.asarray(mesh_obj.vertices, dtype=np.float64),
            np.asarray(mesh_obj.faces, dtype=np.int64),
        )
    except ImportError as exc:
        raise ContractValidationError(
            f"Unsupported mesh format {ext!r} without trimesh installed: {path}",
            agent_fix_hint="Provide a Wavefront .obj mesh or install trimesh>=4.0.0.",
        ) from exc


def _write_remediated_obj(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
) -> Path:
    """Write remediated triangle mesh to Wavefront ``.obj``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = [
        "# Synapse auto-remediated mesh (PR-M88-05)",
        f"# Vertices: {len(vertices)}, Faces: {len(faces)}",
    ]
    for v in vertices:
        lines.append(f"v {float(v[0]):.6f} {float(v[1]):.6f} {float(v[2]):.6f}")
    has_uv = uvs is not None and len(uvs) == len(vertices)
    if has_uv and uvs is not None:
        for uv in uvs:
            lines.append(f"vt {float(uv[0]):.6f} {float(uv[1]):.6f}")
    for tri in faces:
        i0, i1, i2 = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
        if has_uv:
            lines.append(f"f {i0}/{i0} {i1}/{i1} {i2}/{i2}")
        else:
            lines.append(f"f {i0} {i1} {i2}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _signed_mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Compute signed enclosed volume of a triangle mesh (0.0 for empty meshes)."""
    if len(vertices) == 0 or len(faces) == 0:
        return 0.0
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _weld_vertices_f64(
    vertices: np.ndarray,
    faces: np.ndarray,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Weld coincident vertices within *tol* while preserving float64 precision."""
    if len(vertices) == 0 or len(faces) == 0:
        return vertices.copy(), faces.copy()
    inv_tol = 1.0 / max(float(tol), 1e-12)
    quant = np.round(vertices * inv_tol).astype(np.int64)
    key_map: dict[tuple[int, int, int], int] = {}
    remap = np.empty(len(vertices), dtype=np.int64)
    uniq: list[np.ndarray] = []
    for idx in range(len(vertices)):
        key = (int(quant[idx, 0]), int(quant[idx, 1]), int(quant[idx, 2]))
        mapped = key_map.get(key)
        if mapped is None:
            mapped = len(uniq)
            key_map[key] = mapped
            uniq.append(vertices[idx])
        remap[idx] = mapped
    return np.vstack(uniq).astype(np.float64), remap[faces]


def _cull_degenerate_and_duplicate_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    min_area: float = MIN_TRIANGLE_AREA,
    max_aspect_ratio: float = MAX_ASPECT_RATIO,
) -> np.ndarray:
    """Drop out-of-bounds, duplicate-vertex, zero-area, high-aspect, and duplicate triangles."""
    if len(vertices) == 0 or len(faces) == 0:
        return np.zeros((0, 3), dtype=np.int64)

    n_v = len(vertices)
    kept: list[list[int]] = []
    seen_tris: set[tuple[int, int, int]] = set()
    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        if i0 < 0 or i1 < 0 or i2 < 0 or i0 >= n_v or i1 >= n_v or i2 >= n_v:
            continue
        if i0 == i1 or i1 == i2 or i2 == i0:
            continue
        p0, p1, p2 = vertices[i0], vertices[i1], vertices[i2]
        if not (np.all(np.isfinite(p0)) and np.all(np.isfinite(p1)) and np.all(np.isfinite(p2))):
            continue
        e0 = p1 - p0
        e1 = p2 - p0
        e2 = p2 - p1
        area = 0.5 * float(np.linalg.norm(np.cross(e0, e1)))
        if not np.isfinite(area) or area < min_area:
            continue
        longest_sq = max(float(np.dot(e0, e0)), float(np.dot(e1, e1)), float(np.dot(e2, e2)))
        aspect = longest_sq / (2.0 * area)
        if not np.isfinite(aspect) or aspect > max_aspect_ratio:
            continue
        canon_key = tuple(sorted((i0, i1, i2)))
        canon = (canon_key[0], canon_key[1], canon_key[2])
        if canon in seen_tris:
            continue
        seen_tris.add(canon)
        kept.append([i0, i1, i2])

    return np.asarray(kept, dtype=np.int64) if kept else np.zeros((0, 3), dtype=np.int64)


def _remove_non_manifold_edge_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> np.ndarray:
    """Resolve >2-incident non-manifold edges and conflicting half-edge orientations.

    Prioritizes faces whose edges have strong manifold support (all edges degree >= 2)
    and larger area so closed shells are preserved while dangling fin triangles are culled.
    """
    if len(faces) == 0:
        return faces

    raw_edge_deg: dict[tuple[int, int], int] = defaultdict(int)
    for tri in faces:
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        for u, w in ((i0, i1), (i1, i2), (i2, i0)):
            raw_edge_deg[(min(u, w), max(u, w))] += 1

    scored: list[tuple[int, float, int]] = []
    for fi, tri in enumerate(faces):
        i0, i1, i2 = int(tri[0]), int(tri[1]), int(tri[2])
        support = sum(
            1
            for u, w in ((i0, i1), (i1, i2), (i2, i0))
            if raw_edge_deg[(min(u, w), max(u, w))] >= 2
        )
        p0, p1, p2 = vertices[i0], vertices[i1], vertices[i2]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        scored.append((support, area, fi))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))

    undirected_counts: dict[tuple[int, int], int] = defaultdict(int)
    directed_edges: set[tuple[int, int]] = set()
    kept: list[list[int]] = []

    for _, _, fi in scored:
        a, b, c = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
        u_edges = (
            (min(a, b), max(a, b)),
            (min(b, c), max(b, c)),
            (min(c, a), max(c, a)),
        )
        if any(undirected_counts[e] >= 2 for e in u_edges):
            continue
        d_fwd = ((a, b), (b, c), (c, a))
        d_rev = ((a, c), (c, b), (b, a))
        if not any(de in directed_edges for de in d_fwd):
            chosen = [a, b, c]
            chosen_dir = d_fwd
        elif not any(de in directed_edges for de in d_rev):
            chosen = [a, c, b]
            chosen_dir = d_rev
        else:
            continue
        for e in u_edges:
            undirected_counts[e] += 1
        for de in chosen_dir:
            directed_edges.add(de)
        kept.append(chosen)

    return np.asarray(kept, dtype=np.int64) if kept else np.zeros((0, 3), dtype=np.int64)


def _split_non_manifold_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Duplicate pinched ("bowtie") vertices so each incident face umbrella is 2-manifold."""
    if len(faces) == 0 or count_non_manifold_vertices(vertices, faces) == 0:
        return vertices, faces

    verts_list = [vertices[i].copy() for i in range(len(vertices))]
    faces_out = faces.copy()

    vert_to_faces: dict[int, list[int]] = defaultdict(list)
    edge_to_faces: dict[tuple[int, int], list[int]] = defaultdict(list)
    for fi in range(len(faces_out)):
        a, b, c = int(faces_out[fi, 0]), int(faces_out[fi, 1]), int(faces_out[fi, 2])
        for vid in (a, b, c):
            vert_to_faces[vid].append(fi)
        for u, w in ((a, b), (b, c), (c, a)):
            edge_to_faces[(min(u, w), max(u, w))].append(fi)

    for vid, inc_faces in list(vert_to_faces.items()):
        if len(inc_faces) <= 1:
            continue
        inc_set = set(inc_faces)
        adj: dict[int, set[int]] = {fi: set() for fi in inc_faces}
        for fi in inc_faces:
            a, b, c = int(faces_out[fi, 0]), int(faces_out[fi, 1]), int(faces_out[fi, 2])
            for u, w in ((a, b), (b, c), (c, a)):
                if u == vid or w == vid:
                    e = (min(u, w), max(u, w))
                    for nbr in edge_to_faces.get(e, ()):
                        if nbr != fi and nbr in inc_set:
                            adj[fi].add(nbr)
                            adj[nbr].add(fi)

        visited: set[int] = set()
        umbrellas: list[list[int]] = []
        for seed_f in inc_faces:
            if seed_f in visited:
                continue
            comp: list[int] = []
            stack = [seed_f]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(cur)
                for nbr in adj[cur]:
                    if nbr not in visited:
                        stack.append(nbr)
            umbrellas.append(comp)

        for extra_comp in umbrellas[1:]:
            new_vid = len(verts_list)
            verts_list.append(verts_list[vid].copy())
            for fi in extra_comp:
                for col in range(3):
                    if int(faces_out[fi, col]) == vid:
                        faces_out[fi, col] = new_vid

    return np.asarray(verts_list, dtype=np.float64), faces_out


def _compact_vertices(vertices: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Remove unreferenced vertices and remap triangle indices to ``0..V'-1``."""
    if len(faces) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    uniq, inv = np.unique(faces.ravel(), return_inverse=True)
    return vertices[uniq].astype(np.float64), inv.reshape(-1, 3).astype(np.int64)


def _taubin_smooth_volume_guarded(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    iterations: int = 2,
    lam: float = 0.25,
    mu: float = -0.26,
    backend: Literal["native", "python"] = "python",
) -> np.ndarray:
    """Apply gentle volume-preserving Taubin smoothing only when geometry & volume stay intact."""
    if len(vertices) < 16 or len(faces) < 16:
        return vertices
    adj: list[set[int]] = [set() for _ in range(len(vertices))]
    edge_counts: dict[tuple[int, int], int] = defaultdict(int)
    for tri in faces:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        for u, w in ((a, b), (b, c), (c, a)):
            adj[u].add(w)
            adj[w].add(u)
            edge_counts[(min(u, w), max(u, w))] += 1

    boundary: set[int] = set()
    for (u, w), cnt in edge_counts.items():
        if cnt == 1:
            boundary.add(u)
            boundary.add(w)

    cand = vertices.copy()
    for _ in range(iterations):
        for step in (lam, mu):
            nxt = cand.copy()
            for vi, nbrs in enumerate(adj):
                if not nbrs or vi in boundary:
                    continue
                mean_pos = np.mean(cand[list(nbrs)], axis=0)
                nxt[vi] = cand[vi] + step * (mean_pos - cand[vi])
            cand = nxt

    vol_before = abs(_signed_mesh_volume(vertices, faces))
    vol_after = abs(_signed_mesh_volume(cand, faces))
    if vol_before > 1e-12:
        vol_diff_pct = abs(vol_after - vol_before) / vol_before * 100.0
        if vol_diff_pct > 1.5:
            return vertices

    val = validate_mesh_geometry(cand, faces, backend=backend)
    if (
        not val.is_manifold
        or len(val.degenerate_face_indices) > 0
        or len(val.self_intersecting_pairs) > 0
    ):
        return vertices
    return cand


def _audit_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    backend: Literal["native", "python"],
) -> dict[str, Any]:
    """Run ``validate_mesh_geometry`` plus exact non-manifold edge/vertex counts."""
    val = validate_mesh_geometry(vertices, faces, backend=backend)
    nm_edges = count_non_manifold_edges(vertices, faces)
    nm_verts = count_non_manifold_vertices(vertices, faces)
    return {
        "num_vertices": int(val.num_vertices),
        "num_faces": int(val.num_faces),
        "is_manifold": bool(val.is_manifold),
        "is_watertight": bool(val.is_watertight),
        "non_manifold_edges": int(nm_edges),
        "non_manifold_vertices": int(nm_verts),
        "degenerate_faces": len(val.degenerate_face_indices),
        "self_intersecting_pairs": len(val.self_intersecting_pairs),
        "floating_island_faces": len(val.floating_island_face_indices),
        "passed": bool(val.passed),
    }


def _compute_point_cloud_fscore(
    src_v: np.ndarray,
    src_f: np.ndarray,
    dst_v: np.ndarray,
    dst_f: np.ndarray,
    *,
    threshold: float = 0.001,
) -> float:
    """Compute real bidirectional surface point-cloud F-score at *threshold* distance."""
    if len(src_v) == 0 or len(dst_v) == 0:
        return 0.0

    def _surface_points(v: np.ndarray, f: np.ndarray) -> np.ndarray:
        if len(f) == 0:
            return v.astype(np.float64, copy=False)
        tris = v[f]
        centroids = tris.mean(axis=1)
        pts = np.concatenate([v, centroids], axis=0).astype(np.float64, copy=False)
        if len(pts) > 2048:
            step = max(1, len(pts) // 2048)
            pts = pts[::step]
        return pts

    p_src = _surface_points(src_v, src_f)
    p_dst = _surface_points(dst_v, dst_f)

    try:
        from scipy.spatial import cKDTree

        d_dst_to_src, _ = cKDTree(p_src).query(p_dst, k=1)
        d_src_to_dst, _ = cKDTree(p_dst).query(p_src, k=1)
    except ImportError:
        diff = p_dst[:, None, :] - p_src[None, :, :]
        dist = np.linalg.norm(diff, axis=-1)
        d_dst_to_src = dist.min(axis=1)
        d_src_to_dst = dist.min(axis=0)

    precision = float(np.mean(d_dst_to_src <= threshold))
    recall = float(np.mean(d_src_to_dst <= threshold))
    if precision + recall <= 1e-12:
        return 0.0
    return float(2.0 * precision * recall / (precision + recall))


def default_mesh_auto_fix(
    mesh_path: str | Path,
    defect: Mapping[str, Any],
    out_dir: str | Path,
    *,
    action: str = "auto_remesh",
    backend: Literal["native", "python"] | None = None,
    strict: bool = False,
    inpaint_backend: Callable[[Path, Mapping[str, Any], Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministically remediate mesh defects and return before/after topology deltas.

    Loads ``mesh_path``, audits pre-fix topology via :func:`validate_mesh_geometry`,
    runs deterministic cleanup (vertex welding, degenerate triangle culling,
    non-manifold edge/vertex resolution, floating island pruning, and optional
    volume-guarded Taubin smoothing / UV generation), saves the remediated ``.obj``
    to ``out_dir``, and re-audits post-fix topology.
    """
    src_path = Path(mesh_path)
    out_path_dir = Path(out_dir)
    eff_backend: Literal["native", "python"] = (
        backend if backend is not None else ("native" if has_aether_geo() else "python")
    )

    verts, faces = _load_mesh_for_remediation(src_path)
    before = _audit_mesh(verts, faces, backend=eff_backend)

    work_v = verts.copy()
    work_f = faces.copy()
    remediate_backend = "synapse_geometry"

    geo = get_aether_geo()
    if geo is not None and hasattr(geo, "auto_remediate_mesh"):
        try:
            native_res = geo.auto_remediate_mesh(
                work_v.astype(np.float32),
                work_f.astype(np.int32),
                seal_holes=True,
            )
            if (
                isinstance(native_res, dict)
                and "vertices" in native_res
                and "faces" in native_res
                and len(native_res["faces"]) > 0
            ):
                work_v = np.asarray(native_res["vertices"], dtype=np.float64)
                work_f = np.asarray(native_res["faces"], dtype=np.int64)
                remediate_backend = "aether_geo"
        except (RuntimeError, ValueError, TypeError, AttributeError):
            pass

    # Deterministic topology sanitizer pass (guarantees zero degenerate & non-manifold faces)
    work_v, work_f = _weld_vertices_f64(work_v, work_f, tol=1e-6)
    work_f = _cull_degenerate_and_duplicate_faces(work_v, work_f)
    work_f = _remove_non_manifold_edge_faces(work_v, work_f)
    work_v, work_f = _split_non_manifold_vertices(work_v, work_f)

    if len(work_f) > 0:
        comps = find_connected_components(work_f)
        if len(comps) > 1:
            pruned_v, pruned_f, _ = prune_floating_islands(work_v, work_f, min_face_ratio=0.01)
            if len(pruned_f) > 0:
                work_v, work_f = pruned_v, pruned_f

    work_v, work_f = _compact_vertices(work_v, work_f)

    if action == "auto_remesh" and len(work_f) > 0:
        native_remeshed = False
        if geo is not None:
            for remesh_attr in ("remesh_isotropic", "isotropic_remesh", "auto_remesh"):
                remesh_fn = getattr(geo, remesh_attr, None)
                if callable(remesh_fn):
                    try:
                        rm_res = remesh_fn(work_v.astype(np.float32), work_f.astype(np.int32))
                        if isinstance(rm_res, dict) and "vertices" in rm_res and "faces" in rm_res:
                            work_v = np.asarray(rm_res["vertices"], dtype=np.float64)
                            work_f = np.asarray(rm_res["faces"], dtype=np.int64)
                            remediate_backend = "aether_geo"
                            native_remeshed = True
                            break
                    except (RuntimeError, ValueError, TypeError, AttributeError):
                        pass
        if not native_remeshed:
            if strict and remediate_backend != "aether_geo":
                if geo is None:
                    raise BackendUnavailableError(
                        "auto_remesh in strict mode requires native @aether//geo extension.",
                        agent_fix_hint="Build native aether_geo extension via 'just build-native'.",
                    )
                raise NotImplementedStageError(
                    "Loaded @aether//geo extension does not expose remesh_isotropic/auto_remediate_mesh.",
                    agent_fix_hint="Upgrade @aether//geo or disable strict mode for CPU Taubin fallback.",
                )
            work_v = _taubin_smooth_volume_guarded(work_v, work_f, backend=eff_backend)

    uvs: np.ndarray | None = None
    texture_uv_repaired = False
    inpaint_meta: dict[str, Any] | None = None
    if action == "auto_inpaint_texture" and len(work_v) > 0 and len(work_f) > 0:
        if inpaint_backend is not None:
            inpaint_meta = inpaint_backend(src_path, defect, out_path_dir)
            texture_uv_repaired = True
        elif strict:
            raise BackendUnavailableError(
                "auto_inpaint_texture requires a configured texture inpainting backend (strict=True).",
                agent_fix_hint=(
                    "Supply inpaint_backend=<callable> (e.g. Foundary/VACE texture inpainter) "
                    "instead of relying on UV generation fallback."
                ),
            )
        else:
            uvs = _generate_uvs(work_v, work_f)
            texture_uv_repaired = uvs is not None

    stem = src_path.stem
    if not stem.endswith("_remediated"):
        stem = f"{stem}_remediated"
    remediated_path = out_path_dir / f"{stem}.obj"
    _write_remediated_obj(remediated_path, work_v, work_f, uvs=uvs)

    after = _audit_mesh(work_v, work_f, backend=eff_backend)
    before_nm = int(before["non_manifold_edges"])
    after_nm = int(after["non_manifold_edges"])
    before_deg = int(before["degenerate_faces"])
    after_deg = int(after["degenerate_faces"])

    return {
        "defect_id": str(defect.get("defect_id", "unknown")),
        "category": str(defect.get("category", "unknown")),
        "action": action,
        "backend": remediate_backend,
        "geometry_audit_backend": eff_backend,
        "source_mesh_path": str(src_path),
        "remediated_mesh_path": str(remediated_path),
        "before_non_manifold": before_nm,
        "after_non_manifold": after_nm,
        "delta_non_manifold": after_nm - before_nm,
        "before_degenerate": before_deg,
        "after_degenerate": after_deg,
        "delta_degenerate": after_deg - before_deg,
        "before_watertight": bool(before["is_watertight"]),
        "after_watertight": bool(after["is_watertight"]),
        "texture_uv_repaired": texture_uv_repaired,
        "inpaint_result": inpaint_meta,
        "before": before,
        "after": after,
    }


def build_mesh_auto_fix_callbacks(
    mesh_path: str | Path,
    out_dir: str | Path,
    *,
    backend: Literal["native", "python"] | None = None,
) -> tuple[Callable[[dict[str, Any], str], dict[str, Any]], Callable[[], dict[str, Any]]]:
    """Create ``(auto_fix_fn, manifold_check_fn)`` callbacks for ``run_targeted_refinement``."""
    initial_path = Path(mesh_path)
    out_path_dir = Path(out_dir)
    eff_backend: Literal["native", "python"] = (
        backend if backend is not None else ("native" if has_aether_geo() else "python")
    )

    orig_v, orig_f = _load_mesh_for_remediation(initial_path)
    # Use clean-subset baseline volume if raw mesh had non-manifold/degenerate triangles
    orig_clean_f = _remove_non_manifold_edge_faces(
        orig_v,
        _cull_degenerate_and_duplicate_faces(orig_v, orig_f),
    )
    baseline_vol = abs(_signed_mesh_volume(orig_v, orig_clean_f))

    state: dict[str, Any] = {
        "current_mesh_path": initial_path,
        "last_fix_result": None,
    }

    def _auto_fix_fn(defect: dict[str, Any], action: str) -> dict[str, Any]:
        fix_res = default_mesh_auto_fix(
            state["current_mesh_path"],
            defect,
            out_path_dir,
            action=action,
            backend=eff_backend,
        )
        state["current_mesh_path"] = Path(str(fix_res["remediated_mesh_path"]))
        state["last_fix_result"] = fix_res
        return fix_res

    def _manifold_check_fn() -> dict[str, Any]:
        cur_v, cur_f = _load_mesh_for_remediation(Path(state["current_mesh_path"]))
        cur_audit = _audit_mesh(cur_v, cur_f, backend=eff_backend)
        cur_vol = abs(_signed_mesh_volume(cur_v, cur_f))
        if baseline_vol > 1e-12:
            vol_change_pct = abs(cur_vol - baseline_vol) / baseline_vol * 100.0
        else:
            vol_change_pct = 0.0

        # PR-M94-03: Compute real point-cloud surface F-score@1mm against clean baseline
        # surface geometry instead of fake (before_bad - after_bad) / num_faces proxy.
        orig_fscore = _compute_point_cloud_fscore(
            orig_v, orig_clean_f, orig_v, orig_f, threshold=0.001
        )
        cur_fscore = _compute_point_cloud_fscore(
            orig_v, orig_clean_f, cur_v, cur_f, threshold=0.001
        )
        fscore_delta = float(cur_fscore - orig_fscore)
        return {
            "non_manifold_edges": int(cur_audit["non_manifold_edges"]),
            "volume_change_pct": round(float(vol_change_pct), 4),
            "fscore_1mm_before": round(float(orig_fscore), 6),
            "fscore_1mm_after": round(float(cur_fscore), 6),
            "fscore_delta": round(float(fscore_delta), 6),
        }

    return _auto_fix_fn, _manifold_check_fn


__all__ = [
    "build_mesh_auto_fix_callbacks",
    "default_mesh_auto_fix",
]
