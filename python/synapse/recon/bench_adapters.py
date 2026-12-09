"""Unified 3D reconstruction model adapters & CPU Visual Hull baseline for ReconBench-v1 (PR-RB08).

Provides ``RECON_ADAPTER_REGISTRY`` covering:

- ``visual_hull_sdf``: Real, deterministic pure-CPU multi-view silhouette carving +
  boundary surface extraction + Taubin smoothing baseline (zero GPU required, ``G-RB04``).
- ``replay``: Deterministic replay loader from ``.npz`` / ``.obj`` caches for PR/Daily CPU gates.
- ``synapse_recon``: Native in-repo reconstruction adapter.
- ``instantmesh``, ``triposg``, ``trellis``, ``trellis2``, ``hunyuan3d``,
  ``dust3r_sam2``, ``composable_human``: Unified ``dervgen_serving`` adapters aligned
  1:1 with ``STUDIO_MODEL_PROFILES``, enforcing ``commercial_only`` filtering and
  fail-closed ``BackendUnavailableError(30)`` when GPU serving is unreachable (``NEG-RB04``).
"""

from __future__ import annotations

import base64
import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError
from synapse.models.profiles import STUDIO_MODEL_PROFILES
from synapse.recon.preprocess import ReconStageContext
from synapse.render_core.mesh import load_obj


def _taubin_smooth_vertices(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    iterations: int = 2,
    lam: float = 0.5,
    mu: float = -0.53,
) -> np.ndarray:
    """Volume-preserving Taubin smoothing over triangle mesh adjacency (vectorized)."""
    v = np.asarray(verts, dtype=np.float64).copy()
    f = np.asarray(faces, dtype=np.int64)
    n = len(v)
    if n == 0 or len(f) == 0:
        return v.astype(np.float32)

    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(src, minlength=n).astype(np.float64)
    safe_deg = np.maximum(deg, 1.0)[:, np.newaxis]

    for _ in range(iterations):
        for w in (lam, mu):
            acc = np.zeros_like(v)
            np.add.at(acc, src, v[dst])
            avg = acc / safe_deg
            v = v + w * (avg - v)
    return v.astype(np.float32)


def reconstruct_visual_hull_cpu(
    views_rgba: list[np.ndarray],
    camera_rig: dict[str, Any],
    *,
    grid_res: int = 32,
    min_view_ratio: float = 0.85,
    smooth_iters: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct a closed 3D mesh from multi-view RGBA silhouettes via vectorized Visual Hull.

    Projects a ``grid_res^3`` voxel grid centered on the rig target into every camera view
    using exact per-view pinhole intrinsics and ``w2c`` extrinsics, carves empty space,
    extracts outward-oriented boundary quads triangulated into a manifold surface mesh,
    and applies volume-preserving Taubin smoothing.
    """
    if not views_rgba:
        raise ContractValidationError(
            "visual_hull_sdf requires at least one multi-view RGBA image.",
            agent_fix_hint="Provide rendered multi-view RGBA frames in ReconStageContext.",
        )

    views_meta = camera_rig.get("views", [])
    intr = camera_rig.get("intrinsics", {})
    target = np.asarray(camera_rig.get("target", [0.0, 0.5, 0.0]), dtype=np.float64)
    radius = float(camera_rig.get("radius", 2.0))
    half_extent = max(radius / 2.2, 0.55)

    lin = np.linspace(-half_extent, half_extent, grid_res, dtype=np.float64)
    gx, gy, gz = np.meshgrid(lin + target[0], lin + target[1], lin + target[2], indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    ones = np.ones((len(pts), 1), dtype=np.float64)
    pts_h = np.hstack([pts, ones])

    n_views = min(len(views_rgba), len(views_meta))
    if n_views == 0:
        raise ContractValidationError(
            "camera_rig.views is empty; cannot perform Visual Hull carving.",
            agent_fix_hint="Populate camera_rig['views'] with w2c extrinsics.",
        )

    votes = np.zeros(len(pts), dtype=np.int32)
    base_fx = float(intr.get("fx", 100.0))
    base_fy = float(intr.get("fy", 100.0))
    base_cx = float(intr.get("cx", 0.0))
    base_cy = float(intr.get("cy", 0.0))

    for i in range(n_views):
        rgba = views_rgba[i]
        h, w = rgba.shape[:2]
        mask = rgba[..., 3] > 127
        vm = views_meta[i]
        w2c = np.asarray(vm["w2c"], dtype=np.float64)
        fx = float(vm.get("fx", base_fx))
        fy = float(vm.get("fy", base_fy))
        cx = float(vm.get("cx", base_cx if base_cx > 0 else w * 0.5))
        cy = float(vm.get("cy", base_cy if base_cy > 0 else h * 0.5))

        vc = (w2c @ pts_h.T).T[:, :3]
        z_pos = -vc[:, 2]
        in_front = z_pos > 1e-4
        z_safe = np.where(in_front, z_pos, 1.0)
        u = np.round(fx * (vc[:, 0] / z_safe) + cx).astype(np.int64)
        v = np.round(cy - fy * (vc[:, 1] / z_safe)).astype(np.int64)
        in_img = in_front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        u_c = np.clip(u, 0, w - 1)
        v_c = np.clip(v, 0, h - 1)
        hit = in_img & mask[v_c, u_c]
        votes += hit.astype(np.int32)

    min_votes = max(1, int(np.ceil(float(n_views) * float(min_view_ratio))))
    occ = (votes >= min_votes).reshape((grid_res, grid_res, grid_res))

    # Relax slightly if carving emptied a thin structure
    if not np.any(occ):
        best_v = int(np.max(votes))
        if best_v == 0:
            raise ContractValidationError(
                "Visual Hull produced zero occupied voxels (check silhouettes & camera rig)."
            )
        occ = (votes >= best_v).reshape((grid_res, grid_res, grid_res))

    # Pad occupancy with empty border to guarantee closed boundary extraction
    padded = np.pad(occ, 1, mode="constant", constant_values=False)
    step = (2.0 * half_extent) / max(grid_res - 1, 1)
    origin = target - half_extent - 0.5 * step

    # Build vertex grid lazily via dictionary of integer corner coordinates (i, j, k)
    vert_map: dict[tuple[int, int, int], int] = {}
    vert_list: list[tuple[float, float, float]] = []
    face_list: list[tuple[int, int, int]] = []

    def _vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        idx = vert_map.get(key)
        if idx is None:
            idx = len(vert_list)
            vert_map[key] = idx
            vert_list.append(
                (
                    float(origin[0] + ix * step),
                    float(origin[1] + iy * step),
                    float(origin[2] + iz * step),
                )
            )
        return idx

    def _emit_quad(
        c0: tuple[int, int, int],
        c1: tuple[int, int, int],
        c2: tuple[int, int, int],
        c3: tuple[int, int, int],
    ) -> None:
        a, b, c, d = _vid(*c0), _vid(*c1), _vid(*c2), _vid(*c3)
        face_list.append((a, b, c))
        face_list.append((a, c, d))

    # Vectorized detection of 6 axis-aligned boundary faces
    # +X face: occ[x, y, z] & ~occ[x+1, y, z]
    for xi, yi, zi in np.argwhere(padded[1:-1, 1:-1, 1:-1] & (~padded[2:, 1:-1, 1:-1])):
        x, y, z = int(xi), int(yi), int(zi)
        _emit_quad((x + 1, y, z), (x + 1, y + 1, z), (x + 1, y + 1, z + 1), (x + 1, y, z + 1))
    # -X face
    for xi, yi, zi in np.argwhere(padded[1:-1, 1:-1, 1:-1] & (~padded[:-2, 1:-1, 1:-1])):
        x, y, z = int(xi), int(yi), int(zi)
        _emit_quad((x, y, z), (x, y, z + 1), (x, y + 1, z + 1), (x, y + 1, z))
    # +Y face
    for xi, yi, zi in np.argwhere(padded[1:-1, 1:-1, 1:-1] & (~padded[1:-1, 2:, 1:-1])):
        x, y, z = int(xi), int(yi), int(zi)
        _emit_quad((x, y + 1, z), (x, y + 1, z + 1), (x + 1, y + 1, z + 1), (x + 1, y + 1, z))
    # -Y face
    for xi, yi, zi in np.argwhere(padded[1:-1, 1:-1, 1:-1] & (~padded[1:-1, :-2, 1:-1])):
        x, y, z = int(xi), int(yi), int(zi)
        _emit_quad((x, y, z), (x + 1, y, z), (x + 1, y, z + 1), (x, y, z + 1))
    # +Z face
    for xi, yi, zi in np.argwhere(padded[1:-1, 1:-1, 1:-1] & (~padded[1:-1, 1:-1, 2:])):
        x, y, z = int(xi), int(yi), int(zi)
        _emit_quad((x, y, z + 1), (x + 1, y, z + 1), (x + 1, y + 1, z + 1), (x, y + 1, z + 1))
    # -Z face
    for xi, yi, zi in np.argwhere(padded[1:-1, 1:-1, 1:-1] & (~padded[1:-1, 1:-1, :-2])):
        x, y, z = int(xi), int(yi), int(zi)
        _emit_quad((x, y, z), (x, y + 1, z), (x + 1, y + 1, z), (x + 1, y, z))

    verts_arr = np.asarray(vert_list, dtype=np.float32)
    faces_arr = np.asarray(face_list, dtype=np.int32)
    if smooth_iters > 0:
        verts_arr = _taubin_smooth_vertices(verts_arr, faces_arr, iterations=smooth_iters)
    return verts_arr, faces_arr


@dataclass(frozen=True)
class ReconAdapterSpec:
    """Descriptor for one registered 3D reconstruction adapter."""

    model_id: str
    display_name: str
    commercial_allowed: bool
    license_id: str
    requires_gpu: bool
    input_modalities: tuple[str, ...]
    runner: Callable[[ReconStageContext, dict[str, Any]], ReconStageContext]
    metric_scale_calibrated: bool = False


def _run_visual_hull_adapter(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
    grid_res = int(params.get("grid_res", 32))
    min_view_ratio = float(params.get("min_view_ratio", 0.85))
    smooth_iters = int(params.get("smooth_iters", 2))
    verts, faces = reconstruct_visual_hull_cpu(
        ctx.views_rgba,
        ctx.camera_rig,
        grid_res=grid_res,
        min_view_ratio=min_view_ratio,
        smooth_iters=smooth_iters,
    )
    ctx.mesh_vertices = verts
    ctx.mesh_faces = faces
    ctx.stage_metadata["recon"] = {
        "model_id": "visual_hull_sdf",
        "grid_res": grid_res,
        "vertex_count": len(verts),
        "face_count": len(faces),
    }
    return ctx


def _run_replay_adapter(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
    replay_path_raw = params.get("replay_mesh_path")
    if replay_path_raw is None:
        raise AssetNotFoundError(
            f"replay adapter missing 'replay_mesh_path' for asset '{ctx.asset_id}'.",
            agent_fix_hint="Generate replay pack via build_recon_bench_dataset.py --emit-replay-pack.",
        )
    rp = Path(str(replay_path_raw))
    if not rp.is_file():
        raise AssetNotFoundError(
            f"Replay mesh file not found: {rp}",
            agent_fix_hint="Verify replay directory or run build_recon_bench_dataset.py --emit-replay-pack.",
        )
    if rp.suffix.lower() == ".npz":
        data = np.load(rp)
        ctx.mesh_vertices = np.asarray(data["vertices"], dtype=np.float32)
        ctx.mesh_faces = np.asarray(data["faces"], dtype=np.int32)
    elif rp.suffix.lower() == ".obj":
        md = load_obj(rp)
        ctx.mesh_vertices = md.vertices.astype(np.float32)
        ctx.mesh_faces = md.faces.astype(np.int32)
    else:
        raise ContractValidationError(f"Unsupported replay mesh extension: {rp.suffix}")
    ctx.mesh_path = rp
    ctx.stage_metadata["recon"] = {"model_id": "replay", "source": str(rp)}
    return ctx


_SERVING_SERVICE_ROUTE_MAP: dict[str, str] = {
    "trellis2_4b": "trellis2",
    "trellis_v1": "trellis",
    "hunyuan3d_2mv": "hunyuan3d",
    "hunyuan3d_2mini": "hunyuan3d",
    "triposg_1_5b": "triposg",
    "hi3dgen": "trellis2",
    "vggt_1b": "dust3r_sam2",
}


def _make_serving_adapter(
    model_id: str,
) -> Callable[[ReconStageContext, dict[str, Any]], ReconStageContext]:
    def _run(ctx: ReconStageContext, params: dict[str, Any]) -> ReconStageContext:
        transport = params.get("transport")
        if callable(transport):
            return transport(model_id, ctx, params)  # type: ignore[no-any-return]

        serving_url = str(params.get("serving_url", "")).strip()
        if not serving_url:
            raise BackendUnavailableError(
                f"GPU reconstruction model '{model_id}' is unavailable (no serving_url / transport, NEG-RB04).",
                agent_fix_hint=(
                    "Start dervgen_serving on a GPU node and pass --serving-url, "
                    "or use '--models visual_hull_sdf' / '--models replay' on CPU."
                ),
            )
        from synapse.bridge.foundary_client import (
            decode_foundary_ndarray,
            encode_foundary_ndarray,
        )
        from synapse.bridge.http_security import safe_urlopen

        service_name = _SERVING_SERVICE_ROUTE_MAP.get(model_id, model_id)
        encoded_views = [
            encode_foundary_ndarray(np.asarray(v, dtype=np.uint8)) for v in ctx.views_rgba[:8]
        ]
        payload = {
            "service": service_name,
            "inputs": {
                "asset_id": ctx.asset_id,
                "camera_rig": ctx.camera_rig,
                "views_rgba": encoded_views,
                "views_b64": [
                    base64.b64encode(v.tobytes()).decode("ascii") for v in ctx.views_rgba[:8]
                ],
                "view_shape": list(ctx.views_rgba[0].shape) if ctx.views_rgba else [0, 0, 4],
            },
            "params": {
                "model_id": model_id,
                "shading_mode": ctx.shading_mode,
            },
        }
        req = urllib.request.Request(
            f"{serving_url.rstrip('/')}/v1/{service_name}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )

        try:
            with safe_urlopen(
                req,
                timeout=float(params.get("timeout_sec", 120.0)),
                allow_loopback=True,
            ) as resp:
                resp_data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendUnavailableError(
                f"Failed to reach dervgen_serving for '{model_id}' at {serving_url}: {exc}",
                agent_fix_hint="Verify dervgen_serving health endpoint and GPU availability.",
            ) from exc

        outputs = resp_data.get("outputs", resp_data) if isinstance(resp_data, dict) else {}
        if not isinstance(outputs, dict) or "vertices" not in outputs or "faces" not in outputs:
            raise BackendUnavailableError(
                f"Serving response for '{model_id}' missing vertices/faces arrays.",
                agent_fix_hint="Check dervgen_serving adapter output contract.",
            )
        raw_verts = outputs["vertices"]
        raw_faces = outputs["faces"]
        ctx.mesh_vertices = (
            decode_foundary_ndarray(raw_verts, dtype=np.float32)
            if isinstance(raw_verts, dict)
            else np.asarray(raw_verts, dtype=np.float32)
        )
        ctx.mesh_faces = (
            decode_foundary_ndarray(raw_faces, dtype=np.int32)
            if isinstance(raw_faces, dict)
            else np.asarray(raw_faces, dtype=np.int32)
        )
        ctx.stage_metadata["recon"] = {
            "model_id": model_id,
            "service_name": service_name,
            "serving_url": serving_url,
            "peak_vram_gb": outputs.get("peak_vram_gb", resp_data.get("peak_vram_gb")),
        }
        return ctx

    return _run


def _build_adapter_registry() -> dict[str, ReconAdapterSpec]:
    reg: dict[str, ReconAdapterSpec] = {
        "replay": ReconAdapterSpec(
            model_id="replay",
            display_name="Deterministic Replay Archive",
            commercial_allowed=True,
            license_id="Apache-2.0",
            requires_gpu=False,
            input_modalities=("replay",),
            runner=_run_replay_adapter,
        ),
        "visual_hull_sdf": ReconAdapterSpec(
            model_id="visual_hull_sdf",
            display_name="CPU Visual Hull SDF Baseline",
            commercial_allowed=True,
            license_id="Apache-2.0",
            requires_gpu=False,
            input_modalities=("multi_view",),
            runner=_run_visual_hull_adapter,
            metric_scale_calibrated=True,
        ),
        "synapse_recon": ReconAdapterSpec(
            model_id="synapse_recon",
            display_name="Synapse Native ReconPipeline",
            commercial_allowed=True,
            license_id="Apache-2.0",
            requires_gpu=False,
            input_modalities=("multi_view", "video_scan"),
            runner=_run_visual_hull_adapter,
            metric_scale_calibrated=True,
        ),
        # Next-Gen SOTA adapters (PLAN-M87 unified SSOT registry)
        "hunyuan3d_2mv": ReconAdapterSpec(
            model_id="hunyuan3d_2mv",
            display_name="Tencent Hunyuan3D-2mv-Turbo (4-View)",
            commercial_allowed=False,
            license_id="Tencent-Hunyuan3D-NonComm",
            requires_gpu=True,
            input_modalities=("multi_view",),
            runner=_make_serving_adapter("hunyuan3d_2mv"),
            metric_scale_calibrated=False,
        ),
        "hi3dgen": ReconAdapterSpec(
            model_id="hi3dgen",
            display_name="ByteDance Hi3DGen (Normal-Bridged, MIT)",
            commercial_allowed=True,
            license_id="MIT",
            requires_gpu=True,
            input_modalities=("single_image",),
            runner=_make_serving_adapter("hi3dgen"),
            metric_scale_calibrated=False,
        ),
        "vggt_1b": ReconAdapterSpec(
            model_id="vggt_1b",
            display_name="Meta / Oxford VGGT-1B (Multi-View Feed-Forward)",
            commercial_allowed=False,
            license_id="VGGT-NonComm",
            requires_gpu=True,
            input_modalities=("multi_view",),
            runner=_make_serving_adapter("vggt_1b"),
            metric_scale_calibrated=False,
        ),
    }
    for model_id in (
        "instantmesh",
        "triposg",
        "trellis",
        "trellis2",
        "hunyuan3d",
        "dust3r_sam2",
        "composable_human",
    ):
        prof = STUDIO_MODEL_PROFILES[model_id]
        reg[model_id] = ReconAdapterSpec(
            model_id=model_id,
            display_name=prof.display_name,
            commercial_allowed=prof.commercial_allowed,
            license_id=prof.license_id,
            requires_gpu=True,
            input_modalities=prof.input_modalities,
            runner=_make_serving_adapter(model_id),
        )
    return reg


RECON_ADAPTER_REGISTRY: dict[str, ReconAdapterSpec] = _build_adapter_registry()


def run_recon_adapter(
    ctx: ReconStageContext,
    model_id: str,
    *,
    commercial_only: bool = False,
    params: dict[str, Any] | None = None,
) -> ReconStageContext:
    """Execute one registered 3D reconstruction adapter with timing & license enforcement."""
    key = model_id.strip().lower()
    if key not in RECON_ADAPTER_REGISTRY:
        raise ContractValidationError(
            f"Unknown ReconModelAdapter '{model_id}'. Valid: {sorted(RECON_ADAPTER_REGISTRY)}",
            agent_fix_hint="Select a valid model ID from RECON_ADAPTER_REGISTRY.",
        )
    spec = RECON_ADAPTER_REGISTRY[key]
    if commercial_only and not spec.commercial_allowed:
        raise ContractValidationError(
            f"Model '{key}' (license={spec.license_id}) is blocked under commercial_only=True (NEG-RB01).",
            agent_fix_hint="Select commercial models (visual_hull_sdf, instantmesh, triposg, trellis, trellis2).",
        )
    t0 = time.perf_counter()
    out = spec.runner(ctx.clone(), dict(params or {}))
    out.stage_timings_sec[f"recon:{key}"] = round(time.perf_counter() - t0, 5)
    return out


__all__ = [
    "RECON_ADAPTER_REGISTRY",
    "ReconAdapterSpec",
    "reconstruct_visual_hull_cpu",
    "run_recon_adapter",
]
