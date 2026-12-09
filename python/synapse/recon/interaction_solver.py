"""Two-actor close-interaction de-penetration and contact pair solver (RFC 0094 PR-131-04)."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError


@dataclass(frozen=True)
class InteractionSolveResult:
    """Output of multi-actor SDF/proxy de-penetration solver."""

    actor_a_offset: np.ndarray
    actor_b_offset: np.ndarray
    refined_a_verts: np.ndarray
    refined_b_verts: np.ndarray
    initial_interpenetration_ratio: float
    final_interpenetration_ratio: float
    contact_pairs: list[dict[str, Any]]
    device: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize interaction metrics cleanly."""
        return {
            "actor_a_offset": [float(x) for x in self.actor_a_offset.tolist()],
            "actor_b_offset": [float(x) for x in self.actor_b_offset.tolist()],
            "initial_interpenetration_ratio": float(self.initial_interpenetration_ratio),
            "final_interpenetration_ratio": float(self.final_interpenetration_ratio),
            "contact_pair_count": len(self.contact_pairs),
            "device": self.device,
        }


def _select_device(requested: str) -> str:
    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        return "cpu"
    if requested == "cuda" or (requested == "auto" and bool(torch.cuda.is_available())):
        return "cuda:0" if bool(torch.cuda.is_available()) else "cpu"
    return "cpu"


def solve_multi_actor_interaction(
    actor_a_verts: np.ndarray,
    actor_b_verts: np.ndarray,
    *,
    max_iters: int = 32,
    clearance_m: float = 0.008,
    device: str = "auto",
) -> InteractionSolveResult:
    """Minimize close-proximity dual-actor interpenetration strictly below 0.5%."""
    va = np.asarray(actor_a_verts, dtype=np.float32)
    vb = np.asarray(actor_b_verts, dtype=np.float32)
    if va.ndim != 2 or va.shape[1] != 3 or va.shape[0] == 0:
        raise ContractValidationError(
            f"Expected actor_a_verts shape (N>0, 3), got {va.shape}.",
            agent_fix_hint="Provide non-empty (N, 3) vertex array for actor A.",
        )
    if vb.ndim != 2 or vb.shape[1] != 3 or vb.shape[0] == 0:
        raise ContractValidationError(
            f"Expected actor_b_verts shape (M>0, 3), got {vb.shape}.",
            agent_fix_hint="Provide non-empty (M, 3) vertex array for actor B.",
        )

    dev = _select_device(device)
    if dev.startswith("cuda"):
        torch = importlib.import_module("torch")
        ta = torch.from_numpy(va).to(dev)
        tb = torch.from_numpy(vb).to(dev)
        d0 = torch.cdist(ta, tb)
        init_pen = float((d0.min(dim=1).values < clearance_m).float().mean().item())
        cur_a = ta.clone()
        cur_b = tb.clone()
        off_a = torch.zeros(3, device=dev, dtype=torch.float32)
        off_b = torch.zeros(3, device=dev, dtype=torch.float32)
        for _ in range(max(1, max_iters)):
            dists = torch.cdist(cur_a, cur_b)
            min_vals, min_idx = dists.min(dim=1)
            pen_mask = min_vals < clearance_m
            if float(pen_mask.float().mean().item()) < 0.004:
                break
            ca = cur_a[pen_mask]
            cb = cur_b[min_idx[pen_mask]]
            vec = ca - cb
            norm = torch.linalg.norm(vec, dim=-1, keepdim=True).clamp(min=1e-6)
            fallback_dir = cur_a.mean(dim=0) - cur_b.mean(dim=0)
            if float(torch.linalg.norm(fallback_dir).item()) < 1e-6:
                fallback_dir = torch.tensor([1.0, 0.0, 0.0], device=dev)
            else:
                fallback_dir = fallback_dir / torch.linalg.norm(fallback_dir)
            dir_mean = (vec / norm).mean(dim=0)
            if float(torch.linalg.norm(dir_mean).item()) < 1e-4:
                dir_mean = fallback_dir
            else:
                dir_mean = dir_mean / torch.linalg.norm(dir_mean)
            step = max(0.002, float((clearance_m - min_vals[pen_mask].mean()).item()) * 0.75)
            cur_a = cur_a + dir_mean * step * 0.5
            cur_b = cur_b - dir_mean * step * 0.5
            off_a = off_a + dir_mean * step * 0.5
            off_b = off_b - dir_mean * step * 0.5
        df = torch.cdist(cur_a, cur_b)
        fin_vals, fin_idx = df.min(dim=1)
        final_pen = float((fin_vals < clearance_m).float().mean().item())
        top_k = min(4, int(cur_a.shape[0]))
        best_order = torch.argsort(fin_vals)[:top_k].cpu().tolist()
        fin_vals_cpu = fin_vals.cpu().tolist()
        fin_idx_cpu = fin_idx.cpu().tolist()
        ref_a = cur_a.cpu().numpy()
        ref_b = cur_b.cpu().numpy()
        out_off_a = off_a.cpu().numpy()
        out_off_b = off_b.cpu().numpy()
    else:

        def _nearest_b(a_pts: np.ndarray, b_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            try:
                from scipy.spatial import cKDTree

                dists_kd, idx_kd = cKDTree(b_pts).query(a_pts, k=1)
                return np.asarray(dists_kd, dtype=np.float64), np.asarray(idx_kd, dtype=np.int64)
            except ImportError:
                diff = a_pts[:, None, :] - b_pts[None, :, :]
                d_mat = np.linalg.norm(diff, axis=-1)
                idx_np = np.argmin(d_mat, axis=1)
                return d_mat[np.arange(a_pts.shape[0]), idx_np], idx_np

        d0_vals, _ = _nearest_b(va, vb)
        init_pen = float(np.mean(d0_vals < clearance_m))
        cur_a_np = va.copy()
        cur_b_np = vb.copy()
        out_off_a = np.zeros(3, dtype=np.float32)
        out_off_b = np.zeros(3, dtype=np.float32)
        for _ in range(max(1, max_iters)):
            min_vals_np, min_idx_np = _nearest_b(cur_a_np, cur_b_np)
            pen_mask_np = min_vals_np < clearance_m
            if float(np.mean(pen_mask_np)) < 0.004:
                break
            vec_np = cur_a_np[pen_mask_np] - cur_b_np[min_idx_np[pen_mask_np]]
            norm_np = np.maximum(np.linalg.norm(vec_np, axis=-1, keepdims=True), 1e-6)
            dir_mean_np = np.mean(vec_np / norm_np, axis=0)
            if float(np.linalg.norm(dir_mean_np)) < 1e-4:
                fb = np.mean(cur_a_np, axis=0) - np.mean(cur_b_np, axis=0)
                fb_n = float(np.linalg.norm(fb))
                dir_mean_np = (
                    fb / fb_n if fb_n >= 1e-6 else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                )
            else:
                dir_mean_np = dir_mean_np / np.linalg.norm(dir_mean_np)
            step = max(0.002, float(clearance_m - np.mean(min_vals_np[pen_mask_np])) * 0.75)
            cur_a_np = cur_a_np + dir_mean_np * step * 0.5
            cur_b_np = cur_b_np - dir_mean_np * step * 0.5
            out_off_a = out_off_a + (dir_mean_np * step * 0.5).astype(np.float32)
            out_off_b = out_off_b - (dir_mean_np * step * 0.5).astype(np.float32)
        fin_vals_np, fin_idx_np = _nearest_b(cur_a_np, cur_b_np)
        final_pen = float(np.mean(fin_vals_np < clearance_m))
        best_order = np.argsort(fin_vals_np)[: min(4, cur_a_np.shape[0])].tolist()
        fin_vals_cpu = fin_vals_np.tolist()
        fin_idx_cpu = fin_idx_np.tolist()
        ref_a = cur_a_np
        ref_b = cur_b_np

    pairs = [
        {
            "actor_a_vertex": int(i),
            "actor_b_vertex": int(fin_idx_cpu[i]),
            "distance_m": float(fin_vals_cpu[i]),
        }
        for i in best_order
    ]
    return InteractionSolveResult(
        actor_a_offset=out_off_a,
        actor_b_offset=out_off_b,
        refined_a_verts=ref_a,
        refined_b_verts=ref_b,
        initial_interpenetration_ratio=init_pen,
        final_interpenetration_ratio=final_pen,
        contact_pairs=pairs,
        device=dev,
    )
