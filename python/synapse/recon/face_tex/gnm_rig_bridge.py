# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Block-isolated ARKit52 & 15-Viseme <-> GNM v3.0 383-expression calibration bridge (PR-GNM06).

Calibrates linear projection matrices strictly within GNM's 5 disjoint expression blocks:
- Block 1: ``left_eye_region_*`` (100 dims)  <-> left eye / brow / cheek-squint ARKit channels
- Block 2: ``right_eye_region_*`` (100 dims) <-> right eye / brow / cheek-squint ARKit channels
- Block 3: ``lower_face_region_*`` (150 dims) <-> jaw / mouth / nose / cheek-puff & lip visemes
- Block 4: ``tongue_*`` (32 dims)            <-> ``tongueOut`` & ``TH/DD/RR/nn`` tongue visemes
- Block 5: ``pupils_*`` (1 dim)              <-> isolated pupil dilation (0 for speech/ARKit52)

Enforces ``NEG-FT10h``: activating tongue visemes (``TH/DD/RR/nn``) or ``tongueOut`` has
strictly zero weight on eye/brow/forehead expression blocks (vertex bleed ``< 1e-5 m``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from synapse.errors import ContractValidationError
from synapse.models.profiles import ARKIT52_NAMES
from synapse.recon.viseme_performance import STANDARD_VISEMES

if TYPE_CHECKING:
    from synapse.recon.face_tex.gnm_model import GnmHeadModel


def _classify_arkit_block(name: str) -> str:
    """Assign each ARKit52 channel to its isolated GNM anatomical expression block."""
    if name == "tongueOut":
        return "tongue"
    # Note: ARKit52 Left/Right follow subject anatomical chirality (same as GNM left/right groups!)
    if name.endswith("Left") and (
        name.startswith("eye") or name.startswith("brow") or name == "cheekSquintLeft"
    ):
        return "left_eye"
    if name.endswith("Right") and (
        name.startswith("eye") or name.startswith("brow") or name == "cheekSquintRight"
    ):
        return "right_eye"
    if name == "browInnerUp":
        return "both_eyes"
    return "lower_face"


def _classify_viseme_blocks(token: str) -> tuple[str, ...]:
    """Assign each of the 15 standard visemes to its allowed GNM expression block(s)."""
    if token == "sil":
        return ()
    if token in ("TH", "DD", "RR", "nn"):
        return ("tongue",)
    if token in ("CH", "SS"):
        return ("lower_face", "tongue")
    return ("lower_face",)


def _ridge_fit_block(
    block_basis: np.ndarray,
    target_delta: np.ndarray,
    *,
    ridge_lambda: float = 1e-3,
    max_norm: float = 1.5,
) -> np.ndarray:
    """Solve ``min_w || sum_k w_k B[k] - dV ||^2 + lambda ||w||^2`` for ``B: (K, M, 3)``."""
    k_dim = int(block_basis.shape[0])
    if k_dim == 0 or block_basis.shape[1] == 0:
        return np.zeros(k_dim, dtype=np.float64)
    a_mat = block_basis.reshape(k_dim, -1).astype(np.float64)  # (K, 3M)
    b_vec = target_delta.reshape(-1).astype(np.float64)  # (3M,)
    gram = a_mat @ a_mat.T + float(ridge_lambda) * np.eye(k_dim, dtype=np.float64)
    rhs = a_mat @ b_vec
    w = np.linalg.solve(gram, rhs)
    nrm = float(np.linalg.norm(w))
    if nrm > max_norm and nrm > 1e-8:
        w = w * (max_norm / nrm)
    return np.asarray(w, dtype=np.float64)


def _target_displacement_for_arkit(
    name: str,
    verts: np.ndarray,
    v_mask: np.ndarray,
) -> np.ndarray:
    """Synthesize a physically grounded 3D target displacement ``(M, 3)`` on masked vertices."""
    pts = verts[v_mask].astype(np.float64)
    m = pts.shape[0]
    delta = np.zeros((m, 3), dtype=np.float64)
    if m == 0:
        return delta

    center = np.mean(pts, axis=0)
    rel = pts - center[None, :]
    span = np.maximum(np.max(pts, axis=0) - np.min(pts, axis=0), 1e-4)
    rn = rel / span[None, :]  # normalized [-0.5, 0.5]

    if name == "tongueOut":
        delta[:, 2] = 0.018  # protrude +Z
        delta[:, 1] = -0.003
    elif name.startswith("jawOpen"):
        lower = np.clip(-rn[:, 1] + 0.5, 0.0, 1.0)
        delta[:, 1] = -0.018 * lower
        delta[:, 2] = -0.004 * lower
    elif name == "jawForward":
        lower = np.clip(-rn[:, 1] + 0.5, 0.0, 1.0)
        delta[:, 2] = 0.010 * lower
    elif name in ("jawLeft", "jawRight"):
        sign = 1.0 if name == "jawLeft" else -1.0
        lower = np.clip(-rn[:, 1] + 0.5, 0.0, 1.0)
        delta[:, 0] = sign * 0.010 * lower
    elif name.startswith("mouthSmile"):
        side = 1.0 if name.endswith("Left") else -1.0
        corner = np.clip(side * rn[:, 0] + 0.25, 0.0, 1.0)
        delta[:, 0] = side * 0.008 * corner
        delta[:, 1] = 0.009 * corner
        delta[:, 2] = -0.003 * corner
    elif name.startswith("mouthFrown"):
        side = 1.0 if name.endswith("Left") else -1.0
        corner = np.clip(side * rn[:, 0] + 0.25, 0.0, 1.0)
        delta[:, 1] = -0.008 * corner
    elif name == "mouthPucker":
        delta[:, 0] = -0.009 * rn[:, 0]
        delta[:, 2] = 0.010 * np.exp(-2.0 * rn[:, 0] ** 2)
    elif name == "mouthFunnel":
        delta[:, 2] = 0.009
        delta[:, 1] = 0.004 * np.sign(rn[:, 1])
    elif name.startswith("mouthUpperUp"):
        upper = np.clip(rn[:, 1] + 0.4, 0.0, 1.0)
        delta[:, 1] = 0.007 * upper
    elif name.startswith("mouthLowerDown"):
        lower = np.clip(-rn[:, 1] + 0.4, 0.0, 1.0)
        delta[:, 1] = -0.008 * lower
    elif name == "mouthClose":
        delta[:, 1] = -0.006 * rn[:, 1]
    elif name.startswith("mouth"):
        side = 1.0 if name.endswith("Left") else (-1.0 if name.endswith("Right") else 0.0)
        delta[:, 0] = side * 0.005
        delta[:, 2] = 0.004 * (1.0 - np.abs(rn[:, 0]))
    elif name.startswith("noseSneer"):
        side = 1.0 if name.endswith("Left") else -1.0
        w_side = np.clip(side * rn[:, 0] + 0.5, 0.0, 1.0)
        delta[:, 1] = 0.006 * w_side
    elif name == "cheekPuff":
        delta[:, 0] = 0.008 * np.sign(rn[:, 0])
        delta[:, 2] = 0.006
    elif name.startswith("browDown"):
        delta[:, 1] = -0.007
    elif name.startswith("brow"):
        delta[:, 1] = 0.008
    elif name.startswith("eyeBlink"):
        upper = rn[:, 1] > 0.0
        delta[upper, 1] = -0.007
        delta[~upper, 1] = 0.002
    elif name.startswith("eyeWide"):
        upper = rn[:, 1] > 0.0
        delta[upper, 1] = 0.005
        delta[~upper, 1] = -0.003
    elif name.startswith("eyeSquint") or name.startswith("cheekSquint"):
        lower = rn[:, 1] < 0.0
        delta[lower, 1] = 0.005
        delta[:, 2] = 0.002
    elif name.startswith("eyeLookUp"):
        delta[:, 1] = 0.004
    elif name.startswith("eyeLookDown"):
        delta[:, 1] = -0.004
    elif name.startswith("eyeLookIn"):
        side = -1.0 if name.endswith("Left") else 1.0
        delta[:, 0] = side * 0.004
    elif name.startswith("eyeLookOut"):
        side = 1.0 if name.endswith("Left") else -1.0
        delta[:, 0] = side * 0.004
    else:
        delta[:, 1] = 0.003
    return delta


def _target_displacement_for_viseme(
    token: str,
    block_name: str,
    verts: np.ndarray,
    v_mask: np.ndarray,
) -> np.ndarray:
    """Synthesize a physically grounded 3D target displacement for a viseme on a specific block."""
    pts = verts[v_mask].astype(np.float64)
    m = pts.shape[0]
    delta = np.zeros((m, 3), dtype=np.float64)
    if m == 0:
        return delta

    center = np.mean(pts, axis=0)
    rel = pts - center[None, :]
    span = np.maximum(np.max(pts, axis=0) - np.min(pts, axis=0), 1e-4)
    rn = rel / span[None, :]

    if block_name == "tongue":
        tip = np.clip(rn[:, 2] + 0.5, 0.0, 1.0)
        if token == "TH":
            delta[:, 2] = 0.015 * tip  # dental protrusion
            delta[:, 1] = 0.002 * tip
        elif token == "DD":
            delta[:, 1] = 0.012 * tip  # alveolar tip elevation
            delta[:, 2] = 0.004 * tip
        elif token == "nn":
            delta[:, 1] = 0.010 * tip
            delta[:, 2] = 0.002 * tip
        elif token == "RR":
            delta[:, 1] = 0.008 * tip  # retroflex curl back & up
            delta[:, 2] = -0.010 * tip
        else:  # SS / CH secondary tongue blade groove
            delta[:, 1] = 0.006 * tip
            delta[:, 2] = 0.003 * tip
        return delta

    # lower_face lip/jaw articulation
    lower = np.clip(-rn[:, 1] + 0.5, 0.0, 1.0)
    if token == "PP":
        delta[:, 1] = -0.005 * rn[:, 1]  # bilabial press
        delta[:, 2] = -0.003
    elif token == "FF":
        delta[:, 1] = 0.005 * lower  # lower lip tucked under upper teeth
        delta[:, 2] = -0.005 * lower
    elif token == "aa":
        delta[:, 1] = -0.016 * lower  # wide open jaw
    elif token == "E":
        delta[:, 0] = 0.006 * np.sign(rn[:, 0])
        delta[:, 1] = -0.008 * lower
    elif token == "ih":
        delta[:, 0] = 0.007 * np.sign(rn[:, 0])
        delta[:, 1] = -0.005 * lower
    elif token == "oh":
        delta[:, 0] = -0.006 * rn[:, 0]
        delta[:, 1] = -0.010 * lower
        delta[:, 2] = 0.007
    elif token == "ou":
        delta[:, 0] = -0.009 * rn[:, 0]
        delta[:, 2] = 0.010
    elif token == "kk":
        delta[:, 1] = -0.007 * lower
    elif token in ("CH", "SS"):
        delta[:, 0] = 0.004 * np.sign(rn[:, 0])
        delta[:, 2] = 0.004
    return delta


@dataclass(frozen=True)
class GnmExpressionBridge:
    """5-block isolated bidirectional bridge between ARKit52, 15-Visemes, and GNM expressions."""

    expression_dim: int
    arkit52_names: tuple[str, ...]
    viseme15_names: tuple[str, ...]
    viseme15_to_gnm_expr: np.ndarray  # (15, E) float32
    arkit52_to_gnm_expr: np.ndarray  # (52, E) float32
    gnm_expr_to_arkit52: np.ndarray  # (E, 52) float32
    block_indices: dict[str, np.ndarray]

    @classmethod
    def from_model(
        cls,
        model: GnmHeadModel,
        *,
        ridge_lambda: float = 1e-3,
    ) -> GnmExpressionBridge:
        """Calibrate 5-block isolated projection matrices directly from a loaded ``GnmHeadModel``."""
        e_dim = model.expression_dim
        exp_names = model.expression_names

        blocks: dict[str, np.ndarray] = {
            "left_eye": np.asarray(
                [i for i, n in enumerate(exp_names) if n.startswith("left_eye_region_")],
                dtype=np.int64,
            ),
            "right_eye": np.asarray(
                [i for i, n in enumerate(exp_names) if n.startswith("right_eye_region_")],
                dtype=np.int64,
            ),
            "lower_face": np.asarray(
                [i for i, n in enumerate(exp_names) if n.startswith("lower_face_region_")],
                dtype=np.int64,
            ),
            "tongue": np.asarray(
                [i for i, n in enumerate(exp_names) if n.startswith("tongue_")],
                dtype=np.int64,
            ),
            "pupils": np.asarray(
                [i for i, n in enumerate(exp_names) if n.startswith("pupils_")],
                dtype=np.int64,
            ),
        }

        def _safe_v_mask(*expr: str) -> np.ndarray:
            try:
                m = model.vertex_group_mask(*expr)
                if np.any(m):
                    return m
            except KeyError:
                pass
            return np.ones(model.num_vertices, dtype=np.bool_)

        block_v_masks: dict[str, np.ndarray] = {
            "left_eye": _safe_v_mask("left_orbital_region", "left_brow_region"),
            "right_eye": _safe_v_mask("right_orbital_region", "right_brow_region"),
            "lower_face": _safe_v_mask(
                "upper_lip_region", "lower_lip_region", "chin_region", "mouth_sock"
            ),
            "tongue": _safe_v_mask("tongue"),
        }

        verts = model.template_vertex_positions
        expr_basis = model.expression_basis

        # 1) Calibrate arkit52_to_gnm_expr (52, E) strictly per block
        arkit_mat = np.zeros((len(ARKIT52_NAMES), e_dim), dtype=np.float64)
        for row_i, ch_name in enumerate(ARKIT52_NAMES):
            blk = _classify_arkit_block(ch_name)
            target_blocks = ("left_eye", "right_eye") if blk == "both_eyes" else (blk,)
            for b_key in target_blocks:
                b_idx = blocks[b_key]
                if b_idx.size == 0:
                    continue
                vm = block_v_masks[b_key]
                b_basis = expr_basis[b_idx][:, vm, :]
                tgt = _target_displacement_for_arkit(ch_name, verts, vm)
                arkit_mat[row_i, b_idx] = _ridge_fit_block(b_basis, tgt, ridge_lambda=ridge_lambda)

        # 2) Calibrate viseme15_to_gnm_expr (15, E) strictly per block (NEG-FT10h isolation)
        vis_mat = np.zeros((len(STANDARD_VISEMES), e_dim), dtype=np.float64)
        for row_i, tok in enumerate(STANDARD_VISEMES):
            for b_key in _classify_viseme_blocks(tok):
                b_idx = blocks[b_key]
                if b_idx.size == 0:
                    continue
                vm = block_v_masks[b_key]
                b_basis = expr_basis[b_idx][:, vm, :]
                tgt = _target_displacement_for_viseme(tok, b_key, verts, vm)
                vis_mat[row_i, b_idx] = _ridge_fit_block(b_basis, tgt, ridge_lambda=ridge_lambda)

        # 3) Damped pseudoinverse gnm_expr_to_arkit52 (E, 52) preserving block sparsity
        n_ar = arkit_mat.shape[0]
        gram_ar = arkit_mat @ arkit_mat.T + 1e-2 * np.eye(n_ar, dtype=np.float64)
        inv_mat = arkit_mat.T @ np.linalg.inv(gram_ar)  # (E, 52)

        return cls(
            expression_dim=e_dim,
            arkit52_names=ARKIT52_NAMES,
            viseme15_names=STANDARD_VISEMES,
            viseme15_to_gnm_expr=vis_mat.astype(np.float32),
            arkit52_to_gnm_expr=arkit_mat.astype(np.float32),
            gnm_expr_to_arkit52=inv_mat.astype(np.float32),
            block_indices=blocks,
        )

    def visemes_to_expression(self, viseme_weights: np.ndarray) -> np.ndarray:
        """Project ``(..., 15)`` viseme weights into ``(..., E)`` GNM expression coefficients."""
        w = np.asarray(viseme_weights, dtype=np.float32)
        if w.shape[-1] != len(self.viseme15_names):
            raise ContractValidationError(
                f"Expected viseme weights last dim {len(self.viseme15_names)}, got {w.shape}"
            )
        return np.asarray(w @ self.viseme15_to_gnm_expr, dtype=np.float32)

    def arkit52_to_expression(self, arkit_weights: np.ndarray | dict[str, float]) -> np.ndarray:
        """Project ARKit52 vector ``(..., 52)`` or name->weight dict into GNM expressions."""
        if isinstance(arkit_weights, dict):
            vec = np.array(
                [float(arkit_weights.get(name, 0.0)) for name in self.arkit52_names],
                dtype=np.float32,
            )
            return np.asarray(vec @ self.arkit52_to_gnm_expr, dtype=np.float32)
        arr = np.asarray(arkit_weights, dtype=np.float32)
        if arr.shape[-1] != len(self.arkit52_names):
            raise ContractValidationError(
                f"Expected ARKit52 weights last dim {len(self.arkit52_names)}, got {arr.shape}"
            )
        return np.asarray(arr @ self.arkit52_to_gnm_expr, dtype=np.float32)

    def expression_to_arkit52(self, expr_coeffs: np.ndarray) -> dict[str, float]:
        """Project a ``(E,)`` GNM expression vector into clipped ``[0, 1]`` ARKit52 weights."""
        e_vec = np.asarray(expr_coeffs, dtype=np.float32).reshape(-1)
        if e_vec.shape[0] != self.expression_dim:
            raise ContractValidationError(
                f"Expected GNM expression dim {self.expression_dim}, got {e_vec.shape[0]}"
            )
        vals = np.clip(e_vec @ self.gnm_expr_to_arkit52, 0.0, 1.0)
        return {name: float(vals[i]) for i, name in enumerate(self.arkit52_names)}

    def build_arkit52_vertex_deltas(self, model: GnmHeadModel) -> np.ndarray:
        """Synthesize ``(52, V, 3)`` float32 morph-target vertex deltas across all GNM vertices."""
        if model.expression_dim != self.expression_dim:
            raise ContractValidationError(
                f"Bridge expression_dim {self.expression_dim} != model {model.expression_dim}"
            )
        deltas_flat = self.arkit52_to_gnm_expr @ model._expr_basis_flat
        return np.asarray(deltas_flat.reshape(52, model.num_vertices, 3), dtype=np.float32)


__all__ = ["GnmExpressionBridge"]
