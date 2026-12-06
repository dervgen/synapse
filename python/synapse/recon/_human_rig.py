"""Humanoid 65-bone rig, wearable taxonomy, skinning, materials, and body-skin templates."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.models.profiles import ARKIT52_NAMES
from synapse.recon.types import MocapKinematics

ARKIT52_BLENDSHAPE_NAMES: tuple[str, ...] = ARKIT52_NAMES

# 15-class HumanApparelParser taxonomy -> WearableSlot mapping (DESIGN-0093-01 §2.1)
WEARABLE_PART_LABEL_MAP: dict[int, tuple[str, ...]] = {
    0: ("background",),
    1: ("body_skin",),
    2: ("hair_scalp",),
    3: ("hair_accessory",),
    4: ("apparel_inner",),
    5: ("apparel_mid",),
    6: ("apparel_outer",),
    7: ("hosiery",),
    8: ("footwear",),
    9: ("necklace",),
    10: ("bracelet_l", "bracelet_r"),
    11: ("anklet_l", "anklet_r"),
    12: ("brooch",),
    13: ("earring_l", "earring_r", "ring"),
    14: ("gloves",),
}

# Slot -> (layer, attachment_mode, rfc0091_material_category, min_clearance_mm)
WEARABLE_SLOT_DEFAULTS: dict[str, tuple[int, str, int, float]] = {
    "body_skin": (0, "skinned_shared", 1, 0.0),
    "hair_scalp": (5, "skinned_shared", 3, 0.0),
    "hair_accessory": (6, "surface_pin", 14, 1.0),
    "hosiery": (10, "skinned_shared", 4, 1.0),
    "apparel_inner": (20, "skinned_shared", 0, 1.5),
    "apparel_mid": (30, "skinned_shared", 5, 2.0),
    "footwear": (35, "skinned_shared", 6, 1.0),
    "gloves": (38, "skinned_shared", 6, 1.5),
    "apparel_outer": (40, "skinned_shared", 6, 3.0),
    "necklace": (50, "bone_socket", 9, 1.5),
    "brooch": (60, "surface_pin", 9, 1.0),
    "bracelet_l": (55, "bone_socket", 9, 1.5),
    "bracelet_r": (55, "bone_socket", 9, 1.5),
    "anklet_l": (55, "bone_socket", 9, 1.5),
    "anklet_r": (55, "bone_socket", 9, 1.5),
    "earring_l": (58, "bone_socket", 9, 1.0),
    "earring_r": (58, "bone_socket", 9, 1.0),
    "ring": (58, "bone_socket", 9, 1.5),
    "custom": (255, "skinned_shared", 0, 1.0),
}

HUMANOID_SKELETON_SPEC: tuple[tuple[str, int, tuple[float, float, float]], ...] = (
    ("pelvis", -1, (0.0, 0.90, 0.0)),           # 0
    ("spine_01", 0, (0.0, 0.12, 0.0)),          # 1
    ("spine_02", 1, (0.0, 0.14, 0.0)),          # 2
    ("chest", 2, (0.0, 0.16, 0.0)),             # 3
    ("neck", 3, (0.0, 0.16, 0.0)),              # 4
    ("head", 4, (0.0, 0.12, 0.0)),              # 5
    ("jaw", 5, (0.0, 0.04, 0.05)),              # 6
    ("eye_l", 5, (0.03, 0.08, 0.07)),           # 7
    ("eye_r", 5, (-0.03, 0.08, 0.07)),          # 8
    ("clavicle_l", 3, (0.06, 0.10, 0.0)),       # 9
    ("upper_arm_l", 9, (0.12, 0.02, 0.0)),      # 10
    ("forearm_l", 10, (0.26, 0.0, 0.0)),        # 11
    ("hand_l", 11, (0.24, 0.0, 0.0)),           # 12
    ("thumb_01_l", 12, (0.03, -0.01, 0.03)),    # 13
    ("thumb_02_l", 13, (0.025, 0.0, 0.02)),     # 14
    ("thumb_03_l", 14, (0.02, 0.0, 0.015)),     # 15
    ("index_01_l", 12, (0.08, 0.0, 0.02)),      # 16
    ("index_02_l", 16, (0.035, 0.0, 0.0)),      # 17
    ("index_03_l", 17, (0.025, 0.0, 0.0)),      # 18
    ("middle_01_l", 12, (0.085, 0.0, 0.005)),   # 19
    ("middle_02_l", 19, (0.04, 0.0, 0.0)),      # 20
    ("middle_03_l", 20, (0.028, 0.0, 0.0)),     # 21
    ("ring_01_l", 12, (0.08, 0.0, -0.01)),      # 22
    ("ring_02_l", 22, (0.036, 0.0, 0.0)),       # 23
    ("ring_03_l", 23, (0.024, 0.0, 0.0)),       # 24
    ("pinky_01_l", 12, (0.072, 0.0, -0.025)),   # 25
    ("pinky_02_l", 25, (0.028, 0.0, 0.0)),      # 26
    ("pinky_03_l", 26, (0.02, 0.0, 0.0)),       # 27
    ("clavicle_r", 3, (-0.06, 0.10, 0.0)),      # 28
    ("upper_arm_r", 28, (-0.12, 0.02, 0.0)),    # 29
    ("forearm_r", 29, (-0.26, 0.0, 0.0)),       # 30
    ("hand_r", 30, (-0.24, 0.0, 0.0)),          # 31
    ("thumb_01_r", 31, (-0.03, -0.01, 0.03)),   # 32
    ("thumb_02_r", 32, (-0.025, 0.0, 0.02)),    # 33
    ("thumb_03_r", 33, (-0.02, 0.0, 0.015)),    # 34
    ("index_01_r", 31, (-0.08, 0.0, 0.02)),     # 35
    ("index_02_r", 35, (-0.035, 0.0, 0.0)),     # 36
    ("index_03_r", 36, (-0.025, 0.0, 0.0)),     # 37
    ("middle_01_r", 31, (-0.085, 0.0, 0.005)),  # 38
    ("middle_02_r", 38, (-0.04, 0.0, 0.0)),     # 39
    ("middle_03_r", 39, (-0.028, 0.0, 0.0)),    # 40
    ("ring_01_r", 31, (-0.08, 0.0, -0.01)),     # 41
    ("ring_02_r", 41, (-0.036, 0.0, 0.0)),      # 42
    ("ring_03_r", 42, (-0.024, 0.0, 0.0)),      # 43
    ("pinky_01_r", 31, (-0.072, 0.0, -0.025)),  # 44
    ("pinky_02_r", 44, (-0.028, 0.0, 0.0)),     # 45
    ("pinky_03_r", 45, (-0.02, 0.0, 0.0)),      # 46
    ("forearm_twist_l", 11, (0.12, 0.0, 0.0)),  # 47
    ("forearm_twist_r", 30, (-0.12, 0.0, 0.0)), # 48
    ("thigh_l", 0, (0.10, -0.05, 0.0)),         # 49
    ("shin_l", 49, (0.0, -0.40, 0.0)),          # 50
    ("ankle_l", 50, (0.0, -0.36, 0.0)),         # 51
    ("foot_l", 51, (0.0, -0.04, 0.04)),         # 52
    ("heel_l", 51, (0.0, -0.06, -0.04)),        # 53
    ("ball_l", 52, (0.0, -0.02, 0.07)),         # 54
    ("toe_base_l", 54, (0.0, 0.0, 0.04)),       # 55
    ("toe_end_l", 55, (0.0, 0.0, 0.03)),        # 56
    ("thigh_r", 0, (-0.10, -0.05, 0.0)),        # 57
    ("shin_r", 57, (0.0, -0.40, 0.0)),          # 58
    ("ankle_r", 58, (0.0, -0.36, 0.0)),         # 59
    ("foot_r", 59, (0.0, -0.04, 0.04)),         # 60
    ("heel_r", 59, (0.0, -0.06, -0.04)),        # 61
    ("ball_r", 60, (0.0, -0.02, 0.07)),         # 62
    ("toe_base_r", 62, (0.0, 0.0, 0.04)),       # 63
    ("toe_end_r", 63, (0.0, 0.0, 0.03)),        # 64
)


@dataclass(frozen=True)
class ComposableHumanExportReport:
    """Summary of exported composable human GLB + wardrobe manifest bundle."""

    glb_path: Path
    manifest_path: Path
    submesh_count: int
    vertex_count: int
    triangle_count: int
    bone_count: int
    animation_count: int
    has_u16_joints: bool
    has_skin: bool
    has_wearable_manifest: bool
    texture_roles: tuple[str, ...] = ()
    morph_target_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "character_glb": str(self.glb_path),
            "wardrobe_manifest": str(self.manifest_path),
            "submesh_count": self.submesh_count,
            "vertex_count": self.vertex_count,
            "triangle_count": self.triangle_count,
            "bone_count": self.bone_count,
            "animation_count": self.animation_count,
            "has_u16_joints": self.has_u16_joints,
            "has_skin": self.has_skin,
            "has_wearable_manifest": self.has_wearable_manifest,
            "texture_roles": list(self.texture_roles),
            "morph_target_count": self.morph_target_count,
        }


def build_default_humanoid_skeleton() -> list[dict[str, Any]]:
    """Return the standard 65-joint HUMANOID bind hierarchy for @aether GltfWriter."""
    return [
        {"name": name, "parent_index": parent, "position": list(pos)}
        for name, parent, pos in HUMANOID_SKELETON_SPEC
    ]


def _normalize_triangles_and_normals(
    vertices: np.ndarray,
    faces: np.ndarray,
    normals: np.ndarray | None,
    uvs: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized quad->tri expansion and default normal/UV synthesis."""
    verts = np.asarray(vertices, dtype=np.float64)
    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise ContractValidationError(
            f"Expected vertices shape (V>=3, 3), got {verts.shape}.",
            agent_fix_hint="Provide non-empty vertex array with shape (V, 3).",
        )
    if not bool(np.all(np.isfinite(verts))):
        raise ContractValidationError(
            "Vertex positions contain NaN or Inf.",
            agent_fix_hint="Sanitize mesh vertices before exporting GLB.",
        )

    f_raw = np.asarray(faces, dtype=np.int64)
    if f_raw.ndim != 2 or f_raw.shape[0] == 0:
        raise ContractValidationError(
            f"Expected non-empty faces array, got {f_raw.shape}.",
            agent_fix_hint="Provide triangle or quad face index array.",
        )
    if f_raw.shape[1] == 4:
        tris = np.concatenate([f_raw[:, [0, 1, 2]], f_raw[:, [0, 2, 3]]], axis=0)
    elif f_raw.shape[1] == 3:
        tris = f_raw
    else:
        raise ContractValidationError(
            f"Expected triangular or quad faces (F, 3|4), got {f_raw.shape}.",
            agent_fix_hint="Provide triangle or quad faces.",
        )
    nv = int(verts.shape[0])
    if bool(np.any(tris < 0)) or bool(np.any(tris >= nv)):
        raise ContractValidationError(
            "Face index out of vertex bounds.",
            agent_fix_hint="Check face index bounds against vertex count.",
        )

    if normals is not None and np.asarray(normals).shape == (nv, 3):
        norms = np.asarray(normals, dtype=np.float64)
    else:
        norms = np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (nv, 1))

    if uvs is not None and np.asarray(uvs).shape == (nv, 2):
        uv_arr = np.asarray(uvs, dtype=np.float64)
    else:
        spans = np.ptp(verts[:, :2], axis=0)
        spans = np.where(spans > 1e-6, spans, 1.0)
        mins = np.min(verts[:, :2], axis=0)
        uv_arr = np.clip((verts[:, :2] - mins) / spans, 0.0, 1.0)

    return verts, tris, norms, uv_arr


def compute_rigid_humanoid_skinning(
    vertices: np.ndarray,
    num_joints: int = 65,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute vectorized smooth 4-bone humanoid LBS weights over vertex Y bands."""
    if num_joints < 1 or num_joints > 65535:
        raise ContractValidationError(
            f"Invalid joint count {num_joints}; expected [1, 65535].",
            agent_fix_hint="Supply between 1 and 65535 skeleton joints.",
        )
    verts = np.asarray(vertices, dtype=np.float64)
    nv = int(verts.shape[0])
    y = verts[:, 1]
    y_min = float(np.min(y))
    y_max = float(np.max(y))
    span = y_max - y_min
    t = (y - y_min) / span if span > 1e-6 else np.full(nv, 0.5, dtype=np.float64)

    if num_joints >= 65:
        j0 = np.where(
            t < 0.35,
            np.where(verts[:, 0] >= 0.0, 49, 57),
            np.where(t < 0.65, 1, np.where(t < 0.85, 3, 5)),
        )
        j1 = np.where(t < 0.35, 0, np.where(t < 0.85, np.where(verts[:, 0] >= 0.0, 10, 29), 4))
        j2 = np.where(t < 0.35, np.where(verts[:, 0] >= 0.0, 50, 58), 2)
        j3 = np.where(t < 0.85, 3, 2)
        bone_indices = np.stack([j0, j1, j2, j3], axis=1).astype(np.int32)
        bone_weights = np.tile(np.array([[0.6, 0.25, 0.1, 0.05]], dtype=np.float64), (nv, 1))
    elif num_joints >= 17:
        j0 = np.where(t < 0.35, np.where(verts[:, 0] >= 0.0, 11, 14), np.where(t < 0.65, 1, 2))
        j1 = np.where(t < 0.35, 0, np.where(t < 0.85, 2, 4))
        j2 = np.where(t < 0.35, np.where(verts[:, 0] >= 0.0, 12, 15), 0)
        j3 = np.where(t < 0.85, 3, 2)
        bone_indices = np.stack([j0, j1, j2, j3], axis=1).astype(np.int32)
        bone_weights = np.tile(np.array([[0.6, 0.25, 0.1, 0.05]], dtype=np.float64), (nv, 1))
    else:
        j0 = np.zeros(nv, dtype=np.int32)
        j1 = np.full(nv, min(1, num_joints - 1), dtype=np.int32)
        bone_indices = np.stack([j0, j1, j0, j0], axis=1)
        bone_weights = np.tile(np.array([[0.75, 0.25, 0.0, 0.0]], dtype=np.float64), (nv, 1))
    return bone_indices, bone_weights


def build_arkit52_morph_targets(vertices: np.ndarray) -> np.ndarray:
    """Synthesize vectorized ARKit 52 facial MorphTarget position deltas ``(52, V, 3)`` float32."""
    v_arr = np.asarray(vertices, dtype=np.float32)
    nv = int(v_arr.shape[0])
    y = v_arr[:, 1]
    y_min = float(np.min(y)) if nv > 0 else 0.0
    span = max(float(np.max(y) - y_min) if nv > 0 else 1.0, 1e-5)
    t_y = ((y - y_min) / span).astype(np.float32)
    head_mask = np.clip((t_y - 0.72) / 0.28, 0.0, 1.0).astype(np.float32)

    phase = (np.arange(len(ARKIT52_BLENDSHAPE_NAMES), dtype=np.float32) * 0.37)[:, None]
    dx = 0.004 * head_mask[None, :] * np.sin(phase + v_arr[None, :, 0] * 4.0)
    dy = 0.005 * head_mask[None, :] * np.cos(phase + t_y[None, :] * 3.0)
    dz = 0.004 * head_mask[None, :] * np.sin(phase * 0.5 + v_arr[None, :, 2] * 4.0)
    return np.stack([dx, dy, dz], axis=-1).astype(np.float32)


def _validate_skinning_inputs(
    *,
    num_vertices: int,
    joints: list[dict[str, Any]],
    bone_indices: Any,
    bone_weights: Any,
    require_skinning: bool,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Validate JOINTS_0/WEIGHTS_0/skeleton strictly (fail-closed for NEG-125-01)."""
    if not joints:
        if require_skinning:
            raise ContractValidationError(
                "Missing skeleton joints/skins: composable human GLB requires >= 1 joint.",
                agent_fix_hint="Supply non-empty skeleton joints before calling export-glb.",
            )
        if bone_indices is not None or bone_weights is not None:
            raise ContractValidationError(
                "Bone weights/indices provided without skeleton joints.",
                agent_fix_hint="Include 'joints' matching bone_indices.",
            )
        return None, None

    if len(joints) > 65535:
        raise ContractValidationError(
            f"Skeleton joint count {len(joints)} exceeds glTF uint16 JOINTS_0 limit (65535).",
            agent_fix_hint="Reduce skeleton joint count to <= 65535.",
        )

    if bone_indices is None or bone_weights is None:
        if require_skinning:
            raise ContractValidationError(
                "Missing JOINTS_0 (bone_indices) or WEIGHTS_0 (bone_weights) with skinning required.",
                agent_fix_hint="Provide (V, 4) bone_indices and normalized bone_weights.",
            )
        return None, None

    idx_arr = np.asarray(bone_indices)
    wt_arr = np.asarray(bone_weights)
    if np.issubdtype(idx_arr.dtype, np.bool_) or idx_arr.dtype.kind not in ("i", "u", "f"):
        raise ContractValidationError(
            f"Unsupported dtype {idx_arr.dtype!r} for bone_indices.",
            agent_fix_hint="Pass finite non-negative integer indices in [0, num_joints).",
        )
    if np.issubdtype(wt_arr.dtype, np.bool_) or wt_arr.dtype.kind not in ("i", "u", "f"):
        raise ContractValidationError(
            f"Unsupported dtype {wt_arr.dtype!r} for bone_weights.",
            agent_fix_hint="Pass normalized finite float weights.",
        )

    idx_f = idx_arr.astype(np.float64, copy=False)
    wt_f = wt_arr.astype(np.float64, copy=False)
    expected = (num_vertices, 4)
    if idx_f.shape != expected or wt_f.shape != expected:
        raise ContractValidationError(
            f"Skinning arrays must have shape {expected}; got indices={idx_f.shape}, weights={wt_f.shape}.",
            agent_fix_hint="Reshape bone_indices and bone_weights to (V, 4).",
        )

    if not bool(np.all(np.isfinite(idx_f))):
        raise ContractValidationError(
            "Invalid joint index in MeshIR/bone_indices: non-finite value (NaN or Inf).",
            agent_fix_hint="Replace NaN/Inf joint indices with valid integer joint IDs.",
        )
    if bool(np.any(idx_f < 0.0)):
        raise ContractValidationError(
            "Invalid joint index in MeshIR/bone_indices: negative index (< 0).",
            agent_fix_hint="Use non-negative joint indices in [0, num_joints).",
        )
    if bool(np.any(np.floor(idx_f) != idx_f)):
        raise ContractValidationError(
            "Invalid fractional float joint index in MeshIR/bone_indices.",
            agent_fix_hint="Joint indices must represent exact integer bone IDs for uint16 JOINTS_0.",
        )
    if bool(np.any(idx_f >= float(len(joints)))):
        raise ContractValidationError(
            f"Out-of-bounds joint index >= num_joints ({len(joints)}).",
            agent_fix_hint="Ensure every joint index is strictly < len(joints).",
        )

    if not bool(np.all(np.isfinite(wt_f))) or bool(np.any(wt_f < 0.0)):
        raise ContractValidationError(
            "Invalid negative or non-finite weight in bone_weights.",
            agent_fix_hint="Use finite non-negative skinning weights.",
        )
    row_sums = np.sum(wt_f, axis=1)
    if bool(np.any(row_sums <= 1e-6)):
        raise ContractValidationError(
            "Zero-weight vertex detected in bone_weights with skinning required.",
            agent_fix_hint="Ensure every vertex has total skin weight > 0 and sums to 1.0.",
        )
    max_sum_err = float(np.max(np.abs(row_sums - 1.0)))
    if max_sum_err > 1e-2:
        raise ContractValidationError(
            f"Unnormalized bone_weights detected (max |sum - 1.0| = {max_sum_err:.4f} > 1e-2).",
            agent_fix_hint="Normalize 4-bone skin weights per vertex so rows sum to 1.0.",
        )
    wt_norm = wt_f / row_sums[:, None]
    return idx_f.astype(np.int32), wt_norm


def partition_humanoid_submeshes_vectorized(
    vertices: np.ndarray,
    tris: np.ndarray,
    part_slots: np.ndarray | list[str] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Partition triangles into ``>= 2`` contiguous SubMeshes without Python vertex loops."""
    num_tris = int(tris.shape[0])
    if num_tris < 2:
        raise ContractValidationError(
            f"Composable human export requires >= 2 triangles to emit >= 2 SubMeshes, got {num_tris}.",
            agent_fix_hint="Provide geometry with at least 2 triangles.",
        )

    label_ids: np.ndarray
    if part_slots is not None and len(part_slots) == num_tris:
        slot_arr = np.asarray(part_slots)
        unique_arr, raw_inverse = np.unique(slot_arr, return_inverse=True)
        label_ids = raw_inverse.astype(np.int32)
        unique_slots = [str(s) for s in unique_arr.tolist()]
    else:
        tri_centers_y = np.mean(vertices[tris, 1], axis=1)
        med_y = float(np.median(tri_centers_y))
        labels = np.where(tri_centers_y >= med_y, 1, 0).astype(np.int32)
        counts = np.bincount(labels, minlength=2)
        if int(counts[0]) == 0 or int(counts[1]) == 0:
            labels = np.zeros(num_tris, dtype=np.int32)
            labels[num_tris // 2 :] = 1
        unique_slots = ["body_skin", "apparel_mid"]
        label_ids = labels

    if len(unique_slots) < 2:
        raise ContractValidationError(
            f"Composable human partition yielded {len(unique_slots)} part(s); expected >= 2.",
            agent_fix_hint="Provide distinct part labels or sufficient geometry to split body and apparel.",
        )

    order = np.argsort(label_ids, kind="stable")
    tris_sorted = np.asarray(tris[order], dtype=np.int32)
    labels_sorted = label_ids[order]
    counts = np.bincount(labels_sorted, minlength=len(unique_slots))

    submeshes: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    emitted_slots: list[str] = []
    palette = (
        [0.86, 0.69, 0.59, 1.0],
        [0.18, 0.34, 0.62, 1.0],
        [0.14, 0.16, 0.22, 1.0],
        [0.32, 0.21, 0.16, 1.0],
    )
    cursor = 0
    for idx, slot_name in enumerate(unique_slots):
        cnt = int(counts[idx])
        if cnt == 0:
            continue
        mat_idx = len(materials)
        submeshes.append(
            {
                "vertex_offset": 0,
                "index_start": cursor * 3,
                "index_count": cnt * 3,
                "material_index": mat_idx,
            }
        )
        materials.append(
            {
                "name": slot_name,
                "base_color_factor": list(palette[mat_idx % len(palette)]),
                "metallic_factor": 0.0,
                "roughness_factor": 0.65 if slot_name != "body_skin" else 0.55,
            }
        )
        emitted_slots.append(slot_name)
        cursor += cnt

    return tris_sorted, submeshes, materials, emitted_slots


def _append_foot_ik_walk_channels(
    joints: list[dict[str, Any]],
    channels: list[dict[str, Any]],
) -> None:
    """Populate bilateral thigh/knee FootIK rotation channels using `@aether//animation`."""
    if len(joints) < 6:
        return
    name_to_idx = {str(j.get("name", "")): idx for idx, j in enumerate(joints)}
    leg_chains = (
        ("thigh_l", "shin_l", "ankle_l", 0.0),
        ("thigh_r", "shin_r", "ankle_r", np.pi),
        ("thigh_l", "calf_l", "foot_l", 0.0),
        ("thigh_r", "calf_r", "foot_r", np.pi),
        ("upper_leg_l", "lower_leg_l", "foot_l", 0.0),
        ("upper_leg_r", "lower_leg_r", "foot_r", np.pi),
    )
    try:
        import aether_animation
    except ImportError:
        aether_animation = None

    def _world_pos(j_idx: int) -> np.ndarray:
        pos = np.zeros(3, dtype=np.float64)
        cur = j_idx
        steps = 0
        while 0 <= cur < len(joints) and steps < 64:
            p = joints[cur].get("position", [0.0, 0.0, 0.0])
            pos += np.asarray(p, dtype=np.float64)
            cur = int(joints[cur].get("parent_index", -1))
            steps += 1
        return pos

    def _solve_chain(hip_n: str, knee_n: str, ankle_n: str, phase: float) -> None:
        if hip_n not in name_to_idx or knee_n not in name_to_idx or ankle_n not in name_to_idx:
            return
        hi, ki, ai = name_to_idx[hip_n], name_to_idx[knee_n], name_to_idx[ankle_n]
        hip_w, knee_w, ankle_w = _world_pos(hi), _world_pos(ki), _world_pos(ai)
        times = (0.0, 0.25, 0.5, 0.75, 1.0)
        hip_rots: list[tuple[float, list[float]]] = []
        knee_rots: list[tuple[float, list[float]]] = []
        for t_sec in times:
            ang = 2.0 * np.pi * t_sec + phase
            stride_z = 0.14 * float(np.sin(ang))
            lift_y = max(0.0, 0.06 * float(np.cos(ang)))
            target = [float(ankle_w[0]), float(ankle_w[1] + lift_y), float(ankle_w[2] + stride_z)]
            if aether_animation is not None and hasattr(aether_animation, "solve_two_bone_ik"):
                q_hip, q_knee = aether_animation.solve_two_bone_ik(
                    hip_w.tolist(), knee_w.tolist(), ankle_w.tolist(), target
                )
                hip_rots.append((t_sec, [float(v) for v in q_hip]))
                knee_rots.append((t_sec, [float(v) for v in q_knee]))
            else:
                half_h = 0.22 * float(np.sin(ang)) * 0.5
                half_k = max(0.0, 0.35 * float(np.cos(ang))) * 0.5
                hip_rots.append((t_sec, [float(np.sin(half_h)), 0.0, 0.0, float(np.cos(half_h))]))
                knee_rots.append((t_sec, [float(np.sin(half_k)), 0.0, 0.0, float(np.cos(half_k))]))
        channels.append({"joint_index": hi, "joint_name": hip_n, "rotations_xyzw": hip_rots})
        channels.append({"joint_index": ki, "joint_name": knee_n, "rotations_xyzw": knee_rots})

    seen_hips: set[str] = set()
    for hip_n, knee_n, ankle_n, phase in leg_chains:
        if hip_n in name_to_idx and hip_n not in seen_hips:
            seen_hips.add(hip_n)
            _solve_chain(hip_n, knee_n, ankle_n, phase)


def build_walk_animation_clip(
    joints: list[dict[str, Any]],
    *,
    kinematics: MocapKinematics | None = None,
    fps: float = 30.0,
) -> list[dict[str, Any]]:
    """Construct ``animations[0]`` clip compatible with ``aether_geo.export_mesh_glb``.

    When ``kinematics.joint_rotations_xyzw`` is present, emits real per-frame
    root translations and full-body joint quaternion rotation channels across
    all frames; otherwise falls back to the legacy procedural walk preview.
    """
    safe_fps = fps if fps > 0.0 and np.isfinite(fps) else 30.0
    if kinematics is not None and kinematics.fps > 0.0 and np.isfinite(kinematics.fps):
        safe_fps = float(kinematics.fps)
    root_pos = list(joints[0].get("position", [0.0, 0.9, 0.0])) if joints else [0.0, 0.9, 0.0]
    root_name = str(joints[0].get("name", "pelvis")) if joints else "pelvis"

    if (
        kinematics is not None
        and kinematics.joint_rotations_xyzw is not None
        and np.asarray(kinematics.joint_rotations_xyzw).ndim == 3
        and np.asarray(kinematics.joint_rotations_xyzw).shape[0] >= 1
    ):
        rots = np.asarray(kinematics.joint_rotations_xyzw, dtype=np.float64)
        t_count, kin_j, _ = rots.shape
        rt = (
            np.asarray(kinematics.root_translations, dtype=np.float64)
            if kinematics.root_translations is not None
            and np.asarray(kinematics.root_translations).shape == (t_count, 3)
            else (
                np.asarray(kinematics.joint_positions[:, 0, :], dtype=np.float64)
                if kinematics.joint_positions is not None
                and np.asarray(kinematics.joint_positions).ndim == 3
                and np.asarray(kinematics.joint_positions).shape[0] == t_count
                and np.asarray(kinematics.joint_positions).shape[1] >= 1
                else np.tile(np.asarray(root_pos, dtype=np.float64), (t_count, 1))
            )
        )
        kin_name_to_idx = {str(n): idx for idx, n in enumerate(kinematics.joint_names)}
        real_channels: list[dict[str, Any]] = []
        for j_idx, j_entry in enumerate(joints):
            j_name = str(j_entry.get("name", f"joint_{j_idx:02d}"))
            src_idx = kin_name_to_idx.get(j_name)
            if src_idx is None and j_idx < kin_j and len(joints) == kin_j:
                src_idx = j_idx
            if src_idx is None or src_idx >= kin_j:
                continue
            rot_samples = [
                (float(f) / safe_fps, [float(v) for v in rots[f, src_idx].tolist()])
                for f in range(t_count)
            ]
            ch: dict[str, Any] = {
                "joint_index": j_idx,
                "joint_name": j_name,
                "rotations_xyzw": rot_samples,
            }
            if j_idx == 0:
                ch["translations"] = [
                    (float(f) / safe_fps, [float(v) for v in rt[f].tolist()])
                    for f in range(t_count)
                ]
            real_channels.append(ch)
        if real_channels:
            return [{"name": "extracted_motion", "channels": real_channels}]

    if (
        kinematics is not None
        and kinematics.joint_positions is not None
        and np.asarray(kinematics.joint_positions).ndim == 3
        and np.asarray(kinematics.joint_positions).shape[0] >= 2
        and np.asarray(kinematics.joint_positions).shape[1] >= 1
    ):
        jp = np.asarray(kinematics.joint_positions, dtype=np.float64)
        sample_idx = np.unique(np.linspace(0, jp.shape[0] - 1, min(8, jp.shape[0]), dtype=np.int64))
        translations = [
            (float(i) / safe_fps, [float(v) for v in jp[int(i), 0]]) for i in sample_idx.tolist()
        ]
    else:
        dt = 0.5
        translations = [
            (0.0, [float(root_pos[0]), float(root_pos[1]), float(root_pos[2])]),
            (dt, [float(root_pos[0]), float(root_pos[1]) + 0.03, float(root_pos[2])]),
            (2.0 * dt, [float(root_pos[0]), float(root_pos[1]), float(root_pos[2])]),
        ]

    channels: list[dict[str, Any]] = [
        {
            "joint_index": 0,
            "joint_name": root_name,
            "translations": translations,
            "rotations_xyzw": [
                (0.0, [0.0, 0.0, 0.0, 1.0]),
                (0.5, [0.0, 0.03, 0.0, 0.99955]),
                (1.0, [0.0, 0.0, 0.0, 1.0]),
            ],
        }
    ]
    # Solve multi-joint bilateral FootIK channels via @aether//animation (solve_two_bone_ik)
    _append_foot_ik_walk_channels(joints, channels)
    return [{"name": "walk_cycle", "channels": channels}]


def _build_wearable_manifest(
    slots: list[str],
    *,
    asset_id: str = "composable_human",
    provenance: str = "observed_reconstructed",
    base_manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build canonical ``wardrobe_manifest.json`` aligned with ``WearablePartMetadata``."""
    if base_manifest is not None and isinstance(base_manifest.get("parts"), list):
        manifest = dict(base_manifest)
        manifest.setdefault("schema_version", 1)
        manifest.setdefault("asset_id", asset_id)
        return manifest

    parts: list[dict[str, Any]] = []
    for idx, slot in enumerate(slots):
        layer, mode, mat_cat, clearance = WEARABLE_SLOT_DEFAULTS.get(
            slot, WEARABLE_SLOT_DEFAULTS["custom"]
        )
        parts.append(
            {
                "partId": f"{slot}_{idx}",
                "slot": slot,
                "layer": int(layer),
                "attachmentMode": mode,
                "materialCategory": int(mat_cat),
                "minClearanceMm": float(clearance),
                "occlusionRegions": [],
                "occlusionMaskUri": "",
                "provenance": provenance,
            }
        )
    return {
        "schema_version": 1,
        "asset_id": asset_id,
        "parts": parts,
    }
