"""Composable digital human GLB export and wardrobe manifest builder (RFC 0093 PR-125-06).

All heavy geometry, skinning validation, and glTF 2.0 binary serialization
execute in @aether//geo and @aether//io (GltfWriter) C++20 bindings. Array
preparation uses strictly vectorized NumPy with zero Python vertex/face loops.
"""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.aether_bridge import (
    get_aether_asset_ir,
    require_aether_asset_ir,
    require_aether_geo,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.types import MeshGeometry, MocapKinematics

__all__ = [
    "HUMANOID_SKELETON_SPEC",
    "WEARABLE_PART_LABEL_MAP",
    "WEARABLE_SLOT_DEFAULTS",
    "ComposableHumanExportReport",
    "build_default_humanoid_skeleton",
    "build_walk_animation_clip",
    "compute_rigid_humanoid_skinning",
    "ensure_pbr_png_textures",
    "export_composable_human_glb",
    "export_recon_dir_or_file_to_glb",
    "inspect_glb_summary",
    "partition_humanoid_submeshes_vectorized",
]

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
    ("pelvis", -1, (0.0, 0.90, 0.0)),
    ("spine", 0, (0.0, 0.14, 0.0)),
    ("chest", 1, (0.0, 0.18, 0.0)),
    ("neck", 2, (0.0, 0.16, 0.0)),
    ("head", 3, (0.0, 0.12, 0.0)),
    ("upper_arm_l", 2, (0.18, 0.12, 0.0)),
    ("forearm_l", 5, (0.26, 0.0, 0.0)),
    ("hand_l", 6, (0.24, 0.0, 0.0)),
    ("upper_arm_r", 2, (-0.18, 0.12, 0.0)),
    ("forearm_r", 8, (-0.26, 0.0, 0.0)),
    ("hand_r", 9, (-0.24, 0.0, 0.0)),
    ("thigh_l", 0, (0.10, -0.05, 0.0)),
    ("shin_l", 11, (0.0, -0.40, 0.0)),
    ("foot_l", 12, (0.0, -0.40, 0.0)),
    ("thigh_r", 0, (-0.10, -0.05, 0.0)),
    ("shin_r", 14, (0.0, -0.40, 0.0)),
    ("foot_r", 15, (0.0, -0.40, 0.0)),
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
        }


def _write_png_stdlib(out_path: Path, rgb_u8: np.ndarray) -> None:
    """Write a minimal RGB/RGBA uint8 PNG file without external dependencies."""
    arr = np.asarray(rgb_u8, dtype=np.uint8)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.shape[2] > 4:
        arr = arr[..., :3]
    h, w, c = arr.shape
    color_type = 6 if c == 4 else 2
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), arr.reshape(h, w * c)], axis=1)
    compressed = zlib.compress(raw.tobytes(), level=6)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    png_bytes = b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", ihdr),
            _chunk(b"IDAT", compressed),
            _chunk(b"IEND", b""),
        ]
    )
    out_path.write_bytes(png_bytes)


def _array_to_uint8_image(arr: np.ndarray) -> np.ndarray:
    """Normalize a 2D/3D numeric texture array to uint8 RGB/RGBA image."""
    data = np.asarray(arr)
    if data.ndim == 2:
        data = np.repeat(data[..., None], 3, axis=2)
    elif data.ndim == 3 and data.shape[2] == 1:
        data = np.repeat(data, 3, axis=2)
    if np.issubdtype(data.dtype, np.floating):
        return np.asarray(np.clip(data, 0.0, 1.0) * 255.0 + 0.5, dtype=np.uint8)
    return np.asarray(np.clip(data, 0, 255), dtype=np.uint8)


def ensure_pbr_png_textures(output_dir: Path) -> dict[str, Path]:
    """Resolve or materialize PNG PBR maps from ``textures/*.png`` or ``*.npy`` fallbacks.

    Fixes the ``albedo.npy`` vs ``textures/albedo.png`` mismatch where texture
    extractors write NumPy arrays while USD/glTF packagers look up PNG paths.
    """
    tex_dir = Path(output_dir) / "textures"
    resolved: dict[str, Path] = {}
    roles = ("albedo", "normal", "roughness", "metallic")
    for role in roles:
        png_cand = tex_dir / f"{role}.png"
        if png_cand.is_file():
            resolved[role] = png_cand
            continue
        npy_cand = tex_dir / f"{role}.npy"
        root_npy_cand = Path(output_dir) / f"{role}.npy"
        src_npy = (
            npy_cand
            if npy_cand.is_file()
            else (root_npy_cand if root_npy_cand.is_file() else None)
        )
        if src_npy is None:
            continue
        tex_dir.mkdir(parents=True, exist_ok=True)
        raw_arr = np.load(src_npy, allow_pickle=False)
        img_u8 = _array_to_uint8_image(raw_arr)
        try:
            from PIL import Image

            Image.fromarray(img_u8).save(png_cand)
        except ImportError:
            _write_png_stdlib(png_cand, img_u8)
        resolved[role] = png_cand
    return resolved


def build_default_humanoid_skeleton() -> list[dict[str, Any]]:
    """Return the standard 17-joint HUMANOID bind hierarchy for @aether GltfWriter."""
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
    if bool(np.any(tris < 0)) or bool(np.any(tris >= verts.shape[0])):
        raise ContractValidationError(
            "Face index out of vertex bounds.",
            agent_fix_hint="Check face index bounds against vertex count.",
        )

    nv = int(verts.shape[0])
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
    num_joints: int = 17,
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

    if num_joints >= 17:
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


def build_walk_animation_clip(
    joints: list[dict[str, Any]],
    *,
    kinematics: MocapKinematics | None = None,
    fps: float = 30.0,
) -> list[dict[str, Any]]:
    """Construct ``animations[0]`` gait clip compatible with ``aether_geo.export_mesh_glb``."""
    safe_fps = fps if fps > 0.0 and np.isfinite(fps) else 30.0
    root_pos = list(joints[0].get("position", [0.0, 0.9, 0.0])) if joints else [0.0, 0.9, 0.0]
    root_name = str(joints[0].get("name", "pelvis")) if joints else "pelvis"

    if (
        kinematics is not None
        and kinematics.joint_positions is not None
        and np.asarray(kinematics.joint_positions).ndim == 3
        and np.asarray(kinematics.joint_positions).shape[0] >= 2
        and np.asarray(kinematics.joint_positions).shape[1] >= 1
    ):
        jp = np.asarray(kinematics.joint_positions, dtype=np.float64)
        sample_idx = np.unique(
            np.linspace(0, jp.shape[0] - 1, min(8, jp.shape[0]), dtype=np.int64)
        )
        translations = [
            (float(i) / safe_fps, [float(v) for v in jp[int(i), 0]])
            for i in sample_idx.tolist()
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


def inspect_glb_summary(glb_path: Path) -> dict[str, Any]:
    """Parse glTF 2.0 binary header and JSON chunk to verify emitted GLB contracts."""
    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ContractValidationError(
            f"Output file is not a valid GLB 2.0 container: {glb_path}",
            agent_fix_hint="Verify @aether//io:GltfWriter wrote a valid binary GLB.",
        )
    magic, version, total_len = struct.unpack("<III", raw[:12])
    chunk_len, chunk_type = struct.unpack("<II", raw[12:20])
    if magic != 0x46546C67 or version != 2 or chunk_type != 0x4E4F534A:
        raise ContractValidationError(
            f"Invalid GLB JSON chunk header in {glb_path}",
            agent_fix_hint="Inspect @aether//io:GltfWriter binary output.",
        )
    if 20 + chunk_len > total_len or 20 + chunk_len > len(raw):
        raise ContractValidationError(
            f"Truncated GLB JSON chunk in {glb_path}",
            agent_fix_hint="Re-run GLB export.",
        )
    doc = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
    meshes = doc.get("meshes") or []
    primitives: list[dict[str, Any]] = []
    for m in meshes:
        primitives.extend(m.get("primitives") or [])
    accessors = doc.get("accessors") or []

    has_u16_joints = False
    for prim in primitives:
        attrs = prim.get("attributes") or {}
        if "JOINTS_0" in attrs:
            acc_idx = int(attrs["JOINTS_0"])
            if 0 <= acc_idx < len(accessors):
                acc = accessors[acc_idx]
                if acc.get("componentType") == 5123 and acc.get("type") == "VEC4":
                    has_u16_joints = True

    extras = (doc.get("asset") or {}).get("extras") or {}
    return {
        "submesh_count": len(primitives),
        "skin_count": len(doc.get("skins") or []),
        "animation_count": len(doc.get("animations") or []),
        "has_u16_joints": has_u16_joints,
        "has_wearable_manifest": "wearable_manifest" in extras,
        "wearable_manifest": extras.get("wearable_manifest"),
    }


def _apply_texture_paths(
    materials: list[dict[str, Any]],
    texture_paths: dict[str, Path] | None,
) -> list[dict[str, Any]]:
    """Attach resolved disk PNG paths to exported GLB material descriptors."""
    if not texture_paths:
        return materials
    updated: list[dict[str, Any]] = []
    albedo = str(texture_paths["albedo"]) if "albedo" in texture_paths else ""
    normal = str(texture_paths["normal"]) if "normal" in texture_paths else ""
    for mat in materials:
        copy_mat = dict(mat)
        if albedo and not copy_mat.get("base_color_texture_path"):
            copy_mat["base_color_texture_path"] = albedo
        if normal and not copy_mat.get("normal_texture_path"):
            copy_mat["normal_texture_path"] = normal
        updated.append(copy_mat)
    return updated


def _validate_scene_ir_skinning(scene_dict: dict[str, Any], require_skinning: bool) -> None:
    """Validate SceneIR JSON meshes/joints strictly prior to C++ GltfWriter call."""
    meshes = scene_dict.get("meshes")
    if not isinstance(meshes, list) or not meshes:
        raise ContractValidationError(
            "SceneIR JSON requires a non-empty 'meshes' list.",
            agent_fix_hint="Populate SceneIR 'meshes' before calling recon export-glb.",
        )
    skel = scene_dict.get("skeleton")
    bones = skel.get("bones") if isinstance(skel, dict) else None
    if require_skinning and (not isinstance(bones, list) or len(bones) == 0):
        raise ContractValidationError(
            "SceneIR JSON is missing skeleton bones required for skinning.",
            agent_fix_hint="Include 'skeleton.bones' with >= 1 bone.",
        )
    num_bones = len(bones) if isinstance(bones, list) else 0
    for mesh_item in meshes:
        if not isinstance(mesh_item, dict):
            continue
        joints = mesh_item.get("joints")
        weights = mesh_item.get("boneWeights")
        if require_skinning and (joints is None or weights is None):
            raise ContractValidationError(
                "SceneIR mesh is stripped of 'joints' or 'boneWeights' with skinning required.",
                agent_fix_hint="Populate MeshIR 'joints' and 'boneWeights' before GLB export.",
            )
        if joints is not None:
            j_arr = np.asarray(joints, dtype=np.float64)
            if (
                not bool(np.all(np.isfinite(j_arr)))
                or bool(np.any(j_arr < 0.0))
                or bool(np.any(np.floor(j_arr) != j_arr))
                or (num_bones > 0 and bool(np.any(j_arr >= float(num_bones))))
            ):
                raise ContractValidationError(
                    "Invalid joint index in SceneIR MeshIR.joints (NaN/negative/fractional/out-of-bounds).",
                    agent_fix_hint="All MeshIR.joints values must be finite integers in [0, len(bones)).",
                )


def _export_scene_ir_payload(
    scene_dict: dict[str, Any],
    glb_path: Path,
    manifest_path: Path,
    *,
    require_skinning: bool,
    embed_textures: bool,
) -> ComposableHumanExportReport:
    """Route a full SceneIR v2 JSON payload through @aether//asset_ir::export_scene_json_to_glb."""
    _validate_scene_ir_skinning(scene_dict, require_skinning=require_skinning)
    aether_asset_ir = require_aether_asset_ir()
    glb_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        aether_asset_ir.export_scene_json_to_glb(
            json.dumps(scene_dict),
            str(glb_path),
            require_skinning=require_skinning,
            embed_textures=embed_textures,
        )
    except Exception as exc:
        raise ContractValidationError(
            f"aether_asset_ir GLB export failed validation: {exc}",
            agent_fix_hint="Verify SceneIR meshes, joints, boneWeights, and skeleton bones.",
        ) from exc

    summary = inspect_glb_summary(glb_path)
    manifest = summary.get("wearable_manifest") or {
        "schema_version": 1,
        "parts": scene_dict.get("wearableParts") or [],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    meshes = scene_dict.get("meshes") or []
    first = meshes[0] if meshes else {}
    n_verts = len(first.get("positions") or []) // 3
    n_tris = len(first.get("indices") or []) // 3
    n_bones = len(((scene_dict.get("skeleton") or {}).get("bones")) or [])
    return ComposableHumanExportReport(
        glb_path=glb_path,
        manifest_path=manifest_path,
        submesh_count=int(summary["submesh_count"]),
        vertex_count=int(n_verts),
        triangle_count=int(n_tris),
        bone_count=int(n_bones),
        animation_count=int(summary["animation_count"]),
        has_u16_joints=bool(summary["has_u16_joints"]),
        has_skin=int(summary["skin_count"]) > 0,
        has_wearable_manifest=bool(summary["has_wearable_manifest"]),
        texture_roles=(),
    )


def export_composable_human_glb(
    *,
    glb_path: str | Path,
    manifest_path: str | Path | None = None,
    mesh: MeshGeometry | None = None,
    vertices: np.ndarray | None = None,
    faces: np.ndarray | None = None,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    submeshes: list[dict[str, Any]] | None = None,
    materials: list[dict[str, Any]] | None = None,
    joints: list[dict[str, Any]] | None = None,
    bone_indices: Any = None,
    bone_weights: Any = None,
    animations: list[dict[str, Any]] | None = None,
    part_slots: np.ndarray | list[str] | None = None,
    wearable_manifest: dict[str, Any] | None = None,
    kinematics: MocapKinematics | None = None,
    texture_paths: dict[str, Path] | None = None,
    scene_ir_dict: dict[str, Any] | None = None,
    fps: float = 30.0,
    require_skinning: bool = True,
    embed_textures: bool = False,
    auto_synth_skinning: bool = False,
    min_submeshes: int = 2,
) -> ComposableHumanExportReport:
    """Export skinned, multi-SubMesh composable human ``.glb`` + ``wardrobe_manifest.json``."""
    out_glb = Path(glb_path)
    out_manifest = (
        Path(manifest_path) if manifest_path is not None else out_glb.parent / "wardrobe_manifest.json"
    )

    if scene_ir_dict is not None:
        return _export_scene_ir_payload(
            scene_ir_dict,
            out_glb,
            out_manifest,
            require_skinning=require_skinning,
            embed_textures=embed_textures,
        )

    if mesh is not None:
        raw_verts = mesh.vertices
        raw_faces = mesh.faces
        raw_normals = normals if normals is not None else mesh.normals
        raw_uvs = uvs if uvs is not None else mesh.uvs
    elif vertices is not None and faces is not None:
        raw_verts = vertices
        raw_faces = faces
        raw_normals = normals
        raw_uvs = uvs
    else:
        raise ContractValidationError(
            "Missing mesh or (vertices, faces) for GLB export.",
            agent_fix_hint="Supply a MeshGeometry, NPZ/JSON mesh arrays, or SceneIR JSON.",
        )

    verts, tris, norms, uv_arr = _normalize_triangles_and_normals(
        raw_verts, raw_faces, raw_normals, raw_uvs
    )

    if submeshes is not None and len(submeshes) > 0:
        if len(submeshes) < min_submeshes:
            raise ContractValidationError(
                f"Composable human GLB requires >= {min_submeshes} SubMeshes, got {len(submeshes)}.",
                agent_fix_hint="Partition geometry into at least 2 semantic SubMeshes.",
            )
        tris_out = tris
        submeshes_out = submeshes
        mats_out = materials or [
            {"name": f"part_{i}", "base_color_factor": [0.7, 0.7, 0.7, 1.0]}
            for i in range(len(submeshes))
        ]
        slot_names = [str(m.get("name", f"part_{i}")) for i, m in enumerate(mats_out)]
    else:
        tris_out, submeshes_out, mats_out, slot_names = partition_humanoid_submeshes_vectorized(
            verts, tris, part_slots=part_slots
        )

    mats_out = _apply_texture_paths(mats_out, texture_paths)

    if auto_synth_skinning and joints is None and bone_indices is None and bone_weights is None:
        joints_out = build_default_humanoid_skeleton()
        b_idx, b_wt = compute_rigid_humanoid_skinning(verts, num_joints=len(joints_out))
    else:
        joints_out = joints or []
        b_idx = bone_indices
        b_wt = bone_weights

    val_idx, val_wt = _validate_skinning_inputs(
        num_vertices=int(verts.shape[0]),
        joints=joints_out,
        bone_indices=b_idx,
        bone_weights=b_wt,
        require_skinning=require_skinning,
    )

    anims_out = (
        animations
        if animations is not None
        else (
            build_walk_animation_clip(joints_out, kinematics=kinematics, fps=fps)
            if joints_out
            else []
        )
    )
    manifest_obj = _build_wearable_manifest(
        slot_names,
        asset_id=out_glb.stem,
        base_manifest=wearable_manifest,
    )

    aether_geo = require_aether_geo()
    _ = get_aether_asset_ir()
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    try:
        aether_geo.export_mesh_glb(
            str(out_glb),
            verts,
            tris_out,
            normals=norms,
            uvs=uv_arr,
            submeshes=submeshes_out,
            materials=mats_out,
            joints=joints_out if joints_out else None,
            bone_indices=val_idx,
            bone_weights=val_wt,
            animations=anims_out if anims_out else None,
            wearable_manifest=manifest_obj,
            require_skinning=require_skinning,
            embed_textures=embed_textures or bool(texture_paths),
            format="binary",
        )
    except Exception as exc:
        raise ContractValidationError(
            f"@aether//io:GltfWriter rejected GLB export: {exc}",
            agent_fix_hint="Verify mesh indices, skinning JOINTS_0/WEIGHTS_0, and wearable_manifest.",
        ) from exc

    summary = inspect_glb_summary(out_glb)
    if require_skinning and (not summary["has_u16_joints"] or summary["skin_count"] < 1):
        raise ContractValidationError(
            "Emitted GLB failed post-export skinning verification (missing uint16 JOINTS_0 or skins).",
            agent_fix_hint="Ensure skeleton joints and valid 4-bone weights are provided.",
        )

    out_manifest.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    tex_roles = tuple(sorted(texture_paths.keys())) if texture_paths else ()
    return ComposableHumanExportReport(
        glb_path=out_glb,
        manifest_path=out_manifest,
        submesh_count=int(summary["submesh_count"]),
        vertex_count=int(verts.shape[0]),
        triangle_count=int(tris_out.shape[0]),
        bone_count=len(joints_out),
        animation_count=int(summary["animation_count"]),
        has_u16_joints=bool(summary["has_u16_joints"]),
        has_skin=int(summary["skin_count"]) > 0,
        has_wearable_manifest=bool(summary["has_wearable_manifest"]),
        texture_roles=tex_roles,
    )


def _decode_json_field(raw: Any) -> Any:
    """Parse scalar bytes/str JSON payload from NPZ archive if needed."""
    if raw is None:
        return None
    if isinstance(raw, np.ndarray):
        if raw.ndim == 0:
            raw = raw.item()
        else:
            return raw
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        return json.loads(raw)
    return raw


def export_recon_dir_or_file_to_glb(
    input_path: str | Path,
    glb_path: str | Path,
    *,
    manifest_path: str | Path | None = None,
    fps: float = 30.0,
    require_skinning: bool = True,
    embed_textures: bool = False,
) -> ComposableHumanExportReport:
    """Load recon ``.json`` or ``.npz`` payload (or recon dir) and export composable GLB."""
    src = Path(input_path)
    if not src.exists():
        raise AssetNotFoundError(
            f"Input payload for recon export-glb not found: {src}",
            agent_fix_hint="Pass '--input <payload.json|payload.npz|recon_dir>' with a valid path.",
        )

    if src.is_dir():
        for cand_name in ("scene_ir.json", "character.json", "mesh.npz"):
            cand = src / cand_name
            if cand.is_file():
                src = cand
                break
        else:
            raise AssetNotFoundError(
                f"No scene_ir.json, character.json, or mesh.npz found in {src}",
                agent_fix_hint="Run 'synapse recon invert-video --mode composable_human' or provide a .json/.npz input.",
            )

    suffix = src.suffix.lower()
    if suffix == ".json":
        payload = json.loads(src.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ContractValidationError(
                f"Expected JSON object in {src}",
                agent_fix_hint="Provide a SceneIR or composable mesh JSON object.",
            )
        if "meshes" in payload:
            return export_composable_human_glb(
                glb_path=glb_path,
                manifest_path=manifest_path,
                scene_ir_dict=payload,
                require_skinning=require_skinning,
                embed_textures=embed_textures,
            )
        return export_composable_human_glb(
            glb_path=glb_path,
            manifest_path=manifest_path,
            vertices=np.asarray(payload["vertices"], dtype=np.float64) if "vertices" in payload else None,
            faces=np.asarray(payload["faces"], dtype=np.int64) if "faces" in payload else None,
            normals=np.asarray(payload["normals"], dtype=np.float64) if payload.get("normals") is not None else None,
            uvs=np.asarray(payload["uvs"], dtype=np.float64) if payload.get("uvs") is not None else None,
            submeshes=payload.get("submeshes"),
            materials=payload.get("materials"),
            joints=payload.get("joints"),
            bone_indices=payload.get("bone_indices"),
            bone_weights=payload.get("bone_weights"),
            animations=payload.get("animations"),
            part_slots=payload.get("part_slots"),
            wearable_manifest=payload.get("wearable_manifest"),
            texture_paths=ensure_pbr_png_textures(src.parent),
            fps=fps,
            require_skinning=require_skinning,
            embed_textures=embed_textures,
        )

    if suffix == ".npz":
        with np.load(src, allow_pickle=False) as z:
            files = set(z.files)
            verts = np.asarray(z["vertices"], dtype=np.float64) if "vertices" in files else None
            faces = np.asarray(z["faces"], dtype=np.int64) if "faces" in files else None
            norms = np.asarray(z["normals"], dtype=np.float64) if "normals" in files else None
            uvs = np.asarray(z["uvs"], dtype=np.float64) if "uvs" in files else None
            b_idx = (
                np.asarray(z["bone_indices"])
                if "bone_indices" in files
                else (np.asarray(z["joints_0"]) if "joints_0" in files else None)
            )
            b_wt = (
                np.asarray(z["bone_weights"])
                if "bone_weights" in files
                else (np.asarray(z["weights_0"]) if "weights_0" in files else None)
            )
            joints = _decode_json_field(z["joints"]) if "joints" in files else None
            submeshes = _decode_json_field(z["submeshes"]) if "submeshes" in files else None
            materials = _decode_json_field(z["materials"]) if "materials" in files else None
            animations = _decode_json_field(z["animations"]) if "animations" in files else None
            manifest = _decode_json_field(z["wearable_manifest"]) if "wearable_manifest" in files else None
            part_slots = _decode_json_field(z["part_slots"]) if "part_slots" in files else None

        return export_composable_human_glb(
            glb_path=glb_path,
            manifest_path=manifest_path,
            vertices=verts,
            faces=faces,
            normals=norms,
            uvs=uvs,
            submeshes=submeshes,
            materials=materials,
            joints=joints,
            bone_indices=b_idx,
            bone_weights=b_wt,
            animations=animations,
            part_slots=part_slots,
            wearable_manifest=manifest,
            texture_paths=ensure_pbr_png_textures(src.parent),
            fps=fps,
            require_skinning=require_skinning,
            embed_textures=embed_textures,
        )

    raise ContractValidationError(
        f"Unsupported input extension {suffix!r} for recon export-glb.",
        agent_fix_hint="Provide a .json (SceneIR or mesh dict), .npz mesh bundle, or recon output directory.",
    )
