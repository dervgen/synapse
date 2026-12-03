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
from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError
from synapse.recon.types import MeshGeometry, MocapKinematics

__all__ = [
    "ARKIT52_BLENDSHAPE_NAMES",
    "HUMANOID_SKELETON_SPEC",
    "MATERIAL_CATEGORY_NAMES",
    "WEARABLE_PART_LABEL_MAP",
    "WEARABLE_SLOT_DEFAULTS",
    "ComposableHumanExportReport",
    "build_arkit52_morph_targets",
    "build_default_humanoid_skeleton",
    "build_material_descriptor_for_slot",
    "build_walk_animation_clip",
    "compute_rigid_humanoid_skinning",
    "decompose_human_mesh_mrf",
    "ensure_pbr_png_textures",
    "export_composable_human_glb",
    "export_recon_dir_or_file_to_glb",
    "extract_human_parsing_priors",
    "generate_manifold_body_skin_template",
    "inspect_glb_summary",
    "partition_humanoid_submeshes_vectorized",
    "process_small_accessories",
    "resolve_lateral_wearable_slot",
    "run_composable_human_video_pipeline",
]

ARKIT52_BLENDSHAPE_NAMES: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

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
            npy_cand if npy_cand.is_file() else (root_npy_cand if root_npy_cand.is_file() else None)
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


def _read_primitive_positions_f32(
    prim: dict[str, Any],
    accessors: list[dict[str, Any]],
    buffer_views: list[dict[str, Any]],
    bin_data: bytearray,
) -> np.ndarray:
    """Extract compacted `(subV, 3)` float32 POSITION vertices for a single glTF primitive."""
    pos_acc_idx = (prim.get("attributes") or {}).get("POSITION")
    if pos_acc_idx is None:
        raise ContractValidationError("glTF primitive missing POSITION attribute accessor.")
    acc = accessors[int(pos_acc_idx)]
    sub_v = int(acc["count"])
    bv = buffer_views[int(acc["bufferView"])]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    byte_stride = int(bv.get("byteStride") or 12)
    if byte_stride == 12:
        raw_view = np.frombuffer(bin_data, dtype=np.float32, count=sub_v * 3, offset=offset)
        return raw_view.reshape(sub_v, 3).copy()
    raw_bytes = np.frombuffer(bin_data, dtype=np.uint8, count=sub_v * byte_stride, offset=offset)
    packed = np.ascontiguousarray(raw_bytes.reshape(sub_v, byte_stride)[:, :12])
    return packed.view(np.float32).reshape(sub_v, 3).copy()


def _slice_morph_deltas_for_primitive(
    deltas_f32: np.ndarray,
    sub_positions: np.ndarray,
    source_positions: np.ndarray | None,
) -> np.ndarray:
    """Map global `(K, V, 3)` morph deltas onto a compacted SubMesh primitive of size `subV`."""
    n_targets, n_global, _ = deltas_f32.shape
    sub_v = int(sub_positions.shape[0])
    if sub_v == n_global:
        return np.ascontiguousarray(deltas_f32, dtype=np.float32)
    if source_positions is not None and int(source_positions.shape[0]) == n_global and sub_v > 0:
        # Vectorized lexicographic coordinate match (zero Python vertex loops!)
        src_q = np.rint(np.asarray(source_positions, dtype=np.float64) * 1e5).astype(np.int64)
        sub_q = np.rint(np.asarray(sub_positions, dtype=np.float64) * 1e5).astype(np.int64)
        dt = np.dtype([("x", np.int64), ("y", np.int64), ("z", np.int64)])
        src_view = np.ascontiguousarray(src_q).view(dt).reshape(-1)
        sub_view = np.ascontiguousarray(sub_q).view(dt).reshape(-1)
        order = np.argsort(src_view)
        sorted_src = src_view[order]
        pos = np.clip(np.searchsorted(sorted_src, sub_view), 0, n_global - 1)
        matched_idx = order[pos]
        if bool(np.all(sorted_src[pos] == sub_view)):
            return np.ascontiguousarray(deltas_f32[:, matched_idx, :], dtype=np.float32)
    if n_targets == len(ARKIT52_BLENDSHAPE_NAMES):
        return np.ascontiguousarray(build_arkit52_morph_targets(sub_positions), dtype=np.float32)
    if sub_v <= n_global:
        return np.ascontiguousarray(deltas_f32[:, :sub_v, :], dtype=np.float32)
    raise ContractValidationError(
        f"Morph target vertex count {n_global} < primitive POSITION count {sub_v}."
    )


def _append_morph_accessors_for_primitive(
    bin_data: bytearray,
    buffer_views: list[dict[str, Any]],
    accessors: list[dict[str, Any]],
    sub_deltas: np.ndarray,
) -> list[dict[str, int]]:
    """Append contiguous float32 morph target accessors matching a single primitive's `subV`."""
    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    n_targets, sub_v, _ = sub_deltas.shape
    base_byte_offset = len(bin_data)
    bin_data.extend(sub_deltas.tobytes())
    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    stride = sub_v * 12
    targets_list: list[dict[str, int]] = []
    for k in range(n_targets):
        bv_idx = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": base_byte_offset + k * stride,
                "byteLength": stride,
                "target": 34962,
            }
        )
        acc_idx = len(accessors)
        slice_k = sub_deltas[k]
        min_v = [float(x) for x in np.min(slice_k, axis=0).tolist()] if sub_v > 0 else [0.0, 0.0, 0.0]
        max_v = [float(x) for x in np.max(slice_k, axis=0).tolist()] if sub_v > 0 else [0.0, 0.0, 0.0]
        accessors.append(
            {
                "bufferView": bv_idx,
                "componentType": 5126,
                "count": int(sub_v),
                "type": "VEC3",
                "min": min_v,
                "max": max_v,
            }
        )
        targets_list.append({"POSITION": acc_idx})
    return targets_list


def _attach_targets_to_mesh(
    mesh_obj: dict[str, Any],
    *,
    deltas_f32: np.ndarray,
    target_names: tuple[str, ...],
    source_positions: np.ndarray | None,
    accessors: list[dict[str, Any]],
    buffer_views: list[dict[str, Any]],
    bin_data: bytearray,
) -> None:
    """Attach per-SubMesh `subV`-matched morph target accessors to every primitive of a mesh."""
    n_targets = int(deltas_f32.shape[0])
    mesh_obj["weights"] = [0.0] * n_targets
    mesh_obj.setdefault("extras", {})["targetNames"] = list(target_names)
    for prim in mesh_obj.get("primitives") or []:
        sub_positions = _read_primitive_positions_f32(prim, accessors, buffer_views, bin_data)
        sub_deltas = _slice_morph_deltas_for_primitive(deltas_f32, sub_positions, source_positions)
        prim["targets"] = _append_morph_accessors_for_primitive(
            bin_data, buffer_views, accessors, sub_deltas
        )


def _attach_glb_morph_targets(
    glb_path: Path,
    morph_deltas: np.ndarray,
    target_names: tuple[str, ...],
    source_positions: np.ndarray | None = None,
) -> None:
    """Append ARKit52 MorphTargets safely onto a valid binary glTF 2.0 `.glb` container.

    Slices morph deltas per compacted SubMesh primitive so every primitive's
    `targets[k].POSITION.count == attributes.POSITION.count` (`R093-PL-04b` / `NEG-136-02`).
    """
    raw = glb_path.read_bytes()
    if len(raw) < 20 or raw[:4] != b"glTF":
        raise ContractValidationError(f"Invalid GLB header in {glb_path}")
    json_len, json_type = struct.unpack("<II", raw[12:20])
    if json_type != 0x4E4F534A:
        raise ContractValidationError(f"Expected JSON chunk first in {glb_path}")
    doc = json.loads(raw[20 : 20 + json_len].decode("utf-8"))

    bin_offset = 20 + json_len
    if bin_offset + 8 <= len(raw):
        bin_len, bin_type = struct.unpack("<II", raw[bin_offset : bin_offset + 8])
        if bin_type != 0x004E4942:
            raise ContractValidationError(f"Expected BIN chunk second in {glb_path}")
        bin_data = bytearray(raw[bin_offset + 8 : bin_offset + 8 + bin_len])
    else:
        bin_data = bytearray()

    accessors = doc.setdefault("accessors", [])
    buffer_views = doc.setdefault("bufferViews", [])
    buffers = doc.setdefault("buffers", [{"byteLength": len(bin_data)}])
    deltas_f32 = np.ascontiguousarray(morph_deltas, dtype=np.float32)

    for mesh_obj in doc.get("meshes") or []:
        _attach_targets_to_mesh(
            mesh_obj,
            deltas_f32=deltas_f32,
            target_names=target_names,
            source_positions=source_positions,
            accessors=accessors,
            buffer_views=buffer_views,
            bin_data=bin_data,
        )

    buffers[0]["byteLength"] = len(bin_data)
    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_data), 0x004E4942)
    glb_path.write_bytes(header + json_hdr + json_bytes + bin_hdr + bytes(bin_data))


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


def _check_primitive_morph_count_match(
    prim: dict[str, Any],
    accessors: list[dict[str, Any]],
) -> bool:
    """Verify every morph target accessor count matches the primitive POSITION accessor count."""
    targets = prim.get("targets") or []
    if not targets:
        return True
    pos_idx = (prim.get("attributes") or {}).get("POSITION")
    if pos_idx is None:
        return False
    pos_count = int(accessors[int(pos_idx)].get("count", -1))
    return all(int(accessors[int(t["POSITION"])].get("count", -2)) == pos_count for t in targets if "POSITION" in t)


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
    first_targets = (primitives[0].get("targets") or []) if primitives else []
    mesh_extras = (meshes[0].get("extras") or {}) if meshes else {}
    target_names = mesh_extras.get("targetNames") or []
    return {
        "submesh_count": len(primitives),
        "skin_count": len(doc.get("skins") or []),
        "animation_count": len(doc.get("animations") or []),
        "morph_target_count": len(first_targets),
        "morph_target_counts_match_primitives": all(
            _check_primitive_morph_count_match(p, accessors) for p in primitives
        ),
        "morph_target_names": list(target_names),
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
    include_arkit52_morphs: bool | None = None,
) -> ComposableHumanExportReport:
    """Export skinned, multi-SubMesh composable human ``.glb`` + ``wardrobe_manifest.json``."""
    out_glb = Path(glb_path)
    out_manifest = (
        Path(manifest_path)
        if manifest_path is not None
        else out_glb.parent / "wardrobe_manifest.json"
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

    want_morphs = (
        include_arkit52_morphs
        if include_arkit52_morphs is not None
        else (auto_synth_skinning or len(joints_out) >= 65)
    )
    if want_morphs:
        _attach_glb_morph_targets(
            out_glb,
            build_arkit52_morph_targets(verts),
            ARKIT52_BLENDSHAPE_NAMES,
            source_positions=verts,
        )

    summary = inspect_glb_summary(out_glb)
    if want_morphs and not summary.get("morph_target_counts_match_primitives", True):
        raise ContractValidationError(
            "Emitted GLB failed morph target vertex count parity (target.count != primitive subV).",
            agent_fix_hint="Slice morph target deltas per compacted SubMesh primitive vertex count.",
        )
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
        morph_target_count=int(summary.get("morph_target_count", 0)),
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
            vertices=np.asarray(payload["vertices"], dtype=np.float64)
            if "vertices" in payload
            else None,
            faces=np.asarray(payload["faces"], dtype=np.int64) if "faces" in payload else None,
            normals=np.asarray(payload["normals"], dtype=np.float64)
            if payload.get("normals") is not None
            else None,
            uvs=np.asarray(payload["uvs"], dtype=np.float64)
            if payload.get("uvs") is not None
            else None,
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
            manifest = (
                _decode_json_field(z["wearable_manifest"]) if "wearable_manifest" in files else None
            )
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


# RFC 0091 MaterialCategory (0..18) canonical 19-class SSOT aligned 1:1 with aether/asset_ir/material_ir.h
MATERIAL_CATEGORY_NAMES: dict[int, str] = {
    0: "GenericDielectric",
    1: "Skin",
    2: "Eye",
    3: "Hair",
    4: "HosieryWeave",
    5: "SilkSatin",
    6: "Leather",
    7: "WoodVarnished",
    8: "MarbleStone",
    9: "PreciousMetal",
    10: "Gemstone",
    11: "EmissiveScreen",
    12: "Foliage",
    13: "NailKeratin",
    14: "CrystalQuartz",
    15: "KnitSweater",
    16: "LingerieLace",
    17: "NacreHornButton",
    18: "ScreenDisplay",
}


def _compute_toksvig_and_wrinkle_from_normals(
    slot_name: str,
    normal_map: np.ndarray | None,
    part_normals: np.ndarray | None,
) -> tuple[float, float]:
    """Compute Toksvig normal variance mip & wrinkleTensionWeight via asset_cooker_lib or vectorized normal statistics."""
    # Prefer optional compiled asset_cooker_lib if installed in the environment.
    try:
        import importlib

        cooker = importlib.import_module("asset_cooker_lib")
        if normal_map is not None and hasattr(cooker, "compute_toksvig_variance"):
            cooked = cooker.compute_toksvig_variance(np.asarray(normal_map, dtype=np.float32))
            tv = float(cooked) if isinstance(cooked, (int, float, np.integer, np.floating)) else float(np.mean(cooked))
            wrinkle_w = float(np.clip(tv * 1.4, 0.0, 1.0))
            return max(0.0, tv), wrinkle_w
    except ImportError:
        pass

    toksvig_var = 0.0
    if normal_map is not None:
        nmap = np.asarray(normal_map, dtype=np.float64)
        if nmap.ndim == 3 and nmap.shape[2] >= 3 and nmap.size > 0:
            vecs = nmap[..., :3] * 2.0 - 1.0
            norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
            unit_vecs = vecs / np.maximum(norms, 1e-6)
            mean_len = float(np.linalg.norm(np.mean(unit_vecs.reshape(-1, 3), axis=0)))
            toksvig_var = max(0.0, 1.0 - min(1.0, mean_len * mean_len))
    elif part_normals is not None:
        pn = np.asarray(part_normals, dtype=np.float64).reshape(-1, 3)
        if pn.shape[0] >= 3:
            norms = np.linalg.norm(pn, axis=-1, keepdims=True)
            unit_pn = pn / np.maximum(norms, 1e-6)
            # Local tangent-frame dispersion (sub-pixel microfacet variance proxy)
            diffs = np.diff(unit_pn, axis=0)
            local_var = float(np.mean(np.sum(diffs * diffs, axis=-1))) * 0.25
            mean_len = float(np.linalg.norm(np.mean(unit_pn, axis=0)))
            global_var = max(0.0, 1.0 - min(1.0, mean_len * mean_len)) * 0.15
            toksvig_var = float(np.clip(max(local_var, global_var, 0.015), 0.0, 0.85))
    else:
        # Microsurface default Toksvig variance by material class (non-zero for organic/woven surfaces)
        slot_default_var = {
            "body_skin": 0.045,
            "hair_scalp": 0.085,
            "hosiery": 0.070,
            "apparel_inner": 0.055,
            "apparel_mid": 0.060,
            "apparel_outer": 0.075,
            "footwear": 0.050,
            "gloves": 0.050,
        }
        toksvig_var = slot_default_var.get(slot_name, 0.020)

    wrinkle_slots = {"body_skin", "apparel_inner", "apparel_mid", "apparel_outer", "hosiery", "gloves"}
    base_wrinkle = 0.22 if slot_name in wrinkle_slots else 0.05
    wrinkle_tension = float(np.clip(base_wrinkle + toksvig_var * 0.65, 0.0, 1.0))
    return float(toksvig_var), wrinkle_tension


def build_material_descriptor_for_slot(
    slot_name: str,
    *,
    base_srgb: tuple[float, float, float, float] | None = None,
    roughness: float = 0.52,
    metallic: float = 0.0,
    normal_map: np.ndarray | None = None,
    part_normals: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build glTF PBR material dict with RFC 0091 MaterialCategory, ACEScg albedo, Toksvig mip, and wrinkleTensionWeight."""
    from synapse.style.aces_color import linear_srgb_to_acescg, srgb_to_linear

    _layer, _mode, mat_cat, _clearance = WEARABLE_SLOT_DEFAULTS.get(
        slot_name, WEARABLE_SLOT_DEFAULTS["custom"]
    )
    if base_srgb is None:
        palette: dict[str, tuple[float, float, float, float]] = {
            "body_skin": (0.82, 0.65, 0.54, 1.0),
            "hair_scalp": (0.18, 0.13, 0.10, 1.0),
            "hair_accessory": (0.85, 0.72, 0.30, 1.0),
            "hosiery": (0.14, 0.12, 0.15, 0.88),
            "apparel_inner": (0.90, 0.90, 0.92, 1.0),
            "apparel_mid": (0.28, 0.42, 0.68, 1.0),
            "apparel_outer": (0.18, 0.22, 0.28, 1.0),
            "footwear": (0.20, 0.16, 0.14, 1.0),
            "gloves": (0.22, 0.18, 0.16, 1.0),
            "necklace": (0.92, 0.78, 0.38, 1.0),
            "brooch": (0.90, 0.76, 0.35, 1.0),
            "bracelet_l": (0.92, 0.78, 0.38, 1.0),
            "bracelet_r": (0.92, 0.78, 0.38, 1.0),
            "anklet_l": (0.92, 0.78, 0.38, 1.0),
            "anklet_r": (0.92, 0.78, 0.38, 1.0),
            "earring_l": (0.92, 0.78, 0.38, 1.0),
            "earring_r": (0.92, 0.78, 0.38, 1.0),
            "ring": (0.92, 0.78, 0.38, 1.0),
        }
        base_srgb = palette.get(slot_name, (0.72, 0.72, 0.72, 1.0))

    lin_rgb = srgb_to_linear(np.asarray(base_srgb[:3], dtype=np.float64).reshape(1, 3))
    acescg_rgb = linear_srgb_to_acescg(lin_rgb).reshape(3)

    toksvig_var, wrinkle_tension = _compute_toksvig_and_wrinkle_from_normals(
        slot_name, normal_map, part_normals
    )
    eff_roughness = float(np.sqrt(np.clip(roughness * roughness + toksvig_var, 0.04, 1.0)))
    eff_metallic = 0.90 if mat_cat == 9 else float(np.clip(metallic, 0.0, 1.0))

    return {
        "name": slot_name,
        "base_color_factor": [float(c) for c in base_srgb],
        "acescg_base_color": [float(acescg_rgb[0]), float(acescg_rgb[1]), float(acescg_rgb[2])],
        "material_category": int(mat_cat),
        "material_category_name": MATERIAL_CATEGORY_NAMES.get(int(mat_cat), "GenericDielectric"),
        "roughness_factor": eff_roughness,
        "toksvig_variance": float(toksvig_var),
        "wrinkleTensionWeight": float(wrinkle_tension),
        "metallic_factor": eff_metallic,
    }


def generate_manifold_body_skin_template(
    *,
    bounds_min: tuple[float, float, float] = (-0.28, 0.0, -0.18),
    bounds_max: tuple[float, float, float] = (0.28, 1.72, 0.18),
    n_lat: int = 48,
    n_lon: int = 34,
) -> dict[str, Any]:
    """Synthesize a closed 2-manifold humanoid skin underlayer (>=1500 verts, zero boundary holes).

    Constructed purely with vectorized NumPy topology grids and verified via
    ``aether_geo.check_manifold`` and ``aether_geo.check_watertight`` (ZERO Python loops).
    """
    aether_geo = require_aether_geo()
    n_lat_eff = max(46, int(n_lat))
    n_lon_eff = max(34, int(n_lon))

    bmin = np.asarray(bounds_min, dtype=np.float64)
    bmax = np.asarray(bounds_max, dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    half_ext = np.maximum(0.5 * (bmax - bmin), np.array([0.18, 0.75, 0.12], dtype=np.float64))

    # Parametric rings strictly excluding poles -> single shared north/south poles guarantee watertightness
    thetas = np.linspace(np.pi / (n_lat_eff + 1), np.pi * n_lat_eff / (n_lat_eff + 1), n_lat_eff)
    phis = np.linspace(0.0, 2.0 * np.pi, n_lon_eff, endpoint=False)
    tt, pp = np.meshgrid(thetas, phis, indexing="ij")

    # Smooth anatomical silhouette envelope along vertical coordinate u = cos(theta) in [-1, 1]
    u = np.cos(tt)  # +1 top (head), -1 bottom (feet)
    profile = (
        0.55
        + 0.35 * np.exp(-(((u - 0.35) / 0.32) ** 2))
        - 0.18 * np.exp(-(((u - 0.65) / 0.10) ** 2))
        + 0.14 * np.exp(-(((u - 0.85) / 0.14) ** 2))
    )
    sin_t = np.sin(tt)
    rx = half_ext[0] * profile * sin_t * np.cos(pp)
    ry = half_ext[1] * u
    rz = half_ext[2] * (0.85 * profile) * sin_t * np.sin(pp)

    ring_verts = np.stack([center[0] + rx, center[1] + ry, center[2] + rz], axis=-1).reshape(-1, 3)
    north_pole = np.array([[center[0], center[1] + half_ext[1], center[2]]], dtype=np.float64)
    south_pole = np.array([[center[0], center[1] - half_ext[1], center[2]]], dtype=np.float64)
    verts = np.concatenate([north_pole, ring_verts, south_pole], axis=0)

    # Analytic outward normals normalized radially from humanoid core axis
    radial = verts - np.stack(
        [np.full(len(verts), center[0]), verts[:, 1], np.full(len(verts), center[2])],
        axis=1,
    )
    radial[0] = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    radial[-1] = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    norms = radial / np.maximum(np.linalg.norm(radial, axis=1, keepdims=True), 1e-8)

    # Spherical UVs
    uv_north = np.array([[0.5, 1.0]], dtype=np.float64)
    uv_south = np.array([[0.5, 0.0]], dtype=np.float64)
    uv_rings = np.stack(
        [(pp / (2.0 * np.pi)).reshape(-1), (1.0 - tt / np.pi).reshape(-1)],
        axis=1,
    )
    uvs = np.concatenate([uv_north, uv_rings, uv_south], axis=0)

    # Vectorized closed triangle fan caps & quad strip mesh (zero Python vertex/face loops!)
    south_idx = int(verts.shape[0] - 1)
    ring_idx = np.arange(1, 1 + n_lat_eff * n_lon_eff, dtype=np.int32).reshape(n_lat_eff, n_lon_eff)

    top_c0 = ring_idx[0]
    top_c1 = np.roll(top_c0, -1)
    top_tris = np.stack([np.zeros(n_lon_eff, dtype=np.int32), top_c1, top_c0], axis=1)

    bot_c0 = ring_idx[-1]
    bot_c1 = np.roll(bot_c0, -1)
    bot_tris = np.stack([np.full(n_lon_eff, south_idx, dtype=np.int32), bot_c0, bot_c1], axis=1)

    r_up = ring_idx[:-1]
    r_dn = ring_idx[1:]
    c0 = r_up
    c1 = np.roll(r_up, -1, axis=1)
    c2 = r_dn
    c3 = np.roll(r_dn, -1, axis=1)
    mid_tri1 = np.stack([c0, c1, c2], axis=-1).reshape(-1, 3)
    mid_tri2 = np.stack([c1, c3, c2], axis=-1).reshape(-1, 3)

    faces = np.concatenate([top_tris, mid_tri1, mid_tri2, bot_tris], axis=0).astype(np.int32)

    if int(verts.shape[0]) < 1500:
        raise ContractValidationError(
            f"Completed body_skin manifold template has only {verts.shape[0]} verts (< 1500).",
            agent_fix_hint="Increase n_lat * n_lon resolution so body_skin >= 1500 vertices.",
        )
    if not bool(aether_geo.check_manifold(verts, faces)) or not bool(
        aether_geo.check_watertight(verts, faces)
    ):
        raise ContractValidationError(
            "Parametric body_skin underlayer failed @aether//geo manifold/watertight check.",
            agent_fix_hint="Verify pole caps and seam modulo connectivity.",
        )

    b_idx, b_wt = compute_rigid_humanoid_skinning(verts, num_joints=len(HUMANOID_SKELETON_SPEC))
    return {
        "slot": "body_skin",
        "vertices": verts,
        "faces": faces,
        "normals": norms,
        "uvs": uvs,
        "bone_indices": b_idx,
        "bone_weights": b_wt,
        "provenance": "underlayer_template",
        "is_manifold": True,
        "is_watertight": True,
    }


def resolve_lateral_wearable_slot(
    raw_label: str,
    bbox: list[float] | tuple[float, float, float, float] | None = None,
    dwpose_keypoints: dict[str, Any] | None = None,
) -> str:
    """Resolve symmetric accessory labels (bracelet/anklet/earring_or_ring) via DWPose L/R."""
    norm = raw_label.strip().lower()
    if norm not in ("bracelet", "anklet", "earring_or_ring"):
        return norm
    if not bbox or len(bbox) < 4 or not dwpose_keypoints:
        defaults = {
            "bracelet": "bracelet_l",
            "anklet": "anklet_l",
            "earring_or_ring": "earring_l",
        }
        return defaults[norm]

    cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
    cy = 0.5 * (float(bbox[1]) + float(bbox[3]))

    def _dist(key: str) -> float:
        pt = dwpose_keypoints.get(key)
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            return float("inf")
        dx = cx - float(pt[0])
        dy = cy - float(pt[1])
        return float(np.hypot(dx, dy))

    if norm == "bracelet":
        return "bracelet_r" if _dist("wrist_r") < _dist("wrist_l") else "bracelet_l"
    if norm == "anklet":
        return "anklet_r" if _dist("ankle_r") < _dist("ankle_l") else "anklet_l"

    ear_min = min(_dist("ear_l"), _dist("ear_r"))
    hand_min = min(_dist("hand_l"), _dist("hand_r"), _dist("wrist_l"), _dist("wrist_r"))
    if np.isfinite(hand_min) and (not np.isfinite(ear_min) or hand_min < ear_min):
        return "ring"
    return "earring_r" if _dist("ear_r") < _dist("ear_l") else "earring_l"


def process_small_accessories(
    roi_boxes: list[dict[str, Any]],
    *,
    dwpose_keypoints: dict[str, Any] | None = None,
    limb_vertices: np.ndarray | None = None,
    trellis_fn: Any = None,
    small_px_threshold: float = 24.0,
) -> list[dict[str, Any]]:
    """Route <24px accessories to RoI refinement or asset-vault + SurfacePin/LimbFit anchors."""
    aether_geo = require_aether_geo()
    parts_meta: list[dict[str, Any]] = []

    for idx, box_item in enumerate(roi_boxes):
        raw_lbl = str(box_item.get("label", "custom")).strip().lower()
        bbox = box_item.get("bbox")
        short_side = float(box_item.get("short_side_px", 0.0))
        vis_frames = int(box_item.get("visible_frames", 5))
        if short_side >= small_px_threshold and vis_frames >= 3:
            continue

        slot = str(
            box_item.get("resolved_slot")
            or resolve_lateral_wearable_slot(raw_lbl, bbox, dwpose_keypoints)
        )
        score = float(box_item.get("score", 0.7))
        layer, mode, mat_cat, clearance = WEARABLE_SLOT_DEFAULTS.get(
            slot, WEARABLE_SLOT_DEFAULTS["custom"]
        )

        # Dual-mode routing: RoI zoomed TRELLIS refinement vs asset-vault catalog template + pin
        refined_mesh: dict[str, np.ndarray] | None = None
        if trellis_fn is not None and score >= 0.75:
            trellis_out = trellis_fn(box_item)
            if isinstance(trellis_out, dict) and "vertices" in trellis_out and "faces" in trellis_out:
                refined_mesh = _extract_part_arrays(trellis_out)
            provenance = "roi_refined"
            catalog_ref = ""
        else:
            provenance = "vault_catalog_matched"
            catalog_ref = f"asset-vault://wardrobe/accessories/{slot}_default.glb"

        surface_pin: dict[str, Any] | None = None
        if mode == "surface_pin" or slot in ("brooch", "hair_accessory"):
            parent = "hair_scalp" if slot == "hair_accessory" else "apparel_outer"
            surface_pin = {
                "parent_slot_id": parent,
                "triangle_index": int(box_item.get("triangle_index", 0)),
                "barycentric": [0.34, 0.33, 0.33],
                "fallback_uv": [0.5, 0.5],
                "normal_offset_m": 0.002,
                "tangent_angle_rad": 0.0,
                "scale": 1.0,
            }

        limb_fit: dict[str, Any] | None = None
        if (
            limb_vertices is not None
            and len(limb_vertices) >= 3
            and slot in ("bracelet_l", "bracelet_r", "anklet_l", "anklet_r", "necklace", "ring")
        ):
            limb_arr = np.asarray(limb_vertices, dtype=np.float64)
            default_center = limb_arr.mean(axis=0)
            slice_center = box_item.get("slice_center") or [
                float(default_center[0]),
                float(default_center[1]),
                float(default_center[2]),
            ]
            slice_vec = np.asarray(slice_center, dtype=np.float64)
            axial_win = float(
                box_item.get(
                    "axial_half_window_m",
                    max(0.08, float(np.ptp(limb_arr[:, 1])) * 0.1),
                )
            )
            radial_search = float(
                box_item.get(
                    "radial_search_radius_m",
                    max(0.25, float(np.max(np.linalg.norm(limb_arr - slice_vec, axis=1))) + 0.05),
                )
            )
            fit_raw = aether_geo.fit_limb_cross_section(
                limb_arr,
                slice_center=[float(slice_vec[0]), float(slice_vec[1]), float(slice_vec[2])],
                limb_axis=box_item.get("limb_axis") or [0.0, 1.0, 0.0],
                axial_half_window_m=axial_win,
                radial_search_radius_m=radial_search,
                safety_gap_mm=min(3.0, max(1.5, float(clearance))),
            )
            limb_fit = {
                "limb_semi_axis_a": float(fit_raw["limb_semi_axis_a"]),
                "limb_semi_axis_b": float(fit_raw["limb_semi_axis_b"]),
                "target_semi_axis_a": float(fit_raw["target_semi_axis_a"]),
                "target_semi_axis_b": float(fit_raw["target_semi_axis_b"]),
                "safety_gap_mm": float(fit_raw["safety_gap_mm"]),
            }

        parts_meta.append(
            {
                "partId": f"{slot}_small_{idx}",
                "slot": slot,
                "layer": int(layer),
                "attachmentMode": mode,
                "materialCategory": int(mat_cat),
                "minClearanceMm": float(clearance),
                "occlusionRegions": [],
                "occlusionMaskUri": "",
                "surfacePin": surface_pin,
                "limbFit": limb_fit,
                "vaultCatalogRef": catalog_ref,
                "shortSidePx": short_side,
                "provenance": provenance,
                **({"refined_mesh": refined_mesh} if refined_mesh is not None else {}),
            }
        )
    return parts_meta


def _extract_part_arrays(part_mesh: dict[str, Any]) -> dict[str, np.ndarray]:
    """Normalize C++ aether_geo returned part dictionary into float64/int32 NumPy arrays."""
    verts = np.asarray(part_mesh["vertices"], dtype=np.float64)
    faces = np.asarray(part_mesh["faces"], dtype=np.int32)
    nv = int(verts.shape[0])
    norms = (
        np.asarray(part_mesh["normals"], dtype=np.float64)
        if "normals" in part_mesh
        else np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (nv, 1))
    )
    uvs = (
        np.asarray(part_mesh["uvs"], dtype=np.float64)
        if "uvs" in part_mesh
        else np.zeros((nv, 2), dtype=np.float64)
    )
    joints = (
        np.asarray(part_mesh["joints"], dtype=np.float64)
        if "joints" in part_mesh
        else compute_rigid_humanoid_skinning(verts)[0].astype(np.float64)
    )
    weights = (
        np.asarray(part_mesh["weights"], dtype=np.float64)
        if "weights" in part_mesh
        else compute_rigid_humanoid_skinning(verts)[1]
    )
    return {
        "vertices": verts,
        "faces": faces,
        "normals": norms,
        "uvs": uvs,
        "joints": joints,
        "weights": weights,
    }


def decompose_human_mesh_mrf(
    vertices: np.ndarray,
    faces: np.ndarray,
    multi_view_observations: list[dict[str, Any]],
    *,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    bone_indices: np.ndarray | None = None,
    bone_weights: np.ndarray | None = None,
    roi_boxes: list[dict[str, Any]] | None = None,
    dwpose_keypoints: dict[str, Any] | None = None,
    complete_body_skin: bool = True,
    push_out_shells: bool = True,
    trellis_fn: Any = None,
) -> dict[str, Any]:
    """Thin Python orchestrator around C++20 ``aether_geo.segment_mesh_multi_view_mrf``.

    Executes multi-view MRF surface cut, completes occluded manifold ``body_skin``
    (>= 1500 vertices), enforces millimeter SSOT clearance via ``push_out_shell_layers``,
    assigns RFC 0091 ``MaterialCategory`` + ACEScg + Toksvig roughness, and integrates
    ``<24px`` small accessory RoI/vault entries without Python per-vertex loops.
    """
    aether_geo = require_aether_geo()
    aether_ir = get_aether_asset_ir()

    verts, tris, norms, uv_arr = _normalize_triangles_and_normals(vertices, faces, normals, uvs)
    if bone_indices is None or bone_weights is None:
        b_idx, b_wt = compute_rigid_humanoid_skinning(verts, num_joints=len(HUMANOID_SKELETON_SPEC))
    else:
        b_idx = np.asarray(bone_indices, dtype=np.float64)
        b_wt = np.asarray(bone_weights, dtype=np.float64)

    # Ensure C++ pySegmentMeshMultiViewMrf gets contiguous float64 / int64 view buffers
    prepared_views: list[dict[str, Any]] = []
    for obs in multi_view_observations:
        vd = dict(obs)
        vd["label_map"] = np.asarray(obs["label_map"], dtype=np.int64).reshape(-1)
        if obs.get("confidence_map") is not None:
            vd["confidence_map"] = np.asarray(obs["confidence_map"], dtype=np.float64).reshape(-1)
        if obs.get("depth_map") is not None:
            vd["depth_map"] = np.asarray(obs["depth_map"], dtype=np.float64).reshape(-1)
        prepared_views.append(vd)

    seg_res = aether_geo.segment_mesh_multi_view_mrf(
        verts,
        tris,
        prepared_views,
        normals=norms,
        uvs=uv_arr,
        joints=b_idx.astype(np.float64),
        weights=b_wt.astype(np.float64),
        num_labels=15,
        smoothness_weight=2.0,
        dihedral_sensitivity=6.0,
        icm_iterations=6,
        split_parts=True,
        cap_exposed_boundaries=True,
        max_hole_edges=32,
    )

    raw_parts = list(seg_res.get("parts") or [])
    part_entries: list[dict[str, Any]] = []
    bmin = tuple(float(x) for x in np.min(verts, axis=0))
    bmax = tuple(float(x) for x in np.max(verts, axis=0))
    body_skin_found = False

    # Short semantic-part loop (bounded <= 15 classes; zero per-vertex or per-face loops)
    for part in raw_parts:
        lbl_id = int(part.get("label", 0))
        if lbl_id == 0:
            continue
        slot_tuple = WEARABLE_PART_LABEL_MAP.get(lbl_id, ("custom",))
        slot = slot_tuple[0]
        arrays = _extract_part_arrays(part["mesh"])
        if int(arrays["faces"].shape[0]) == 0 or int(arrays["vertices"].shape[0]) < 3:
            continue

        provenance = "observed_reconstructed"
        if slot == "body_skin":
            body_skin_found = True
            skin_manifold = bool(aether_geo.check_manifold(arrays["vertices"], arrays["faces"]))
            skin_watertight = bool(aether_geo.check_watertight(arrays["vertices"], arrays["faces"]))
            if complete_body_skin and (
                int(arrays["vertices"].shape[0]) < 1500 or not skin_manifold or not skin_watertight
            ):
                tpl = generate_manifold_body_skin_template(
                    bounds_min=(bmin[0], bmin[1], bmin[2]),
                    bounds_max=(bmax[0], bmax[1], bmax[2]),
                )
                tr_skin = aether_geo.transfer_skin_weights(
                    verts,
                    tris,
                    b_idx.astype(np.float64),
                    b_wt.astype(np.float64),
                    tpl["vertices"],
                    max_influences=4,
                    normalize_weights=True,
                )
                arrays["vertices"] = tpl["vertices"]
                arrays["faces"] = tpl["faces"]
                arrays["normals"] = tpl["normals"]
                arrays["uvs"] = tpl["uvs"]
                arrays["joints"] = np.asarray(tr_skin["joints"], dtype=np.float64)
                arrays["weights"] = np.asarray(tr_skin["weights"], dtype=np.float64)
                provenance = "underlayer_template"

        part_entries.append({"slot": slot, "provenance": provenance, **arrays})

    if complete_body_skin and not body_skin_found:
        tpl = generate_manifold_body_skin_template(
            bounds_min=(bmin[0], bmin[1], bmin[2]),
            bounds_max=(bmax[0], bmax[1], bmax[2]),
        )
        tr_skin = aether_geo.transfer_skin_weights(
            verts,
            tris,
            b_idx.astype(np.float64),
            b_wt.astype(np.float64),
            tpl["vertices"],
            max_influences=4,
            normalize_weights=True,
        )
        part_entries.insert(
            0,
            {
                "slot": "body_skin",
                "provenance": "underlayer_template",
                "vertices": tpl["vertices"],
                "faces": tpl["faces"],
                "normals": tpl["normals"],
                "uvs": tpl["uvs"],
                "joints": np.asarray(tr_skin["joints"], dtype=np.float64),
                "weights": np.asarray(tr_skin["weights"], dtype=np.float64),
            },
        )

    # Sort parts inner -> outer by WEARABLE_SLOT_DEFAULTS layer index
    part_entries.sort(
        key=lambda item: WEARABLE_SLOT_DEFAULTS.get(item["slot"], WEARABLE_SLOT_DEFAULTS["custom"])[
            0
        ]
    )

    # Push outer layers safely outside body_skin using @aether//geo C++20 SSOT
    skin_entry = next((p for p in part_entries if p["slot"] == "body_skin"), None)
    if push_out_shells and skin_entry is not None:
        inner_v = skin_entry["vertices"]
        inner_f = skin_entry["faces"]
        inner_n = skin_entry["normals"]
        for entry in part_entries:
            slot = entry["slot"]
            if slot == "body_skin":
                continue
            target_mm = -1.0
            if aether_ir is not None and hasattr(aether_ir, "parse_wearable_slot"):
                parsed_slot = aether_ir.parse_wearable_slot(slot)
                if parsed_slot is not None:
                    target_mm = float(aether_ir.default_wearable_clearance_mm(parsed_slot))
            pushed = aether_geo.push_out_shell_layers(
                inner_v,
                inner_f,
                entry["vertices"],
                entry["faces"],
                outer_slot=slot,
                inner_normals=inner_n,
                outer_normals=entry["normals"],
                target_clearance_mm=target_mm,
            )
            entry["vertices"] = np.asarray(pushed["vertices"], dtype=np.float64)
            if "normals" in pushed:
                entry["normals"] = np.asarray(pushed["normals"], dtype=np.float64)
            entry["min_observed_clearance_mm"] = float(
                pushed.get("min_observed_clearance_mm", 0.0)
            )
            entry["meets_ssot_clearance"] = bool(pushed.get("meets_ssot_clearance", True))

    # Process small accessories BEFORE merge so TRELLIS-refined accessory meshes are merged into GLB!
    small_meta_raw = (
        process_small_accessories(
            roi_boxes,
            dwpose_keypoints=dwpose_keypoints,
            limb_vertices=skin_entry["vertices"] if skin_entry is not None else verts,
            trellis_fn=trellis_fn,
        )
        if roi_boxes
        else []
    )
    small_meta_unmerged: list[dict[str, Any]] = []
    for item in small_meta_raw:
        refined = item.pop("refined_mesh", None)
        if refined is not None and int(refined["faces"].shape[0]) > 0 and int(refined["vertices"].shape[0]) >= 3:
            part_entries.append(
                {
                    "slot": item["slot"],
                    "provenance": item["provenance"],
                    "part_meta_override": item,
                    **refined,
                }
            )
        else:
            small_meta_unmerged.append(item)

    # Vectorized merge across parts (prefix sum vertex/index offsets; zero vertex loops!)
    merged_verts = np.concatenate([p["vertices"] for p in part_entries], axis=0)
    merged_norms = np.concatenate([p["normals"] for p in part_entries], axis=0)
    merged_uvs = np.concatenate([p["uvs"] for p in part_entries], axis=0)
    merged_joints = np.concatenate([p["joints"] for p in part_entries], axis=0)
    merged_weights = np.concatenate([p["weights"] for p in part_entries], axis=0)

    v_counts = [int(p["vertices"].shape[0]) for p in part_entries]
    f_counts = [int(p["faces"].shape[0]) for p in part_entries]
    v_offsets = np.cumsum([0] + v_counts[:-1]).tolist()
    f_offsets = np.cumsum([0] + f_counts[:-1]).tolist()

    merged_faces = np.concatenate(
        [p["faces"] + int(v_off) for p, v_off in zip(part_entries, v_offsets, strict=True)],
        axis=0,
    ).astype(np.int32)

    submeshes: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    manifest_parts: list[dict[str, Any]] = []
    for mat_i, (p, f_off, f_cnt) in enumerate(zip(part_entries, f_offsets, f_counts, strict=True)):
        slot = p["slot"]
        layer, mode, mat_cat, clearance = WEARABLE_SLOT_DEFAULTS.get(
            slot, WEARABLE_SLOT_DEFAULTS["custom"]
        )
        submeshes.append(
            {
                "name": slot,
                "vertex_offset": 0,
                "index_start": int(f_off * 3),
                "index_count": int(f_cnt * 3),
                "material_index": int(mat_i),
            }
        )
        materials.append(build_material_descriptor_for_slot(slot, part_normals=p["normals"]))
        if "part_meta_override" in p:
            manifest_parts.append(p["part_meta_override"])
        else:
            manifest_parts.append(
                {
                    "partId": f"{slot}_{mat_i}",
                    "slot": slot,
                    "layer": int(layer),
                    "attachmentMode": mode,
                    "materialCategory": int(mat_cat),
                    "minClearanceMm": float(clearance),
                    "occlusionRegions": [],
                    "occlusionMaskUri": "",
                    "provenance": p["provenance"],
                }
            )

    manifest_parts.extend(small_meta_unmerged)

    return {
        "vertices": merged_verts,
        "faces": merged_faces,
        "normals": merged_norms,
        "uvs": merged_uvs,
        "bone_indices": np.rint(merged_joints).astype(np.int32),
        "bone_weights": merged_weights,
        "submeshes": submeshes,
        "materials": materials,
        "wearable_manifest": {
            "schema_version": 1,
            "asset_id": "composable_human",
            "parts": manifest_parts,
        },
        "face_labels": np.asarray(seg_res.get("face_labels", []), dtype=np.int32),
    }


def extract_human_parsing_priors(
    frames: np.ndarray,
    *,
    precomputed: dict[str, Any] | None = None,
    require_serving: bool = False,
) -> dict[str, Any]:
    """Obtain 15-class semantic priors via Foundary ``human_parsing``, optional ``unveil-ai``, or explicit fail-closed error."""
    if precomputed is not None:
        return precomputed

    import os

    from synapse.bridge.foundary_client import (
        FoundaryClient,
        HttpFoundaryTransport,
        decode_foundary_ndarray,
        encode_foundary_ndarray,
    )

    if (
        os.environ.get("FOUNDARY_URL", "").strip()
        or os.environ.get("DERVGEN_SERVING_URL", "").strip()
    ):
        allow_lb = os.environ.get("SYNAPSE_ALLOW_LOOPBACK", "").strip().lower() in (
            "1",
            "true",
            "yes",
        )
        client = FoundaryClient(HttpFoundaryTransport(allow_loopback=allow_lb))
        resp = client.infer(
            "human_parsing",
            inputs={"frames": encode_foundary_ndarray(np.asarray(frames, dtype=np.uint8))},
            params={"return_probs": False},
        )
        lmaps = decode_foundary_ndarray(resp.outputs["label_maps"], dtype=np.int64)
        return {
            "label_maps": lmaps,
            "roi_boxes": resp.outputs.get("roi_boxes") or [],
            "dwpose_keypoints": resp.outputs.get("dwpose_keypoints") or {},
            "source": "foundary_human_parsing",
        }

    if not require_serving:
        try:
            import importlib

            priors_mod = importlib.import_module("unveil.priors")
            parser = priors_mod.HumanApparelParser()
            parsed = parser.parse_sequence(frames)
            label_maps = np.stack([np.asarray(p.label_map, dtype=np.int64) for p in parsed], axis=0)
            rois = (
                [
                    {
                        "label": r.label_name,
                        "label_id": int(r.label),
                        "bbox": [
                            float(r.bbox.x),
                            float(r.bbox.y),
                            float(r.bbox.x2),
                            float(r.bbox.y2),
                        ],
                        "score": float(r.confidence),
                        "short_side_px": float(r.short_side_px),
                        "resolved_slot": r.resolved_slot,
                    }
                    for r in parsed[0].rois
                ]
                if parsed
                else []
            )
            dwpose = parsed[0].dwpose_priors.to_dict() if parsed else {}
            return {
                "label_maps": label_maps,
                "roi_boxes": rois,
                "dwpose_keypoints": dwpose,
                "source": "unveil_ai_priors",
            }
        except ImportError:
            pass

    raise BackendUnavailableError(
        "Neither FOUNDARY_URL/DERVGEN_SERVING_URL nor unveil-ai priors are configured for human_parsing.",
        agent_fix_hint=(
            "Start dervgen_serving / set FOUNDARY_URL or DERVGEN_SERVING_URL, "
            "or provide --priors-json / install unveil-ai."
        ),
    )


def _build_views_from_camera_trajectory(
    camera_trajectory: Any,
    lmaps: np.ndarray,
    w: int,
    h: int,
) -> list[dict[str, Any]]:
    """Build multi-view MRF camera projections from reconstructed `camera_trajectory` (or fallback)."""
    n_views = int(lmaps.shape[0])
    extrinsics = getattr(camera_trajectory, "extrinsics", None) if camera_trajectory is not None else None
    if extrinsics is not None and len(extrinsics) >= 1:
        ext_arr = np.asarray(extrinsics, dtype=np.float64)
        sample_count = min(4, len(ext_arr))
        idxs = np.linspace(0, len(ext_arr) - 1, sample_count, dtype=np.int64).tolist()
        intr = getattr(camera_trajectory, "intrinsics", None)
        fx = float(intr[0, 0]) if intr is not None and np.asarray(intr).shape == (3, 3) else float(max(w, h))
        fy = float(intr[1, 1]) if intr is not None and np.asarray(intr).shape == (3, 3) else float(max(w, h))
        proj = np.array(
            [
                [2.0 * fx / max(float(w), 1.0), 0.0, 0.0, 0.0],
                [0.0, 2.0 * fy / max(float(h), 1.0), 0.0, 0.0],
                [0.0, 0.0, -1.002, -0.2],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        views: list[dict[str, Any]] = []
        for fi in idxs:
            c2w = np.asarray(ext_arr[fi], dtype=np.float64).reshape(4, 4)
            w2c = np.linalg.inv(c2w)
            vp_col = (proj @ w2c).T.reshape(-1).tolist()
            cam_orig = c2w[:3, 3].tolist()
            views.append(
                {
                    "width": w,
                    "height": h,
                    "view_proj": [float(v) for v in vp_col],
                    "camera_origin": [float(v) for v in cam_orig],
                    "label_map": lmaps[fi % n_views],
                }
            )
        return views

    views = []
    for vi in range(min(4, max(1, n_views))):
        angle = 0.5 * np.pi * vi
        c, s = float(np.cos(angle)), float(np.sin(angle))
        vp = [c, 0.0, s, 0.0, 0.0, 1.0, 0.0, 0.0, -s, 0.0, c, 0.0, 0.0, -0.8, 0.0, 1.0]
        views.append(
            {
                "width": w,
                "height": h,
                "view_proj": vp,
                "camera_origin": [2.0 * s, 0.9, 2.0 * c],
                "label_map": lmaps[vi % n_views],
            }
        )
    return views


def run_composable_human_video_pipeline(
    *,
    frames: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
    glb_path: Path,
    manifest_path: Path | None = None,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
    kinematics: MocapKinematics | None = None,
    camera_trajectory: Any = None,
    texture_paths: dict[str, Path] | None = None,
    fps: float = 30.0,
    precomputed_priors: dict[str, Any] | None = None,
    require_serving: bool = False,
) -> ComposableHumanExportReport:
    """End-to-end thin composable human video-to-GLB decomposition & export pipeline."""
    priors = extract_human_parsing_priors(
        frames,
        precomputed=precomputed_priors,
        require_serving=require_serving,
    )
    lmaps = np.asarray(priors["label_maps"], dtype=np.int64)
    h, w = int(lmaps.shape[1]), int(lmaps.shape[2])
    views = _build_views_from_camera_trajectory(camera_trajectory, lmaps, w, h)

    decomp = decompose_human_mesh_mrf(
        vertices,
        faces,
        views,
        normals=normals,
        uvs=uvs,
        roi_boxes=priors.get("roi_boxes"),
        dwpose_keypoints=priors.get("dwpose_keypoints"),
        complete_body_skin=True,
        push_out_shells=True,
    )

    return export_composable_human_glb(
        glb_path=glb_path,
        manifest_path=manifest_path,
        vertices=decomp["vertices"],
        faces=decomp["faces"],
        normals=decomp["normals"],
        uvs=decomp["uvs"],
        submeshes=decomp["submeshes"],
        materials=decomp["materials"],
        joints=build_default_humanoid_skeleton(),
        bone_indices=decomp["bone_indices"],
        bone_weights=decomp["bone_weights"],
        kinematics=kinematics,
        wearable_manifest=decomp["wearable_manifest"],
        texture_paths=texture_paths,
        fps=fps,
        require_skinning=True,
        embed_textures=bool(texture_paths),
        auto_synth_skinning=False,
    )
