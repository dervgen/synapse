"""Composable digital human GLB binary export, PNG encoding, and morph-target I/O."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.aether_bridge import (
    get_aether_asset_ir,
    require_aether_asset_ir,
    require_aether_geo,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon._human_rig import (
    ARKIT52_BLENDSHAPE_NAMES,
    ComposableHumanExportReport,
    _build_wearable_manifest,
    _normalize_triangles_and_normals,
    _validate_skinning_inputs,
    build_arkit52_morph_targets,
    build_default_humanoid_skeleton,
    build_walk_animation_clip,
    compute_rigid_humanoid_skinning,
    partition_humanoid_submeshes_vectorized,
)
from synapse.recon.types import MeshGeometry, MocapKinematics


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
        min_v = (
            [float(x) for x in np.min(slice_k, axis=0).tolist()] if sub_v > 0 else [0.0, 0.0, 0.0]
        )
        max_v = (
            [float(x) for x in np.max(slice_k, axis=0).tolist()] if sub_v > 0 else [0.0, 0.0, 0.0]
        )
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
    return all(
        int(accessors[int(t["POSITION"])].get("count", -2)) == pos_count
        for t in targets
        if "POSITION" in t
    )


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


def _encode_png_bytes_stdlib(rgb_u8: np.ndarray) -> bytes:
    """Encode a uint8 RGB/RGBA array into in-memory PNG bytes using stdlib zlib."""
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
    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            _chunk(b"IHDR", ihdr),
            _chunk(b"IDAT", compressed),
            _chunk(b"IEND", b""),
        ]
    )


def export_gnm_head_glb(
    gnm_model: Any,
    glb_path: str | Path,
    *,
    identity_coeffs: np.ndarray | None = None,
    expression_coeffs: np.ndarray | None = None,
    joint_rotations: np.ndarray | None = None,
    translation: np.ndarray | None = None,
    pbr_pack: Any = None,
    include_arkit52_morphs: bool = True,
    apply_cranial_offset: bool = True,
    embed_skin_textures: bool = False,
    flip_v_for_gltf: bool = False,
) -> dict[str, Any]:
    """Export a full multi-UDIM (1001..1007) GNM v3.0 head mesh to a binary glTF 2.0 ``.glb``.

    Features (PR-GNM06):
    - Pure-stdlib binary GLB 2.0 writer (zero external dependency on native asset_ir).
    - Emits one primitive per available GNM UDIM tile (7 primitives / 35,324 tris on full GNM).
    - Every primitive carries ``POSITION``, ``NORMAL``, ``TEXCOORD_0`` in ``[0, 1]^2``,
      ``JOINTS_0`` (UINT16 VEC4), ``WEIGHTS_0`` (FLOAT32 VEC4), and optional 52 ARKit
      morph targets sliced directly via ``submesh.render_to_gnm_vertex``.
    - 4-joint GNM rig skin (``neck``, ``head``, ``left_eye``, ``right_eye``).
    - Preserves PNG/glTF V-axis reciprocity (``flip_v_for_gltf=False`` matches
      ``FacialPBRPack`` row-0 = v=0 PNGs).
    """
    from synapse.recon._human_materials import build_gnm_udim_material_descriptors
    from synapse.recon.face_tex.gnm_rig_bridge import GnmExpressionBridge
    from synapse.recon.face_tex.topology import compute_vertex_tangent_frame
    from synapse.style.aces_color import linear_to_srgb

    out_path = Path(glb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    full_verts = gnm_model.forward(
        identity=identity_coeffs,
        expression=expression_coeffs,
        joint_rotations=joint_rotations,
        translation=translation,
        apply_cranial_offset=apply_cranial_offset,
    ).astype(np.float32)

    submeshes = gnm_model.extract_all_udim_submeshes()
    if not submeshes:
        raise ContractValidationError("GNM model yielded 0 UDIM submeshes for GLB export.")

    mat_descs_all = build_gnm_udim_material_descriptors(pbr_pack=pbr_pack)
    mat_by_tile = {int(m["udim_tile"]): m for m in mat_descs_all}

    arkit_deltas_full: np.ndarray | None = None
    if include_arkit52_morphs:
        bridge = GnmExpressionBridge.from_model(gnm_model)
        arkit_deltas_full = bridge.build_arkit52_vertex_deltas(gnm_model)  # (52, V, 3)

    bin_data = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def _pad4() -> None:
        while len(bin_data) % 4 != 0:
            bin_data.append(0)

    def _push_accessor(
        arr: np.ndarray,
        *,
        component_type: int,
        acc_type: str,
        target: int | None = None,
        include_minmax: bool = False,
    ) -> int:
        _pad4()
        raw_bytes = np.ascontiguousarray(arr).tobytes()
        bv_idx = len(buffer_views)
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": len(bin_data),
            "byteLength": len(raw_bytes),
        }
        if target is not None:
            bv["target"] = target
        buffer_views.append(bv)
        bin_data.extend(raw_bytes)
        _pad4()

        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if include_minmax and arr.shape[0] > 0:
            if arr.ndim == 1:
                acc["min"] = [float(np.min(arr))]
                acc["max"] = [float(np.max(arr))]
            else:
                acc["min"] = [float(x) for x in np.min(arr, axis=0).tolist()]
                acc["max"] = [float(x) for x in np.max(arr, axis=0).tolist()]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    # Skinning weights on full GNM vertices: (J, V) -> top-4 joints per vertex (V, 4)
    n_joints = int(gnm_model.num_joints)
    w_jv = np.asarray(gnm_model.skinning_weights, dtype=np.float32)  # (J, V)
    w_vj = w_jv.T  # (V, J)
    joints4_full = np.zeros((gnm_model.num_vertices, 4), dtype=np.uint16)
    weights4_full = np.zeros((gnm_model.num_vertices, 4), dtype=np.float32)
    k_copy = min(4, n_joints)
    if n_joints <= 4:
        joints4_full[:, :k_copy] = np.arange(k_copy, dtype=np.uint16)[None, :]
        weights4_full[:, :k_copy] = w_vj[:, :k_copy]
    else:
        top_j = np.argsort(-w_vj, axis=1)[:, :4]
        joints4_full = top_j.astype(np.uint16)
        weights4_full = np.take_along_axis(w_vj, top_j, axis=1).astype(np.float32)
    w_sum = np.sum(weights4_full, axis=1, keepdims=True)
    weights4_full = np.where(
        w_sum > 1e-6,
        weights4_full / np.maximum(w_sum, 1e-6),
        np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
    ).astype(np.float32)

    images_gltf: list[dict[str, Any]] = []
    textures_gltf: list[dict[str, Any]] = []
    skin_base_tex_idx: int | None = None
    if embed_skin_textures and pbr_pack is not None and hasattr(pbr_pack, "albedo"):
        albedo_srgb = np.clip(np.round(linear_to_srgb(pbr_pack.albedo) * 255.0), 0.0, 255.0).astype(
            np.uint8
        )
        if flip_v_for_gltf:
            albedo_srgb = albedo_srgb[::-1].copy()
        png_bytes = _encode_png_bytes_stdlib(albedo_srgb)
        _pad4()
        img_bv = len(buffer_views)
        buffer_views.append(
            {
                "buffer": 0,
                "byteOffset": len(bin_data),
                "byteLength": len(png_bytes),
            }
        )
        bin_data.extend(png_bytes)
        _pad4()
        images_gltf.append({"bufferView": img_bv, "mimeType": "image/png", "name": "skin_albedo"})
        textures_gltf.append({"source": 0})
        skin_base_tex_idx = 0

    gltf_materials: list[dict[str, Any]] = []
    primitives: list[dict[str, Any]] = []
    total_tris = 0
    total_verts = 0

    for tile_id in sorted(submeshes.keys()):
        sub = submeshes[tile_id]
        r_idx = sub.render_to_gnm_vertex
        sub_pos = np.ascontiguousarray(full_verts[r_idx], dtype=np.float32)
        sub_tris = np.ascontiguousarray(sub.triangles, dtype=np.uint32)
        sub_uvs = np.ascontiguousarray(sub.uvs, dtype=np.float32)
        if flip_v_for_gltf:
            sub_uvs = sub_uvs.copy()
            sub_uvs[:, 1] = 1.0 - sub_uvs[:, 1]
        sub_uvs = np.clip(sub_uvs, 0.0, 1.0).astype(np.float32)
        sub_nrm, _, _ = compute_vertex_tangent_frame(sub_pos, sub.triangles, sub.uvs)
        sub_joints = np.ascontiguousarray(joints4_full[r_idx], dtype=np.uint16)
        sub_weights = np.ascontiguousarray(weights4_full[r_idx], dtype=np.float32)

        pos_acc = _push_accessor(
            sub_pos, component_type=5126, acc_type="VEC3", target=34962, include_minmax=True
        )
        nrm_acc = _push_accessor(
            np.ascontiguousarray(sub_nrm, dtype=np.float32),
            component_type=5126,
            acc_type="VEC3",
            target=34962,
        )
        uv_acc = _push_accessor(sub_uvs, component_type=5126, acc_type="VEC2", target=34962)
        jnt_acc = _push_accessor(sub_joints, component_type=5123, acc_type="VEC4", target=34962)
        wgt_acc = _push_accessor(sub_weights, component_type=5126, acc_type="VEC4", target=34962)
        idx_acc = _push_accessor(
            sub_tris.reshape(-1),
            component_type=5125,
            acc_type="SCALAR",
            target=34963,
            include_minmax=True,
        )

        mat_idx = len(gltf_materials)
        desc = mat_by_tile.get(tile_id, mat_descs_all[0])
        pbr_mr: dict[str, Any] = {
            "baseColorFactor": list(desc["base_color_factor"]),
            "metallicFactor": float(desc["metallic_factor"]),
            "roughnessFactor": float(desc["roughness_factor"]),
        }
        if tile_id == 1001 and skin_base_tex_idx is not None:
            pbr_mr["baseColorTexture"] = {"index": skin_base_tex_idx}
        mat_entry: dict[str, Any] = {
            "name": desc["name"],
            "pbrMetallicRoughness": pbr_mr,
            "alphaMode": desc.get("alpha_mode", "OPAQUE"),
            "extras": dict(desc.get("extras", {})),
        }
        gltf_materials.append(mat_entry)

        prim: dict[str, Any] = {
            "attributes": {
                "POSITION": pos_acc,
                "NORMAL": nrm_acc,
                "TEXCOORD_0": uv_acc,
                "JOINTS_0": jnt_acc,
                "WEIGHTS_0": wgt_acc,
            },
            "indices": idx_acc,
            "material": mat_idx,
            "extras": {"udim_tile": int(tile_id), "name": sub.name},
        }
        if arkit_deltas_full is not None:
            sub_deltas = np.ascontiguousarray(arkit_deltas_full[:, r_idx, :], dtype=np.float32)
            prim["targets"] = _append_morph_accessors_for_primitive(
                bin_data, buffer_views, accessors, sub_deltas
            )

        primitives.append(prim)
        total_tris += sub.num_triangles
        total_verts += sub.num_vertices

    # Build 4-joint GNM skeleton nodes + inverseBindMatrices (column-major 4x4 float32)
    bind_joints = gnm_model.joint_positions_bind_pose(identity_coeffs).astype(np.float32)
    if apply_cranial_offset:
        bind_joints = (bind_joints - gnm_model.cranial_offset).astype(np.float32)

    nodes: list[dict[str, Any]] = [{"name": "gnm_head_mesh", "mesh": 0, "skin": 0}]
    joint_node_indices: list[int] = []
    children_map: dict[int, list[int]] = {j: [] for j in range(n_joints)}
    for j in range(1, n_joints):
        p = int(gnm_model.joint_parent_indices[j])
        if 0 <= p < n_joints:
            children_map[p].append(j)

    ibms = np.zeros((n_joints, 16), dtype=np.float32)
    for j in range(n_joints):
        node_idx = len(nodes)
        joint_node_indices.append(node_idx)
        if j == 0:
            loc_t = bind_joints[0]
        else:
            p = int(gnm_model.joint_parent_indices[j])
            loc_t = bind_joints[j] - bind_joints[p]
        j_node: dict[str, Any] = {
            "name": str(gnm_model.joint_names[j]),
            "translation": [float(loc_t[0]), float(loc_t[1]), float(loc_t[2])],
        }
        if children_map[j]:
            j_node["children"] = [1 + c for c in children_map[j]]
        nodes.append(j_node)
        ibm = np.eye(4, dtype=np.float32)
        ibm[:3, 3] = -bind_joints[j]
        ibms[j] = ibm.T.reshape(16)  # glTF MAT4 is column-major

    ibm_acc = _push_accessor(ibms, component_type=5126, acc_type="MAT4")

    mesh_obj: dict[str, Any] = {"name": "gnm_v3_head", "primitives": primitives}
    if arkit_deltas_full is not None:
        mesh_obj["weights"] = [0.0] * len(ARKIT52_BLENDSHAPE_NAMES)
        mesh_obj["extras"] = {"targetNames": list(ARKIT52_BLENDSHAPE_NAMES)}

    doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "dervgen-synapse-gnm-v3",
            "extras": {
                "gnm_version": str(gnm_model.version),
                "gnm_variant": str(gnm_model.variant),
                "udim_tiles": sorted(int(k) for k in submeshes),
                "flip_v_for_gltf": bool(flip_v_for_gltf),
            },
        },
        "scene": 0,
        "scenes": [{"nodes": [0, joint_node_indices[0]]}],
        "nodes": nodes,
        "meshes": [mesh_obj],
        "skins": [
            {
                "name": "gnm_head_rig",
                "joints": joint_node_indices,
                "skeleton": joint_node_indices[0],
                "inverseBindMatrices": ibm_acc,
            }
        ],
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_data)}],
    }
    if images_gltf:
        doc["images"] = images_gltf
        doc["textures"] = textures_gltf

    json_bytes = json.dumps(doc, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "
    _pad4()

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_data)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    json_hdr = struct.pack("<II", len(json_bytes), 0x4E4F534A)
    bin_hdr = struct.pack("<II", len(bin_data), 0x004E4942)
    out_path.write_bytes(header + json_hdr + json_bytes + bin_hdr + bytes(bin_data))

    return {
        "glb_path": str(out_path),
        "udim_tiles": sorted(int(k) for k in submeshes),
        "primitive_count": len(primitives),
        "total_vertices": int(total_verts),
        "total_triangles": int(total_tris),
        "morph_target_count": len(ARKIT52_BLENDSHAPE_NAMES) if arkit_deltas_full is not None else 0,
        "embedded_skin_texture": skin_base_tex_idx is not None,
    }


def _register_default_gnm_head_exporter() -> None:
    from synapse.mocap.human_motion_fusion import register_gnm_head_exporter

    register_gnm_head_exporter(export_gnm_head_glb)


_register_default_gnm_head_exporter()
