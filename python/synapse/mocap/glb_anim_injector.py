"""Binary glTF 2.0 (.glb) full-frame skeletal animation injector & skinned-mesh reader.

Enables injecting retargeted ``MocapKinematics`` (full-frame root translations +
all-joint local quaternion rotations) into any rigged Hero ``.glb`` character
without losing PBR textures, materials, or skinning weights, and extracts the
exact same skinned geometry + IBMs for synchronized offline OpenUSD ``UsdSkel``
export to ``caelum-core``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import ContractValidationError
from synapse.mocap._fk_math import topological_joint_order
from synapse.mocap.retargeting import SkeletonRigSpec, extract_glb_skeleton_spec
from synapse.mocap.types import MeshGeometry, MocapKinematics


@dataclass(frozen=True)
class GlbSkinnedMeshData:
    """Extracted skinned mesh & skeleton buffers from a Hero ``.glb`` character."""

    mesh: MeshGeometry
    joint_indices: np.ndarray  # (V, 4) int32
    joint_weights: np.ndarray  # (V, 4) float32
    inverse_bind_matrices: np.ndarray  # (J, 4, 4) float32 (column-major -> standard row-mat)
    rig_spec: SkeletonRigSpec
    base_color_rgb: tuple[float, float, float] = (0.72, 0.72, 0.75)


def _parse_glb_chunks(glb_path: Path) -> tuple[dict[str, Any], bytearray]:
    """Read and validate glTF 2.0 JSON and BIN chunks from a ``.glb`` file."""
    from synapse.io.glb import parse_glb_chunks

    return parse_glb_chunks(glb_path)


def _write_glb_chunks(out_path: Path, doc: dict[str, Any], bin_data: bytearray) -> Path:
    """Serialize glTF 2.0 JSON and 4-byte-padded BIN chunks into a valid ``.glb`` file."""
    from synapse.io.glb import write_glb_chunks

    return write_glb_chunks(out_path, doc, bin_data)


_COMP_DTYPE: dict[int, tuple[Any, int]] = {
    5120: (np.int8, 1),
    5121: (np.uint8, 1),
    5122: (np.int16, 2),
    5123: (np.uint16, 2),
    5125: (np.uint32, 4),
    5126: (np.float32, 4),
}

_TYPE_COUNT: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _read_accessor(
    doc: dict[str, Any],
    bin_data: bytearray,
    accessor_idx: int,
) -> np.ndarray:
    """Decode a glTF accessor into a contiguous NumPy array."""
    acc = doc["accessors"][int(accessor_idx)]
    bv = doc["bufferViews"][int(acc["bufferView"])]
    comp_type = int(acc["componentType"])
    dtype, item_bytes = _COMP_DTYPE[comp_type]
    n_comp = _TYPE_COUNT[str(acc["type"])]
    count = int(acc["count"])
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    elem_bytes = n_comp * item_bytes
    stride = int(bv.get("byteStride") or elem_bytes)

    if stride == elem_bytes:
        arr = np.frombuffer(bin_data, dtype=dtype, count=count * n_comp, offset=offset).copy()
    else:
        raw_u8 = np.frombuffer(bin_data, dtype=np.uint8, count=count * stride, offset=offset)
        packed = np.ascontiguousarray(raw_u8.reshape(count, stride)[:, :elem_bytes])
        arr = packed.view(dtype).reshape(count * n_comp).copy()

    if n_comp > 1:
        return arr.reshape(count, n_comp)
    return arr.reshape(count)


def _append_accessor(
    doc: dict[str, Any],
    bin_data: bytearray,
    arr: np.ndarray,
    *,
    acc_type: str,
    component_type: int = 5126,
    include_minmax: bool = False,
) -> int:
    """Append a contiguous float32 array as a new bufferView + accessor in *doc*."""
    while len(bin_data) % 4 != 0:
        bin_data.append(0)
    data_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    byte_offset = len(bin_data)
    raw = data_f32.tobytes()
    bin_data.extend(raw)
    while len(bin_data) % 4 != 0:
        bin_data.append(0)

    bvs = doc.setdefault("bufferViews", [])
    bv_idx = len(bvs)
    bvs.append(
        {
            "buffer": 0,
            "byteOffset": byte_offset,
            "byteLength": len(raw),
        }
    )

    accs = doc.setdefault("accessors", [])
    acc_idx = len(accs)
    acc_entry: dict[str, Any] = {
        "bufferView": bv_idx,
        "componentType": component_type,
        "count": int(data_f32.shape[0]),
        "type": acc_type,
    }
    if include_minmax and data_f32.size > 0:
        if data_f32.ndim == 1:
            acc_entry["min"] = [float(np.min(data_f32))]
            acc_entry["max"] = [float(np.max(data_f32))]
        else:
            acc_entry["min"] = [float(v) for v in np.min(data_f32, axis=0).tolist()]
            acc_entry["max"] = [float(v) for v in np.max(data_f32, axis=0).tolist()]
    accs.append(acc_entry)
    return acc_idx


def _resolve_morph_target_node(
    doc: dict[str, Any],
    morph_target_node_name: str | None,
) -> tuple[int, int]:
    """Find ``(node_idx, morph_target_count)`` for a glTF node whose mesh carries morph targets."""
    nodes = doc.get("nodes") or []
    meshes = doc.get("meshes") or []
    for n_idx, node in enumerate(nodes):
        if (
            morph_target_node_name is not None
            and str(node.get("name", "")) != morph_target_node_name
        ):
            continue
        mesh_idx = node.get("mesh")
        if mesh_idx is None:
            continue
        m_i = int(mesh_idx)
        if not (0 <= m_i < len(meshes)):
            continue
        prims = meshes[m_i].get("primitives") or []
        if not prims:
            continue
        targets = prims[0].get("targets") or []
        if len(targets) > 0:
            return n_idx, len(targets)
    if morph_target_node_name is not None:
        raise ContractValidationError(
            f"Morph target node '{morph_target_node_name}' not found or has no mesh morph targets.",
            agent_fix_hint="Verify morph_target_node_name matches a glTF node whose mesh primitives define targets.",
        )
    raise ContractValidationError(
        "No glTF node with mesh morph targets found for morph_weights animation injection.",
        agent_fix_hint="Export mesh with ARKit52 morph targets before injecting morph_weights.",
    )


def inject_motion_into_glb(
    source_glb_path: str | Path,
    kinematics: MocapKinematics,
    output_glb_path: str | Path,
    *,
    clip_name: str = "extracted_motion",
    replace_animations: bool = True,
    morph_weights: np.ndarray | None = None,
    morph_target_node_name: str | None = None,
) -> dict[str, Any]:
    """Inject full-frame retargeted ``MocapKinematics`` into a rigged Hero ``.glb``.

    Writes exact per-frame ``times``, root ``translation``, per-joint unit
    quaternion ``rotation (x, y, z, w)`` channels targeting ``skin[0].joints``,
    and optional per-frame ``weights`` morph target channels (e.g. ``(T, 52)``
    ARKit52 facial expressions) so ``fulgur`` plays the motion natively at 60fps+.
    """
    src_path = Path(source_glb_path)
    out_path = Path(output_glb_path)
    if kinematics.joint_rotations_xyzw is None:
        raise ContractValidationError(
            "inject_motion_into_glb requires kinematics.joint_rotations_xyzw (T, J, 4).",
            agent_fix_hint="Run retarget_motion_to_rig() before injecting into a Hero GLB.",
        )

    doc, bin_data = _parse_glb_chunks(src_path)
    rig_spec = extract_glb_skeleton_spec(src_path)
    n_rig_joints = len(rig_spec.node_indices)

    rots = np.asarray(kinematics.joint_rotations_xyzw, dtype=np.float32)
    t_count, n_kin_joints, _ = rots.shape
    if t_count < 1:
        raise ContractValidationError("Cannot inject zero-frame kinematics into GLB.")
    if not bool(np.all(np.isfinite(rots))):
        raise ContractValidationError("Non-finite quaternion detected in joint_rotations_xyzw.")

    # Normalize quaternions strictly before writing
    q_norms = np.linalg.norm(rots, axis=-1, keepdims=True)
    rots = np.where(
        q_norms > 1e-8,
        rots / np.maximum(q_norms, 1e-8),
        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    )

    fps = float(kinematics.fps) if kinematics.fps > 0 else 30.0
    times = (np.arange(t_count, dtype=np.float32) / np.float32(fps)).astype(np.float32)
    time_acc_idx = _append_accessor(doc, bin_data, times, acc_type="SCALAR", include_minmax=True)

    # Match kinematics joint names -> glTF skin joint node indices
    kin_name_to_idx = {str(n): i for i, n in enumerate(kinematics.joint_names)}

    samplers: list[dict[str, Any]] = []
    channels: list[dict[str, Any]] = []

    root_rig_j = next((i for i, p_i in enumerate(rig_spec.parent_indices) if p_i < 0), 0)
    arm_scale_xyz = np.asarray(rig_spec.armature_scale_xyz, dtype=np.float64)
    arm_scale_xyz = np.where(np.abs(arm_scale_xyz) > 1e-6, arm_scale_xyz, 1.0)
    arm_q = np.asarray(rig_spec.armature_rotation_xyzw, dtype=np.float64)
    arm_q_inv = np.array([-arm_q[0], -arm_q[1], -arm_q[2], arm_q[3]], dtype=np.float64)

    def _rot_vec_inv(v: np.ndarray) -> np.ndarray:
        qv = arm_q_inv[:3]
        qw = float(arm_q_inv[3])
        t_v = 2.0 * np.cross(qv, v)
        return v + qw * t_v + np.cross(qv, t_v)

    def _q_mul_single(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        ax, ay, az, aw = float(a[0]), float(a[1]), float(a[2]), float(a[3])
        bx, by, bz, bw = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        return np.array(
            [
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
                aw * bw - ax * bx - ay * by - az * bz,
            ],
            dtype=np.float64,
        )

    # 1. Root translation channel on actual root joint (converted back into Armature local space)
    if kinematics.root_translations is not None and len(rig_spec.node_indices) > root_rig_j:
        rt = np.asarray(kinematics.root_translations, dtype=np.float64)
        if rt.shape == (t_count, 3) and bool(np.all(np.isfinite(rt))):
            rt_local = np.empty((t_count, 3), dtype=np.float32)
            for f in range(t_count):
                rt_local[f] = (_rot_vec_inv(rt[f]) / arm_scale_xyz).astype(np.float32)
            trans_acc = _append_accessor(doc, bin_data, rt_local, acc_type="VEC3")
            s_idx = len(samplers)
            samplers.append({"input": time_acc_idx, "interpolation": "LINEAR", "output": trans_acc})
            channels.append(
                {
                    "sampler": s_idx,
                    "target": {
                        "node": int(rig_spec.node_indices[root_rig_j]),
                        "path": "translation",
                    },
                }
            )

    # 2. Per-joint rotation channels for every matched joint
    animated_joints = 0
    for rig_j in range(n_rig_joints):
        rig_name = rig_spec.joint_names[rig_j]
        node_id = int(rig_spec.node_indices[rig_j])
        kin_j = kin_name_to_idx.get(rig_name)
        if kin_j is None and rig_j < n_kin_joints and n_kin_joints == n_rig_joints:
            kin_j = rig_j
        if kin_j is None or kin_j >= n_kin_joints:
            continue
        q_seq = rots[:, kin_j, :].copy()
        if rig_j == root_rig_j:
            # Remove Armature ancestor rotation (and conjugate by reflection when det < 0)
            # so glTF runtime R_armature * S_armature * R_local * S_armature^{-1} == R_world
            s_signs = np.where(arm_scale_xyz < 0.0, -1.0, 1.0)
            for f in range(t_count):
                q_loc = _q_mul_single(arm_q_inv, q_seq[f].astype(np.float64))
                if rig_spec.armature_det_sign < 0.0:
                    q_loc[:3] *= rig_spec.armature_det_sign * s_signs
                qn = float(np.linalg.norm(q_loc))
                q_seq[f] = (q_loc / max(qn, 1e-12)).astype(np.float32)
        rot_acc = _append_accessor(doc, bin_data, q_seq, acc_type="VEC4")
        s_idx = len(samplers)
        samplers.append({"input": time_acc_idx, "interpolation": "LINEAR", "output": rot_acc})
        channels.append(
            {
                "sampler": s_idx,
                "target": {"node": node_id, "path": "rotation"},
            }
        )
        animated_joints += 1

    # 3. Optional morph target weights channel (glTF 2.0 target.path = "weights")
    morph_target_count = 0
    if morph_weights is not None:
        mw = np.asarray(morph_weights, dtype=np.float32)
        if mw.ndim != 2:
            raise ContractValidationError(
                f"morph_weights must be 2D (T, M), got shape {mw.shape}.",
                agent_fix_hint="Pass morph_weights as a float32 array of shape (frame_count, num_targets).",
            )
        if int(mw.shape[0]) != t_count:
            raise ContractValidationError(
                f"morph_weights frame count ({mw.shape[0]}) != kinematics frame count ({t_count}).",
                agent_fix_hint="Resample or pad morph_weights to match kinematics.frame_count.",
            )
        if not bool(np.all(np.isfinite(mw))):
            raise ContractValidationError(
                "Non-finite values detected in morph_weights.",
                agent_fix_hint="Replace NaN/Inf morph weights before GLB animation injection.",
            )
        morph_node_idx, expected_targets = _resolve_morph_target_node(doc, morph_target_node_name)
        if int(mw.shape[1]) != expected_targets:
            raise ContractValidationError(
                f"morph_weights target count ({mw.shape[1]}) != mesh morph targets ({expected_targets}).",
                agent_fix_hint="Ensure morph_weights.shape[1] matches len(mesh.primitives[0].targets).",
            )
        # glTF 2.0 stores morph target weights as a flat SCALAR accessor of length T * M.
        weights_acc = _append_accessor(
            doc,
            bin_data,
            np.ascontiguousarray(mw.reshape(-1), dtype=np.float32),
            acc_type="SCALAR",
            include_minmax=True,
        )
        s_idx = len(samplers)
        samplers.append({"input": time_acc_idx, "interpolation": "LINEAR", "output": weights_acc})
        channels.append(
            {
                "sampler": s_idx,
                "target": {"node": morph_node_idx, "path": "weights"},
            }
        )
        morph_target_count = expected_targets

    if kinematics.provenance is not None or kinematics.license_id is not None:
        asset_extras = doc.setdefault("asset", {}).setdefault("extras", {})
        if isinstance(asset_extras, dict):
            if kinematics.provenance is not None:
                asset_extras["motion_provenance"] = kinematics.provenance
            if kinematics.license_id is not None:
                asset_extras["motion_license_id"] = kinematics.license_id

    anim_obj = {"name": clip_name, "channels": channels, "samplers": samplers}
    if replace_animations:
        doc["animations"] = [anim_obj]
    else:
        doc.setdefault("animations", []).append(anim_obj)

    _write_glb_chunks(out_path, doc, bin_data)
    return {
        "output_glb": str(out_path),
        "clip_name": clip_name,
        "frame_count": t_count,
        "fps": fps,
        "animated_joint_count": animated_joints,
        "channel_count": len(channels),
        "rig_joint_count": n_rig_joints,
        "has_morph_weights": morph_target_count > 0,
        "morph_weight_channel_targets": morph_target_count,
    }


def extract_glb_skinned_mesh(glb_path: str | Path) -> GlbSkinnedMeshData:
    """Extract merged skinned mesh, ``JOINTS_0``, ``WEIGHTS_0``, and IBMs from a Hero ``.glb``.

    Used to bridge the exact same Hero character into OpenUSD ``UsdSkel`` for
    synchronized offline path tracing in ``caelum-core``.
    """
    p = Path(glb_path)
    doc, bin_data = _parse_glb_chunks(p)
    rig_spec = extract_glb_skeleton_spec(p)

    skins = doc.get("skins") or []
    n_joints = len(rig_spec.joint_names)
    ibms = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], n_joints, axis=0)
    if skins and "inverseBindMatrices" in skins[0]:
        raw_ibms = _read_accessor(doc, bin_data, int(skins[0]["inverseBindMatrices"])).astype(
            np.float32
        )
        # glTF stores MAT4 in column-major order -> reshape (J, 4, 4) transposed to standard math form
        if raw_ibms.shape == (n_joints, 16):
            ibms = np.transpose(raw_ibms.reshape(n_joints, 4, 4), (0, 2, 1)).copy()

    meshes = doc.get("meshes") or []
    if not meshes:
        raise ContractValidationError(f"GLB '{p.name}' contains no meshes.")

    # Compute world transform for every glTF node so mesh vertices are normalized into Y-up metres
    nodes = doc.get("nodes") or []
    node_parent: dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children") or []:
            node_parent[int(ch)] = ni

    def _node_local_mat4(nd: dict[str, Any]) -> np.ndarray:
        if "matrix" in nd:
            return np.asarray(nd["matrix"], dtype=np.float64).reshape(4, 4).T
        m = np.eye(4, dtype=np.float64)
        s = np.asarray(nd.get("scale", [1.0, 1.0, 1.0]), dtype=np.float64)[:3]
        q = np.asarray(nd.get("rotation", [0.0, 0.0, 0.0, 1.0]), dtype=np.float64)[:4]
        qn = float(np.linalg.norm(q))
        x, y, z, w = (q / qn) if qn > 1e-12 else (0.0, 0.0, 0.0, 1.0)
        rot = np.array(
            [
                [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
                [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
                [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
            ],
            dtype=np.float64,
        )
        m[:3, :3] = rot * s[None, :]
        m[:3, 3] = np.asarray(nd.get("translation", [0.0, 0.0, 0.0]), dtype=np.float64)[:3]
        return m

    def _node_world_mat4(ni: int) -> np.ndarray:
        chain: list[int] = []
        cur = ni
        steps = 0
        while cur >= 0 and steps < 64:
            chain.append(cur)
            cur = node_parent.get(cur, -1)
            steps += 1
        acc = np.eye(4, dtype=np.float64)
        for cid in reversed(chain):
            acc = acc @ _node_local_mat4(nodes[cid])
        return acc

    # Ensure strict topological ordering (parent index < child index) across joints, IBMs, and skinning.
    topo_order = topological_joint_order(rig_spec.parent_indices)
    old_to_new_joint = np.empty(n_joints, dtype=np.int32)
    for new_j, old_j in enumerate(topo_order):
        old_to_new_joint[old_j] = new_j
    if topo_order != list(range(n_joints)):
        new_parents = tuple(
            int(old_to_new_joint[p]) if 0 <= int(p) < n_joints else -1
            for p in (rig_spec.parent_indices[old_j] for old_j in topo_order)
        )
        rig_spec = SkeletonRigSpec(
            convention=rig_spec.convention,
            joint_names=tuple(rig_spec.joint_names[old_j] for old_j in topo_order),
            parent_indices=new_parents,
            rest_local_positions=rig_spec.rest_local_positions[topo_order].copy(),
            rest_local_rotations_xyzw=rig_spec.rest_local_rotations_xyzw[topo_order].copy(),
            node_indices=tuple(rig_spec.node_indices[old_j] for old_j in topo_order),
            armature_scale=rig_spec.armature_scale,
            armature_rotation_xyzw=rig_spec.armature_rotation_xyzw,
            armature_scale_xyz=rig_spec.armature_scale_xyz,
            armature_det_sign=rig_spec.armature_det_sign,
        )
        ibms = ibms[topo_order].copy()

    # Compute exact glTF 2.0 spec bind-pose skinning matrices:
    # M_skin_bind[j] = M_joint_world_bind[j] @ IBM_raw[j]
    # Per glTF 2.0 §3.7.3.2, skinned mesh node transforms are ignored and vertices are
    # brought into world-space Y-up metres by summing w_k * M_skin_bind[j_k] * v_raw.
    skin_bind_mats = np.empty((n_joints, 4, 4), dtype=np.float64)
    for j_i, nid in enumerate(rig_spec.node_indices):
        m_joint_w = _node_world_mat4(int(nid))
        skin_bind_mats[j_i] = m_joint_w @ ibms[j_i].astype(np.float64)

    def _cofactor_3x3_batch(mats3: np.ndarray) -> np.ndarray:
        """Vectorized 3x3 cofactor matrices for shape ``(V, 3, 3)`` (exact M^{-T} * det(M))."""
        m = mats3
        c = np.empty_like(m)
        c[:, 0, 0] = m[:, 1, 1] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 1]
        c[:, 0, 1] = -(m[:, 1, 0] * m[:, 2, 2] - m[:, 1, 2] * m[:, 2, 0])
        c[:, 0, 2] = m[:, 1, 0] * m[:, 2, 1] - m[:, 1, 1] * m[:, 2, 0]
        c[:, 1, 0] = -(m[:, 0, 1] * m[:, 2, 2] - m[:, 0, 2] * m[:, 2, 1])
        c[:, 1, 1] = m[:, 0, 0] * m[:, 2, 2] - m[:, 0, 2] * m[:, 2, 0]
        c[:, 1, 2] = -(m[:, 0, 0] * m[:, 2, 1] - m[:, 0, 1] * m[:, 2, 0])
        c[:, 2, 0] = m[:, 0, 1] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 1]
        c[:, 2, 1] = -(m[:, 0, 0] * m[:, 1, 2] - m[:, 0, 2] * m[:, 1, 0])
        c[:, 2, 2] = m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]
        return c

    all_pos: list[np.ndarray] = []
    all_nrm: list[np.ndarray] = []
    all_uv: list[np.ndarray] = []
    all_ji: list[np.ndarray] = []
    all_jw: list[np.ndarray] = []
    all_tris: list[np.ndarray] = []
    v_offset = 0

    for mesh_obj in meshes:
        for prim in mesh_obj.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            if "POSITION" not in attrs:
                continue
            pos_raw = _read_accessor(doc, bin_data, int(attrs["POSITION"])).astype(np.float64)
            nv = int(pos_raw.shape[0])
            nrm_raw = (
                _read_accessor(doc, bin_data, int(attrs["NORMAL"])).astype(np.float64)
                if "NORMAL" in attrs
                else np.tile(np.array([[0.0, 1.0, 0.0]], dtype=np.float64), (nv, 1))
            )
            uv = (
                _read_accessor(doc, bin_data, int(attrs["TEXCOORD_0"])).astype(np.float32)
                if "TEXCOORD_0" in attrs
                else np.zeros((nv, 2), dtype=np.float32)
            )
            if "JOINTS_0" in attrs and "WEIGHTS_0" in attrs:
                ji_raw = _read_accessor(doc, bin_data, int(attrs["JOINTS_0"])).astype(np.int32)
                jw = _read_accessor(doc, bin_data, int(attrs["WEIGHTS_0"])).astype(np.float32)
                ji_clamped = np.clip(ji_raw, 0, max(0, n_joints - 1))
                ji = old_to_new_joint[ji_clamped] if n_joints > 0 else ji_clamped
            else:
                ji = np.zeros((nv, 4), dtype=np.int32)
                jw = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (nv, 1))
            # Normalize weights
            wsum = np.sum(jw, axis=1, keepdims=True)
            jw = np.where(
                wsum > 1e-6,
                jw / np.maximum(wsum, 1e-6),
                np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            )

            # Vectorized bind-pose LBS bringing raw vertices/normals into exact Y-up world metres
            mats_4 = skin_bind_mats[ji]  # (V, 4, 4, 4)
            blended_m = np.einsum("vk,vkij->vij", jw.astype(np.float64), mats_4)  # (V, 4, 4)
            lin3 = blended_m[:, :3, :3]
            pos = (np.einsum("vij,vj->vi", lin3, pos_raw) + blended_m[:, :3, 3]).astype(np.float32)

            # Reflection-safe inverse-transpose normal transform: normalize(sign(det(M)) * cof(M) @ n)
            dets = np.linalg.det(lin3)
            det_signs = np.where(dets < 0.0, -1.0, 1.0)
            cof3 = _cofactor_3x3_batch(lin3)
            nrm_mat = cof3 * det_signs[:, None, None]
            nrm_t = np.einsum("vij,vj->vi", nrm_mat, nrm_raw)
            n_len = np.linalg.norm(nrm_t, axis=-1, keepdims=True)
            nrm = np.where(
                n_len > 1e-8, nrm_t / np.maximum(n_len, 1e-8), np.array([[0.0, 1.0, 0.0]])
            ).astype(np.float32)

            if "indices" in prim:
                idx = (
                    _read_accessor(doc, bin_data, int(prim["indices"])).astype(np.int64).reshape(-1)
                )
            else:
                idx = np.arange(nv, dtype=np.int64)
            tri_cnt = len(idx) // 3
            if tri_cnt == 0:
                continue
            tris_local = idx[: tri_cnt * 3].reshape(tri_cnt, 3).copy()
            # Flip winding (i1 <-> i2) for triangles whose bind-pose skin transform reflects (det < 0)
            tri_det_mean = np.mean(dets[tris_local], axis=1)
            refl_mask = tri_det_mean < 0.0
            if np.any(refl_mask):
                tris_local[refl_mask] = tris_local[refl_mask][:, [0, 2, 1]]
            tris = tris_local + v_offset

            all_pos.append(pos)
            all_nrm.append(nrm)
            all_uv.append(uv)
            all_ji.append(ji)
            all_jw.append(jw)
            all_tris.append(tris)
            v_offset += nv

    if not all_pos:
        raise ContractValidationError(f"GLB '{p.name}' has no triangulated POSITION primitives.")

    base_rgb = (0.72, 0.72, 0.75)
    mats = doc.get("materials") or []
    if mats:
        pbr = mats[0].get("pbrMetallicRoughness") or {}
        bcf = pbr.get("baseColorFactor")
        if isinstance(bcf, list) and len(bcf) >= 3:
            base_rgb = (float(bcf[0]), float(bcf[1]), float(bcf[2]))

    return GlbSkinnedMeshData(
        mesh=MeshGeometry(
            vertices=np.concatenate(all_pos, axis=0),
            faces=np.concatenate(all_tris, axis=0).astype(np.int32),
            normals=np.concatenate(all_nrm, axis=0),
            uvs=np.concatenate(all_uv, axis=0),
        ),
        joint_indices=np.concatenate(all_ji, axis=0),
        joint_weights=np.concatenate(all_jw, axis=0),
        inverse_bind_matrices=ibms,
        rig_spec=rig_spec,
        base_color_rgb=base_rgb,
    )


__all__ = [
    "GlbSkinnedMeshData",
    "extract_glb_skinned_mesh",
    "inject_motion_into_glb",
]
