"""ComposableHuman 65-bone retargeting, GLB export, and single-authority GNM Head fusion.

Implements PR-HM05 (``SYN-RFC-0075`` / ``DESIGN_HY_MOTION_INTEGRATION.md §5``):
- Reuses :func:`retarget_motion_to_rig` and :func:`inject_motion_into_glb` (zero ``fbxsdkpy``,
  zero ``SMPL-NC`` ``.pkl``, zero ``dump_wooden`` committed to Git).
- Fuses 65-bone ``Humanoid65`` body animation with ``PR-GNM06`` 7-Primitive UDIM ``1001..1007``
  GNM Head + 52 ``ARKit`` ``weights`` timeline under single-authority neck/head SLERP
  (``w_body + w_gnm == 1.0``, GNM local ``neck``/``head`` locked to identity to prevent double
  rotation, lower-body Two-Bone IK 100% decoupled).
- Provides an isolated optional external ``dump_wooden`` binary template reader with strict
  bounds validation and ``Tencent-HY-Motion-1.0-Community`` non-commercial tagging.
"""

from __future__ import annotations

import json
import math
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError
from synapse.mocap.glb_anim_injector import (
    _append_accessor,
    _parse_glb_chunks,
    _write_glb_chunks,
    inject_motion_into_glb,
)
from synapse.mocap.motion_extract import forward_kinematics_positions
from synapse.mocap.retargeting import (
    RetargetConfig,
    build_humanoid65_rig_spec,
    extract_glb_skeleton_spec,
    normalize_bone_name,
    retarget_motion_to_rig,
)
from synapse.mocap.rig_spec import ARKIT52_BLENDSHAPE_NAMES, HUMANOID_SKELETON_SPEC
from synapse.mocap.types import MocapKinematics

_GNM_HEAD_EXPORTER: Callable[..., dict[str, Any]] | None = None


def register_gnm_head_exporter(exporter: Callable[..., dict[str, Any]]) -> None:
    """Register the Tier-2 GNM head GLB exporter callback (called by ``synapse.recon._human_glb_io``)."""
    global _GNM_HEAD_EXPORTER
    _GNM_HEAD_EXPORTER = exporter


HYMOTION_COMMUNITY_LICENSE_ID = "Tencent-HY-Motion-1.0-Community"


@dataclass(frozen=True)
class NeckHeadBlendConfig:
    """Single-authority neck/head SLERP blend weights between Body (65-bone) and GNM Head.

    By default ``gnm_neck_weight == 0.0`` and ``gnm_head_weight == 0.0``, meaning the body
    skeleton has 100% rotational authority over ``neck`` and ``head`` while the GNM Head drives
    only the 52 ARKit facial morph targets and ``left_eye`` / ``right_eye`` gaze joints.
    """

    gnm_neck_weight: float = 0.0
    gnm_head_weight: float = 0.0
    preserve_lower_body_ik: bool = True

    def __post_init__(self) -> None:
        for field_name, val in (
            ("gnm_neck_weight", self.gnm_neck_weight),
            ("gnm_head_weight", self.gnm_head_weight),
        ):
            if not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                raise ContractValidationError(
                    f"NeckHeadBlendConfig.{field_name} must be finite and in [0.0, 1.0], got {val}.",
                    agent_fix_hint="Set gnm_neck_weight and gnm_head_weight within [0.0, 1.0].",
                )

    @property
    def body_neck_weight(self) -> float:
        return 1.0 - float(self.gnm_neck_weight)

    @property
    def body_head_weight(self) -> float:
        return 1.0 - float(self.gnm_head_weight)


@dataclass(frozen=True)
class WoodenTemplateAsset:
    """External HY-Motion ``dump_wooden`` mannequin template (never committed to Git)."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) uint32
    source_dir: str
    license_id: str = HYMOTION_COMMUNITY_LICENSE_ID
    commercial_allowed: bool = False
    metadata: dict[str, Any] | None = None


def _normalize_quat_xyzw(q: np.ndarray) -> np.ndarray:
    arr = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    ident = np.zeros_like(arr)
    ident[..., 3] = 1.0
    return np.asarray(np.where(n > 1e-12, arr / np.maximum(n, 1e-12), ident), dtype=np.float64)


def quat_slerp_xyzw(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    """Shortest-arc SLERP between two XYZW unit quaternion arrays of shape ``(..., 4)``."""
    a = float(alpha)
    u0 = _normalize_quat_xyzw(q0)
    u1 = _normalize_quat_xyzw(q1)
    if a <= 0.0:
        return u0
    if a >= 1.0:
        return u1

    dot = np.sum(u0 * u1, axis=-1, keepdims=True)
    u1 = np.where(dot < 0.0, -u1, u1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)

    theta = np.arccos(dot)
    sin_theta = np.sin(theta)
    use_lerp = sin_theta < 1e-6

    w0 = np.where(use_lerp, 1.0 - a, np.sin((1.0 - a) * theta) / np.maximum(sin_theta, 1e-12))
    w1 = np.where(use_lerp, a, np.sin(a * theta) / np.maximum(sin_theta, 1e-12))
    return _normalize_quat_xyzw(w0 * u0 + w1 * u1)


def _find_joint_index(joint_names: list[str], candidates: tuple[str, ...]) -> int | None:
    norm_to_idx = {normalize_bone_name(n): i for i, n in enumerate(joint_names)}
    for cand in candidates:
        if cand in norm_to_idx:
            return norm_to_idx[cand]
    return None


def _validate_quat_sequence(
    arr: np.ndarray,
    t_count: int,
    name: str,
) -> np.ndarray:
    q = np.asarray(arr, dtype=np.float64)
    if q.shape != (t_count, 4):
        raise ContractValidationError(
            f"{name} must have shape ({t_count}, 4), got {q.shape}.",
            agent_fix_hint=f"Pass {name} as XYZW quaternions aligned to body_kinematics.frame_count.",
        )
    if not bool(np.all(np.isfinite(q))):
        raise ContractValidationError(
            f"{name} contains non-finite values.",
            agent_fix_hint=f"Sanitize NaN/Inf entries in {name} before fusion.",
        )
    return _normalize_quat_xyzw(q)


def blend_neck_head_kinematics(
    body_kinematics: MocapKinematics,
    *,
    gnm_neck_rotations_xyzw: np.ndarray | None = None,
    gnm_head_rotations_xyzw: np.ndarray | None = None,
    blend_config: NeckHeadBlendConfig | None = None,
) -> MocapKinematics:
    """Apply single-authority SLERP on ``neck`` and ``head`` joints without altering lower-body IK.

    Guarantees ``w_body + w_gnm == 1.0`` and bit-exact preservation of pelvis and lower-body
    rotations and world positions.
    """
    cfg = blend_config or NeckHeadBlendConfig()
    if body_kinematics.joint_rotations_xyzw is None:
        raise ContractValidationError(
            "body_kinematics.joint_rotations_xyzw is required for neck/head fusion.",
            agent_fix_hint="Decode or retarget motion with joint_rotations_xyzw populated.",
        )

    rots = np.asarray(body_kinematics.joint_rotations_xyzw, dtype=np.float64).copy()
    t_count = int(rots.shape[0])
    neck_idx = _find_joint_index(body_kinematics.joint_names, ("neck", "neck01"))
    head_idx = _find_joint_index(body_kinematics.joint_names, ("head",))

    if gnm_neck_rotations_xyzw is not None and neck_idx is not None:
        gnm_neck = _validate_quat_sequence(
            gnm_neck_rotations_xyzw, t_count, "gnm_neck_rotations_xyzw"
        )
        rots[:, neck_idx, :] = quat_slerp_xyzw(rots[:, neck_idx, :], gnm_neck, cfg.gnm_neck_weight)

    if gnm_head_rotations_xyzw is not None and head_idx is not None:
        gnm_head = _validate_quat_sequence(
            gnm_head_rotations_xyzw, t_count, "gnm_head_rotations_xyzw"
        )
        rots[:, head_idx, :] = quat_slerp_xyzw(rots[:, head_idx, :], gnm_head, cfg.gnm_head_weight)

    rots_f32 = rots.astype(np.float32)
    root_t = (
        np.asarray(body_kinematics.root_translations, dtype=np.float32).copy()
        if body_kinematics.root_translations is not None
        else np.asarray(body_kinematics.joint_positions[:, 0, :], dtype=np.float32).copy()
    )

    if body_kinematics.rest_local_positions is not None and len(
        body_kinematics.parent_indices
    ) == len(body_kinematics.joint_names):
        joint_pos = forward_kinematics_positions(
            root_t,
            rots_f32,
            list(body_kinematics.parent_indices),
            np.asarray(body_kinematics.rest_local_positions, dtype=np.float32),
        )
    else:
        joint_pos = np.asarray(body_kinematics.joint_positions, dtype=np.float32).copy()

    return MocapKinematics(
        frame_count=t_count,
        joint_names=list(body_kinematics.joint_names),
        joint_positions=joint_pos,
        foot_contacts=np.asarray(body_kinematics.foot_contacts, dtype=np.float32).copy(),
        joint_rotations_xyzw=rots_f32,
        root_translations=root_t,
        parent_indices=list(body_kinematics.parent_indices),
        rest_local_positions=(
            np.asarray(body_kinematics.rest_local_positions, dtype=np.float32).copy()
            if body_kinematics.rest_local_positions is not None
            else None
        ),
        fps=float(body_kinematics.fps),
        skeleton_convention=body_kinematics.skeleton_convention,
        smpl_betas=(
            body_kinematics.smpl_betas.copy() if body_kinematics.smpl_betas is not None else None
        ),
        provenance=body_kinematics.provenance,
        license_id=body_kinematics.license_id,
    )


def _build_procedural_humanoid65_glb(
    out_path: Path,
    *,
    include_arkit52_morphs: bool = False,
) -> Path:
    """Build a pure-stdlib binary glTF 2.0 rigged 65-bone ``Humanoid65`` character ``.glb``.

    Avoids requiring native ``aether_geo`` or ``fbxsdkpy`` so body animation and GNM head
    fusion run deterministically across CPU/Colab/headless environments.
    """
    n_joints = len(HUMANOID_SKELETON_SPEC)
    joint_names = [name for name, _, _ in HUMANOID_SKELETON_SPEC]
    parent_indices = [int(p) for _, p, _ in HUMANOID_SKELETON_SPEC]
    local_pos = np.asarray([pos for _, _, pos in HUMANOID_SKELETON_SPEC], dtype=np.float32)

    # Compute bind-pose world joint positions
    world_pos = np.zeros((n_joints, 3), dtype=np.float32)
    for j in range(n_joints):
        p = parent_indices[j]
        world_pos[j] = local_pos[j] if p < 0 else world_pos[p] + local_pos[j]

    # Build lightweight skinned octahedral proxies around each joint so every bone is
    # genuinely skinned with valid unit normals, UVs, and normalized JOINTS_0 / WEIGHTS_0.
    oct_offsets = np.array(
        [
            [0.0, 0.035, 0.0],
            [0.035, 0.0, 0.0],
            [0.0, 0.0, 0.035],
            [-0.035, 0.0, 0.0],
            [0.0, 0.0, -0.035],
            [0.0, -0.035, 0.0],
        ],
        dtype=np.float32,
    )
    oct_tris = np.array(
        [
            [0, 1, 2],
            [0, 2, 3],
            [0, 3, 4],
            [0, 4, 1],
            [5, 2, 1],
            [5, 3, 2],
            [5, 4, 3],
            [5, 1, 4],
        ],
        dtype=np.uint32,
    )
    oct_uvs = np.array(
        [
            [0.5, 1.0],
            [0.25, 0.5],
            [0.5, 0.5],
            [0.75, 0.5],
            [1.0, 0.5],
            [0.5, 0.0],
        ],
        dtype=np.float32,
    )

    verts_list: list[np.ndarray] = []
    norms_list: list[np.ndarray] = []
    uvs_list: list[np.ndarray] = []
    jnt_list: list[np.ndarray] = []
    wgt_list: list[np.ndarray] = []
    tris_list: list[np.ndarray] = []

    oct_norms = oct_offsets / np.linalg.norm(oct_offsets, axis=-1, keepdims=True)
    for j in range(n_joints):
        v_base = j * 6
        verts_list.append(world_pos[j][None, :] + oct_offsets)
        norms_list.append(oct_norms)
        uvs_list.append(oct_uvs)
        j_arr = np.zeros((6, 4), dtype=np.uint16)
        j_arr[:, 0] = j
        w_arr = np.zeros((6, 4), dtype=np.float32)
        w_arr[:, 0] = 1.0
        jnt_list.append(j_arr)
        wgt_list.append(w_arr)
        tris_list.append(oct_tris + v_base)

    positions = np.concatenate(verts_list, axis=0).astype(np.float32)
    normals = np.concatenate(norms_list, axis=0).astype(np.float32)
    uvs = np.concatenate(uvs_list, axis=0).astype(np.float32)
    joints4 = np.concatenate(jnt_list, axis=0).astype(np.uint16)
    weights4 = np.concatenate(wgt_list, axis=0).astype(np.float32)
    indices = np.concatenate(tris_list, axis=0).reshape(-1).astype(np.uint32)

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "dervgen-synapse-hymotion-fusion"},
        "scene": 0,
        "scenes": [{"nodes": [0, 1]}],
        "nodes": [],
        "meshes": [],
        "skins": [],
        "materials": [
            {
                "name": "body_skin",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.76, 0.64, 0.58, 1.0],
                    "metallicFactor": 0.0,
                    "roughnessFactor": 0.55,
                },
            }
        ],
        "accessors": [],
        "bufferViews": [],
        "buffers": [{"byteLength": 0}],
    }
    bin_data = bytearray()

    def _push_typed(
        arr: np.ndarray,
        *,
        component_type: int,
        acc_type: str,
        target: int | None = None,
        include_minmax: bool = False,
    ) -> int:
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        raw = np.ascontiguousarray(arr).tobytes()
        bv_idx = len(doc["bufferViews"])
        bv: dict[str, Any] = {
            "buffer": 0,
            "byteOffset": len(bin_data),
            "byteLength": len(raw),
        }
        if target is not None:
            bv["target"] = target
        doc["bufferViews"].append(bv)
        bin_data.extend(raw)
        while len(bin_data) % 4 != 0:
            bin_data.append(0)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": component_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if include_minmax and arr.size > 0:
            if arr.ndim == 1:
                acc["min"] = [float(np.min(arr))]
                acc["max"] = [float(np.max(arr))]
            else:
                acc["min"] = [float(x) for x in np.min(arr, axis=0).tolist()]
                acc["max"] = [float(x) for x in np.max(arr, axis=0).tolist()]
        acc_idx = len(doc["accessors"])
        doc["accessors"].append(acc)
        return acc_idx

    pos_acc = _push_typed(
        positions, component_type=5126, acc_type="VEC3", target=34962, include_minmax=True
    )
    nrm_acc = _push_typed(normals, component_type=5126, acc_type="VEC3", target=34962)
    uv_acc = _push_typed(uvs, component_type=5126, acc_type="VEC2", target=34962)
    jnt_acc = _push_typed(joints4, component_type=5123, acc_type="VEC4", target=34962)
    wgt_acc = _push_typed(weights4, component_type=5126, acc_type="VEC4", target=34962)
    idx_acc = _push_typed(
        indices, component_type=5125, acc_type="SCALAR", target=34963, include_minmax=True
    )

    prim: dict[str, Any] = {
        "attributes": {
            "POSITION": pos_acc,
            "NORMAL": nrm_acc,
            "TEXCOORD_0": uv_acc,
            "JOINTS_0": jnt_acc,
            "WEIGHTS_0": wgt_acc,
        },
        "indices": idx_acc,
        "material": 0,
    }
    mesh_obj: dict[str, Any] = {"name": "composable_human_body", "primitives": [prim]}
    if include_arkit52_morphs:
        zeros = np.zeros_like(positions, dtype=np.float32)
        targets = []
        for _ in ARKIT52_BLENDSHAPE_NAMES:
            t_acc = _push_typed(
                zeros, component_type=5126, acc_type="VEC3", target=34962, include_minmax=True
            )
            targets.append({"POSITION": t_acc})
        prim["targets"] = targets
        mesh_obj["weights"] = [0.0] * len(ARKIT52_BLENDSHAPE_NAMES)
        mesh_obj["extras"] = {"targetNames": list(ARKIT52_BLENDSHAPE_NAMES)}
    doc["meshes"].append(mesh_obj)

    # Node 0 = skinned body mesh; Nodes 1..65 = 65 humanoid skeleton joints
    nodes: list[dict[str, Any]] = [{"name": "composable_human_body", "mesh": 0, "skin": 0}]
    children_map: dict[int, list[int]] = {j: [] for j in range(n_joints)}
    for j in range(1, n_joints):
        p = parent_indices[j]
        if 0 <= p < n_joints:
            children_map[p].append(j)

    ibms = np.zeros((n_joints, 16), dtype=np.float32)
    joint_node_indices: list[int] = []
    for j in range(n_joints):
        node_id = len(nodes)
        joint_node_indices.append(node_id)
        nd: dict[str, Any] = {
            "name": joint_names[j],
            "translation": [
                float(local_pos[j, 0]),
                float(local_pos[j, 1]),
                float(local_pos[j, 2]),
            ],
            "rotation": [0.0, 0.0, 0.0, 1.0],
        }
        if children_map[j]:
            nd["children"] = [1 + c for c in children_map[j]]
        nodes.append(nd)
        ibm = np.eye(4, dtype=np.float32)
        ibm[:3, 3] = -world_pos[j]
        ibms[j] = ibm.T.reshape(16)

    doc["nodes"] = nodes
    ibm_acc = _push_typed(ibms, component_type=5126, acc_type="MAT4")
    doc["skins"].append(
        {
            "name": "humanoid65_skin",
            "joints": joint_node_indices,
            "skeleton": joint_node_indices[0],
            "inverseBindMatrices": ibm_acc,
        }
    )
    return _write_glb_chunks(out_path, doc, bin_data)


def _ensure_retargeted_to_rig(
    kinematics: MocapKinematics,
    target_rig_path: Path | None,
    retarget_config: RetargetConfig | None,
    *,
    retarget_backend: Literal["fulgur", "python_oracle"] = "fulgur",
) -> tuple[MocapKinematics, dict[str, Any]]:
    """Retarget *kinematics* onto target GLB rig or canonical ``Humanoid65`` rig."""
    target_rig = (
        extract_glb_skeleton_spec(target_rig_path)
        if target_rig_path is not None
        else build_humanoid65_rig_spec()
    )
    if (
        len(kinematics.joint_names) == len(target_rig.joint_names)
        and list(kinematics.joint_names) == list(target_rig.joint_names)
        and kinematics.joint_rotations_xyzw is not None
    ):
        return kinematics, {
            "mapped_joint_count": len(target_rig.joint_names),
            "target_joint_count": len(target_rig.joint_names),
            "leg_scale_ratio": 1.0,
            "max_bone_length_drift_m": 0.0,
            "clamped_foot_slip_cm_s": float(kinematics.clamped_foot_slip_cm_s),
        }

    res = retarget_motion_to_rig(
        kinematics,
        target_rig,
        config=retarget_config,
        backend=retarget_backend,
    )
    # Preserve provenance & license_id across retargeting
    retargeted = res.kinematics
    retargeted.provenance = kinematics.provenance
    retargeted.license_id = kinematics.license_id
    return retargeted, dict(res.telemetry)


def export_hymotion_composable_glb(
    kinematics: MocapKinematics,
    output_glb_path: str | Path,
    *,
    source_glb_path: str | Path | None = None,
    retarget_config: RetargetConfig | None = None,
    retarget_backend: Literal["fulgur", "python_oracle"] = "fulgur",
    morph_weights: np.ndarray | None = None,
    morph_target_node_name: str | None = None,
    clip_name: str = "hymotion_clip",
) -> dict[str, Any]:
    """Retarget ``MocapKinematics`` (e.g. HY-Motion SMPL22) and export an animated ``.glb``.

    Zero ``fbxsdkpy``, zero ``SMPL-NC`` ``.pkl``, zero ``dump_wooden`` required.
    """
    out_path = Path(output_glb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="synapse_hm_glb_") as tmp_dir:
        if source_glb_path is not None:
            base_glb = Path(source_glb_path)
        else:
            base_glb = _build_procedural_humanoid65_glb(
                Path(tmp_dir) / "humanoid65_base.glb",
                include_arkit52_morphs=morph_weights is not None,
            )

        retargeted, retarget_telemetry = _ensure_retargeted_to_rig(
            kinematics,
            base_glb if source_glb_path is not None else None,
            retarget_config,
            retarget_backend=retarget_backend,
        )
        inj = inject_motion_into_glb(
            base_glb,
            retargeted,
            out_path,
            clip_name=clip_name,
            replace_animations=True,
            morph_weights=morph_weights,
            morph_target_node_name=morph_target_node_name,
        )

    inj["retarget_telemetry"] = retarget_telemetry
    inj["provenance"] = retargeted.provenance
    inj["license_id"] = retargeted.license_id
    return inj


def _merge_gnm_glb_into_body_doc(
    body_doc: dict[str, Any],
    body_bin: bytearray,
    gnm_doc: dict[str, Any],
    gnm_bin: bytearray,
    *,
    head_joint_node_idx: int,
) -> dict[str, Any]:
    """Merge a ``PR-GNM06`` 7-UDIM GNM Head GLB under ``head_joint_node_idx`` of *body_doc*.

    Locks GNM local ``neck`` and ``head`` joints to identity rotation so there is strictly
    zero double rotation with the parent ``Humanoid65`` skeleton.
    """
    while len(body_bin) % 4 != 0:
        body_bin.append(0)
    bin_base_offset = len(body_bin)
    body_bin.extend(gnm_bin)
    while len(body_bin) % 4 != 0:
        body_bin.append(0)

    bv_offset = len(body_doc.setdefault("bufferViews", []))
    acc_offset = len(body_doc.setdefault("accessors", []))
    mat_offset = len(body_doc.setdefault("materials", []))
    mesh_offset = len(body_doc.setdefault("meshes", []))
    node_offset = len(body_doc.setdefault("nodes", []))
    skin_offset = len(body_doc.setdefault("skins", []))
    img_offset = len(body_doc.setdefault("images", []))
    tex_offset = len(body_doc.setdefault("textures", []))

    for bv in gnm_doc.get("bufferViews") or []:
        bv_copy = dict(bv)
        bv_copy["buffer"] = 0
        bv_copy["byteOffset"] = int(bv_copy.get("byteOffset", 0)) + bin_base_offset
        body_doc["bufferViews"].append(bv_copy)

    for acc in gnm_doc.get("accessors") or []:
        acc_copy = dict(acc)
        if "bufferView" in acc_copy:
            acc_copy["bufferView"] = int(acc_copy["bufferView"]) + bv_offset
        body_doc["accessors"].append(acc_copy)

    for img in gnm_doc.get("images") or []:
        img_copy = dict(img)
        if "bufferView" in img_copy:
            img_copy["bufferView"] = int(img_copy["bufferView"]) + bv_offset
        body_doc["images"].append(img_copy)

    for tex in gnm_doc.get("textures") or []:
        tex_copy = dict(tex)
        if "source" in tex_copy:
            tex_copy["source"] = int(tex_copy["source"]) + img_offset
        body_doc["textures"].append(tex_copy)

    for mat in gnm_doc.get("materials") or []:
        mat_copy = json.loads(json.dumps(mat))
        pbr = mat_copy.get("pbrMetallicRoughness") or {}
        if "baseColorTexture" in pbr and isinstance(pbr["baseColorTexture"], dict):
            pbr["baseColorTexture"]["index"] = int(pbr["baseColorTexture"]["index"]) + tex_offset
        body_doc["materials"].append(mat_copy)

    for mesh in gnm_doc.get("meshes") or []:
        mesh_copy = json.loads(json.dumps(mesh))
        for prim in mesh_copy.get("primitives") or []:
            attrs = prim.get("attributes") or {}
            for k, v in list(attrs.items()):
                attrs[k] = int(v) + acc_offset
            if "indices" in prim:
                prim["indices"] = int(prim["indices"]) + acc_offset
            if "material" in prim:
                prim["material"] = int(prim["material"]) + mat_offset
            for tgt in prim.get("targets") or []:
                for tk, tv in list(tgt.items()):
                    tgt[tk] = int(tv) + acc_offset
        body_doc["meshes"].append(mesh_copy)

    gnm_mesh_node_idx: int | None = None
    gnm_joint_nodes: dict[str, int] = {}
    for local_i, nd in enumerate(gnm_doc.get("nodes") or []):
        nd_copy = json.loads(json.dumps(nd))
        new_id = node_offset + local_i
        if "mesh" in nd_copy:
            nd_copy["mesh"] = int(nd_copy["mesh"]) + mesh_offset
            gnm_mesh_node_idx = new_id
        if "skin" in nd_copy:
            nd_copy["skin"] = int(nd_copy["skin"]) + skin_offset
        if "children" in nd_copy:
            nd_copy["children"] = [int(c) + node_offset for c in nd_copy["children"]]
        nd_name = str(nd_copy.get("name", ""))
        if nd_name in {"neck", "head", "left_eye", "right_eye"}:
            # Prefix GNM internal joint names to avoid clashing with Humanoid65 joints
            # and lock GNM local neck/head rotation strictly to identity (zero double-rotation).
            nd_copy["name"] = f"gnm_{nd_name}"
            nd_copy["rotation"] = [0.0, 0.0, 0.0, 1.0]
            gnm_joint_nodes[nd_name] = new_id
        body_doc["nodes"].append(nd_copy)

    for skin in gnm_doc.get("skins") or []:
        skin_copy = dict(skin)
        skin_copy["joints"] = [int(j) + node_offset for j in skin_copy.get("joints") or []]
        if "skeleton" in skin_copy:
            skin_copy["skeleton"] = int(skin_copy["skeleton"]) + node_offset
        if "inverseBindMatrices" in skin_copy:
            skin_copy["inverseBindMatrices"] = int(skin_copy["inverseBindMatrices"]) + acc_offset
        body_doc["skins"].append(skin_copy)

    # Attach GNM root scene nodes as children of Humanoid65 head joint node
    gnm_root_ids = [
        int(nid) + node_offset for nid in (gnm_doc.get("scenes") or [{}])[0].get("nodes") or []
    ]
    head_node = body_doc["nodes"][head_joint_node_idx]
    existing_children = list(head_node.get("children") or [])
    for rid in gnm_root_ids:
        if rid not in existing_children:
            existing_children.append(rid)
    head_node["children"] = existing_children

    if not body_doc.get("images"):
        body_doc.pop("images", None)
    if not body_doc.get("textures"):
        body_doc.pop("textures", None)

    return {
        "gnm_mesh_node_idx": gnm_mesh_node_idx,
        "gnm_joint_nodes": gnm_joint_nodes,
        "gnm_root_node_ids": gnm_root_ids,
    }


def export_body_with_gnm_head_glb(
    body_kinematics: MocapKinematics,
    gnm_model: Any,
    output_glb_path: str | Path,
    *,
    body_glb_path: str | Path | None = None,
    arkit52_weights: np.ndarray | None = None,
    gnm_neck_rotations_xyzw: np.ndarray | None = None,
    gnm_head_rotations_xyzw: np.ndarray | None = None,
    eye_rotations_xyzw: tuple[np.ndarray, np.ndarray] | None = None,
    blend_config: NeckHeadBlendConfig | None = None,
    retarget_config: RetargetConfig | None = None,
    retarget_backend: Literal["fulgur", "python_oracle"] = "fulgur",
    identity_coeffs: np.ndarray | None = None,
    pbr_pack: Any = None,
    clip_name: str = "hymotion_gnm_fused",
    head_exporter: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fuse 65-bone ``ComposableHuman`` body animation with 7-UDIM ``GNM Head`` + ``ARKit52`` weights.

    Guarantees:
    - Single-authority neck/head SLERP (``w_body + w_gnm == 1.0``).
    - GNM local ``neck``/``head`` nodes locked to identity (no double rotation).
    - Lower-body IK joints (pelvis/hips/knees/ankles/feet) 100% decoupled (diff ``<= 1e-6 m``).
    - Preserves all 7 GNM UDIM primitives (``1001..1007``) and 52 ``ARKit`` morph target ``weights``.
    """
    cfg = blend_config or NeckHeadBlendConfig()
    out_path = Path(output_glb_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="synapse_hm_gnm_fuse_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        base_body_glb = (
            Path(body_glb_path)
            if body_glb_path is not None
            else _build_procedural_humanoid65_glb(tmp_root / "body65.glb")
        )

        # 1. Retarget body motion onto Humanoid65 (or provided body GLB rig)
        retargeted_body, retarget_telemetry = _ensure_retargeted_to_rig(
            body_kinematics,
            base_body_glb if body_glb_path is not None else None,
            retarget_config,
            retarget_backend=retarget_backend,
        )
        # 2. Single-authority neck/head SLERP fusion (lower-body bit-exact preserved)
        fused_body = blend_neck_head_kinematics(
            retargeted_body,
            gnm_neck_rotations_xyzw=gnm_neck_rotations_xyzw,
            gnm_head_rotations_xyzw=gnm_head_rotations_xyzw,
            blend_config=cfg,
        )

        # Measure lower-body position invariance strictly before/after fusion
        lower_tokens = ("pelvis", "hips", "thigh", "hip", "shin", "knee", "ankle", "foot", "toe")
        lower_idxs = [
            i
            for i, name in enumerate(fused_body.joint_names)
            if any(tok in normalize_bone_name(name) for tok in lower_tokens)
        ]
        lower_diff_m = (
            float(
                np.max(
                    np.abs(
                        fused_body.joint_positions[:, lower_idxs, :]
                        - retargeted_body.joint_positions[:, lower_idxs, :]
                    )
                )
            )
            if lower_idxs
            else 0.0
        )

        # 3. Export PR-GNM06 7-UDIM Head GLB with 52 ARKit morph targets
        gnm_glb_path = tmp_root / "gnm_head.glb"
        exporter = head_exporter or _GNM_HEAD_EXPORTER
        if exporter is None:
            raise BackendUnavailableError(
                "GNM head GLB exporter is not registered.",
                agent_fix_hint=(
                    "Import synapse.recon._human_glb_io (or synapse.recon) to register "
                    "export_gnm_head_glb, or pass head_exporter=... explicitly."
                ),
            )
        gnm_info = exporter(
            gnm_model,
            gnm_glb_path,
            identity_coeffs=identity_coeffs,
            pbr_pack=pbr_pack,
            include_arkit52_morphs=True,
        )

        # 4. Merge GNM Head into Body GLB under Humanoid65 head joint node
        body_doc, body_bin = _parse_glb_chunks(base_body_glb)
        gnm_doc, gnm_bin = _parse_glb_chunks(gnm_glb_path)

        body_rig = extract_glb_skeleton_spec(base_body_glb)
        head_j_idx = _find_joint_index(list(body_rig.joint_names), ("head",))
        if head_j_idx is None:
            raise ContractValidationError(
                "Target body GLB skeleton has no 'head' joint to mount GNM Head.",
                agent_fix_hint="Use a Humanoid65 or Mixamo character rig containing a 'head' bone.",
            )
        head_node_idx = int(body_rig.node_indices[head_j_idx])

        merge_info = _merge_gnm_glb_into_body_doc(
            body_doc,
            body_bin,
            gnm_doc,
            gnm_bin,
            head_joint_node_idx=head_node_idx,
        )

        asset_extras = body_doc.setdefault("asset", {}).setdefault("extras", {})
        if isinstance(asset_extras, dict):
            asset_extras["fusion_mode"] = "single_authority_neck_head"
            asset_extras["gnm_neck_weight"] = float(cfg.gnm_neck_weight)
            asset_extras["gnm_head_weight"] = float(cfg.gnm_head_weight)
            asset_extras["gnm_udim_tiles"] = list(gnm_info["udim_tiles"])

        merged_base_glb = tmp_root / "merged_base.glb"
        _write_glb_chunks(merged_base_glb, body_doc, body_bin)

        # 5. Inject 65-bone body animation + 52 ARKit weights channel via inject_motion_into_glb
        t_count = int(fused_body.frame_count)
        mw = (
            np.asarray(arkit52_weights, dtype=np.float32)
            if arkit52_weights is not None
            else np.zeros((t_count, len(ARKIT52_BLENDSHAPE_NAMES)), dtype=np.float32)
        )
        inj = inject_motion_into_glb(
            merged_base_glb,
            fused_body,
            out_path,
            clip_name=clip_name,
            replace_animations=True,
            morph_weights=mw,
            morph_target_node_name="gnm_head_mesh",
        )

        # 6. Optionally append GNM left_eye / right_eye rotation channels (never neck/head!)
        animated_eyes = 0
        if eye_rotations_xyzw is not None:
            left_eye_q = _validate_quat_sequence(eye_rotations_xyzw[0], t_count, "left_eye_q")
            right_eye_q = _validate_quat_sequence(eye_rotations_xyzw[1], t_count, "right_eye_q")
            final_doc, final_bin = _parse_glb_chunks(out_path)
            anim0 = final_doc["animations"][0]
            time_acc_idx = int(anim0["samplers"][0]["input"])
            gnm_joint_nodes = merge_info["gnm_joint_nodes"]
            for eye_key, eye_q in (("left_eye", left_eye_q), ("right_eye", right_eye_q)):
                if eye_key in gnm_joint_nodes:
                    rot_acc = _append_accessor(
                        final_doc,
                        final_bin,
                        eye_q.astype(np.float32),
                        acc_type="VEC4",
                    )
                    s_idx = len(anim0["samplers"])
                    anim0["samplers"].append(
                        {"input": time_acc_idx, "interpolation": "LINEAR", "output": rot_acc}
                    )
                    anim0["channels"].append(
                        {
                            "sampler": s_idx,
                            "target": {"node": int(gnm_joint_nodes[eye_key]), "path": "rotation"},
                        }
                    )
                    animated_eyes += 1
            _write_glb_chunks(out_path, final_doc, final_bin)

    return {
        "output_glb": str(out_path),
        "clip_name": clip_name,
        "frame_count": t_count,
        "fps": float(fused_body.fps),
        "body_joint_count": int(inj["animated_joint_count"]),
        "gnm_primitive_count": int(gnm_info["primitive_count"]),
        "gnm_udim_tiles": list(gnm_info["udim_tiles"]),
        "arkit52_target_count": int(inj["morph_weight_channel_targets"]),
        "animated_eye_joints": animated_eyes,
        "gnm_neck_weight": float(cfg.gnm_neck_weight),
        "gnm_head_weight": float(cfg.gnm_head_weight),
        "lower_body_max_pos_diff_m": round(lower_diff_m, 9),
        "max_bone_length_drift_mm": round(
            float(retarget_telemetry.get("max_bone_length_drift_m", 0.0)) * 1000.0, 5
        ),
        "clamped_foot_slip_cm_s": float(fused_body.clamped_foot_slip_cm_s),
        "provenance": fused_body.provenance,
        "license_id": fused_body.license_id,
    }


def load_external_wooden_template(dir_path: str | Path) -> WoodenTemplateAsset:
    """Safely load an external HY-Motion ``dump_wooden`` mannequin template (zero pickle).

    Never bundles ``dump_wooden`` binaries in Git (``NEG-HM04``). Validates byte alignment,
    finiteness, and triangle index bounds, and unconditionally tags the returned asset as
    ``Tencent-HY-Motion-1.0-Community`` / ``commercial_allowed=False``.
    """
    root = Path(dir_path)
    if not root.is_dir():
        raise AssetNotFoundError(
            f"External dump_wooden directory not found: {root}",
            agent_fix_hint="Stage external dump_wooden assets outside Git and pass the directory path.",
        )

    npz_file = root / "wooden_template.npz"
    verts_bin = root / "vertices.bin"
    faces_bin = root / "faces.bin"
    meta_file = root / "meta.json"
    meta: dict[str, Any] | None = None
    if meta_file.is_file():
        try:
            loaded_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(loaded_meta, dict):
                meta = loaded_meta
        except Exception as exc:
            raise ContractValidationError(
                f"Malformed meta.json in external dump_wooden directory: {exc}",
                agent_fix_hint="Fix or regenerate meta.json as valid UTF-8 JSON.",
            ) from exc

    if npz_file.is_file():
        try:
            with np.load(npz_file, allow_pickle=False) as data:
                if "vertices" not in data or "faces" not in data:
                    raise ContractValidationError(
                        "wooden_template.npz must contain 'vertices' and 'faces' arrays.",
                        agent_fix_hint="Provide float32 (V,3) vertices and uint32 (F,3) faces.",
                    )
                verts = np.asarray(data["vertices"], dtype=np.float32)
                faces_raw = np.asarray(data["faces"])
        except ContractValidationError:
            raise
        except Exception as exc:
            raise ContractValidationError(
                f"Failed to load wooden_template.npz safely (allow_pickle=False): {exc}",
                agent_fix_hint="Re-export wooden_template.npz using numeric NumPy arrays only.",
            ) from exc
    elif verts_bin.is_file() and faces_bin.is_file():
        v_raw = verts_bin.read_bytes()
        f_raw = faces_bin.read_bytes()
        if len(v_raw) == 0 or len(v_raw) % 12 != 0:
            raise ContractValidationError(
                f"Corrupted vertices.bin byte length ({len(v_raw)}); must be non-zero multiple of 12.",
                agent_fix_hint="Verify external dump_wooden vertices.bin integrity.",
            )
        if len(f_raw) == 0 or len(f_raw) % 12 != 0:
            raise ContractValidationError(
                f"Corrupted faces.bin byte length ({len(f_raw)}); must be non-zero multiple of 12.",
                agent_fix_hint="Verify external dump_wooden faces.bin integrity.",
            )
        verts = np.frombuffer(v_raw, dtype="<f4").reshape(-1, 3).copy()
        faces_raw = np.frombuffer(f_raw, dtype="<i4").reshape(-1, 3).copy()
    else:
        raise AssetNotFoundError(
            f"No wooden_template.npz or (vertices.bin, faces.bin) found in {root}",
            agent_fix_hint="Populate external dump_wooden directory before loading.",
        )

    if verts.ndim != 2 or verts.shape[1] != 3 or verts.shape[0] < 3:
        raise ContractValidationError(
            f"Invalid wooden template vertices shape {verts.shape}; expected (V>=3, 3).",
            agent_fix_hint="Check dump_wooden vertex buffer layout.",
        )
    if not bool(np.all(np.isfinite(verts))):
        raise ContractValidationError(
            "External dump_wooden template contains NaN/Inf vertex coordinates.",
            agent_fix_hint="Validate dump_wooden export for non-finite vertices.",
        )
    if faces_raw.ndim != 2 or faces_raw.shape[1] != 3 or faces_raw.shape[0] < 1:
        raise ContractValidationError(
            f"Invalid wooden template faces shape {faces_raw.shape}; expected (F>=1, 3).",
            agent_fix_hint="Check dump_wooden triangle index buffer layout.",
        )
    if int(np.min(faces_raw)) < 0 or int(np.max(faces_raw)) >= int(verts.shape[0]):
        raise ContractValidationError(
            f"Out-of-bounds triangle index in dump_wooden faces (vertex_count={verts.shape[0]}).",
            agent_fix_hint="Ensure all triangle indices satisfy 0 <= idx < num_vertices.",
        )

    return WoodenTemplateAsset(
        vertices=verts,
        faces=faces_raw.astype(np.uint32),
        source_dir=str(root),
        license_id=HYMOTION_COMMUNITY_LICENSE_ID,
        commercial_allowed=False,
        metadata=meta,
    )


__all__ = [
    "HYMOTION_COMMUNITY_LICENSE_ID",
    "NeckHeadBlendConfig",
    "WoodenTemplateAsset",
    "blend_neck_head_kinematics",
    "export_body_with_gnm_head_glb",
    "export_hymotion_composable_glb",
    "load_external_wooden_template",
    "quat_slerp_xyzw",
]
