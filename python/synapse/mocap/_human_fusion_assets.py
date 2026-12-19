"""Procedural Humanoid65 GLB builder and external ``dump_wooden`` template loader."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.mocap.glb_anim_injector import _write_glb_chunks
from synapse.mocap.rig_spec import ARKIT52_BLENDSHAPE_NAMES, HUMANOID_SKELETON_SPEC

HYMOTION_COMMUNITY_LICENSE_ID = "Tencent-HY-Motion-1.0-Community"


@dataclass(frozen=True)
class WoodenTemplateAsset:
    """External HY-Motion ``dump_wooden`` mannequin template (never committed to Git)."""

    vertices: np.ndarray  # (V, 3) float32
    faces: np.ndarray  # (F, 3) uint32
    source_dir: str
    license_id: str = HYMOTION_COMMUNITY_LICENSE_ID
    commercial_allowed: bool = False
    metadata: dict[str, Any] | None = None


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
