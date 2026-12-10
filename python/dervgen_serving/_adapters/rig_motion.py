"""Service adapters for RFC 0060 / RFC 0093 / RFC 0094 model inference services."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
from typing import Any

import numpy as np
from synapse.recon.geometry.fauna_priors import (
    canonicalize_fauna_archetype,
    resolve_fauna_open_surface_policy,
    resolve_fauna_topology_guide,
)

from dervgen_serving._adapters.base import (
    AdapterMetadata,
    BaseServingAdapter,
    ServiceWeightsUnavailableError,
    _decode_frames_input,
    _frames_to_nchw_tensor,
)
from dervgen_serving.schemas import (
    ARKIT52_NAMES,
    decode_ndarray,
    encode_ndarray,
)

_HUMANOID_17_SPEC: tuple[tuple[str, int, tuple[float, float, float]], ...] = (
    ("Hips", -1, (0.0, 0.52, 0.0)),
    ("Spine", 0, (0.0, 0.62, 0.0)),
    ("Chest", 1, (0.0, 0.72, 0.0)),
    ("Neck", 2, (0.0, 0.82, 0.0)),
    ("Head", 3, (0.0, 0.91, 0.0)),
    ("LeftUpperArm", 2, (-0.18, 0.77, 0.0)),
    ("LeftLowerArm", 5, (-0.34, 0.77, 0.0)),
    ("LeftHand", 6, (-0.48, 0.77, 0.0)),
    ("RightUpperArm", 2, (0.18, 0.77, 0.0)),
    ("RightLowerArm", 8, (0.34, 0.77, 0.0)),
    ("RightHand", 9, (0.48, 0.77, 0.0)),
    ("LeftUpperLeg", 0, (-0.11, 0.49, 0.0)),
    ("LeftLowerLeg", 11, (-0.11, 0.27, 0.0)),
    ("LeftFoot", 12, (-0.11, 0.05, 0.04)),
    ("RightUpperLeg", 0, (0.11, 0.49, 0.0)),
    ("RightLowerLeg", 14, (0.11, 0.27, 0.0)),
    ("RightFoot", 15, (0.11, 0.05, 0.04)),
)


def validate_skeleton_tree(bone_parents: list[int] | np.ndarray) -> None:
    """Enforce single-root acyclic skeleton tree topology (NEG-141-02)."""
    parents = [int(p) for p in bone_parents]
    n = len(parents)
    if n == 0:
        raise ValueError("ERR_INVALID_SKELETON_TREE: skeleton has zero bones")
    roots = [i for i, p in enumerate(parents) if p == -1]
    if len(roots) != 1:
        raise ValueError(
            f"ERR_INVALID_SKELETON_TREE: expected exactly 1 root bone (parent=-1), found {len(roots)}"
        )
    children: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if p == -1:
            continue
        if p < 0 or p >= n or p == i:
            raise ValueError(
                f"ERR_INVALID_SKELETON_TREE: bone {i} has invalid/self parent_index={p}"
            )
        children[p].append(i)
    visited = [False] * n
    stack = [roots[0]]
    while stack:
        cur = stack.pop()
        if visited[cur]:
            raise ValueError(f"ERR_INVALID_SKELETON_TREE: cycle detected at bone {cur}")
        visited[cur] = True
        stack.extend(children[cur])
    if not all(visited):
        unreachable = [i for i, v in enumerate(visited) if not v]
        raise ValueError(
            f"ERR_INVALID_SKELETON_TREE: disconnected/cyclic bones not reachable from root: {unreachable[:5]}"
        )


def build_canonical_skeleton_layout(
    num_joints: int,
    skeleton_kind: str,
    bbox_min: np.ndarray,
    bbox_max: np.ndarray,
    joint_offsets: np.ndarray | None = None,
) -> tuple[list[str], list[int], np.ndarray, np.ndarray]:
    """Build single-root acyclic skeleton names, parents, world positions, and column-major IBMs."""
    j_count = max(4, min(65, int(num_joints)))
    bmin = np.asarray(bbox_min, dtype=np.float32)
    bmax = np.asarray(bbox_max, dtype=np.float32)
    span = np.maximum(bmax - bmin, np.array([0.2, 0.2, 0.2], dtype=np.float32))
    center = 0.5 * (bmin + bmax)

    names: list[str] = []
    parents: list[int] = []
    positions = np.zeros((j_count, 3), dtype=np.float32)

    if skeleton_kind == "general":
        names.append("Root")
        parents.append(-1)
        positions[0] = np.array([center[0], bmin[1] + 0.5 * span[1], center[2]], dtype=np.float32)
        for i in range(1, j_count):
            branch = (i - 1) % 3
            depth = (i - 1) // 3
            parent_idx = 0 if depth == 0 else i - 3
            names.append(f"Articulated_B{branch}_L{depth + 1}")
            parents.append(parent_idx)
            frac = float(depth + 1) / float(max(1, (j_count + 2) // 3))
            x_off = (branch - 1) * 0.25 * span[0] * frac
            y_off = (0.35 - 0.15 * branch) * span[1] * frac
            z_off = 0.10 * span[2] * (frac if branch != 1 else -frac)
            positions[i] = positions[0] + np.array([x_off, y_off, z_off], dtype=np.float32)
    else:
        base_n = min(j_count, len(_HUMANOID_17_SPEC))
        for i in range(base_n):
            bname, bparent, rel = _HUMANOID_17_SPEC[i]
            names.append(bname)
            parents.append(bparent if bparent < base_n else 0)
            positions[i] = np.array(
                [
                    center[0] + rel[0] * span[0],
                    bmin[1] + rel[1] * span[1],
                    center[2] + rel[2] * span[2],
                ],
                dtype=np.float32,
            )
        aux_parents = (7, 10, 4, 2)  # LeftHand, RightHand, Head, Chest
        for i in range(base_n, j_count):
            p_idx = aux_parents[(i - base_n) % len(aux_parents)]
            p_idx = p_idx if p_idx < base_n else 0
            names.append(f"AuxJoint_{i:02d}")
            parents.append(p_idx)
            step = ((i - base_n) // len(aux_parents) + 1) * 0.02
            sign = -1.0 if (i % 2 == 0) else 1.0
            positions[i] = positions[p_idx] + np.array(
                [sign * step * span[0], 0.01 * step * span[1], 0.0], dtype=np.float32
            )

    if joint_offsets is not None:
        offs = np.asarray(joint_offsets, dtype=np.float32)[:j_count]
        positions = positions + offs * span[None, :]

    validate_skeleton_tree(parents)

    # Column-major 4x4 inverse bind matrices (translation = -world_position).
    ibms = np.tile(np.eye(4, dtype=np.float32).reshape(1, 16), (j_count, 1))
    ibms[:, 12] = -positions[:, 0]
    ibms[:, 13] = -positions[:, 1]
    ibms[:, 14] = -positions[:, 2]
    return names, parents, positions.astype(np.float32), ibms.astype(np.float32)


def export_rigged_glb(
    path: str | Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    rig_output: dict[str, Any],
    *,
    normals: np.ndarray | None = None,
    uvs: np.ndarray | None = None,
) -> str:
    """Export skinned GLB via compiled C++20 aether_geo.export_mesh_glb(require_skinning=True)."""
    aether_geo = importlib.import_module("aether_geo")
    joint_names = list(rig_output["joint_names"])
    bone_parents = [int(p) for p in rig_output["bone_parents"]]
    validate_skeleton_tree(bone_parents)
    joint_positions = decode_ndarray(rig_output["joint_positions"], dtype=np.float32)
    ibms = decode_ndarray(rig_output["inverse_bind_matrices"], dtype=np.float32)
    bone_indices = decode_ndarray(rig_output["bone_indices"], dtype=np.int32)
    bone_weights = decode_ndarray(rig_output["bone_weights"], dtype=np.float32)

    joints_payload = []
    for i, name in enumerate(joint_names):
        p_idx = bone_parents[i]
        local_pos = (
            joint_positions[i] - joint_positions[p_idx] if p_idx >= 0 else joint_positions[i]
        )
        joints_payload.append(
            {
                "name": name,
                "parent_index": p_idx,
                "translation": [float(local_pos[0]), float(local_pos[1]), float(local_pos[2])],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "scale": [1.0, 1.0, 1.0],
                "inverse_bind_matrix": [float(x) for x in ibms[i].reshape(16)],
            }
        )

    out_path = str(Path(path).resolve())
    aether_geo.export_mesh_glb(
        out_path,
        np.asarray(vertices, dtype=np.float32),
        np.asarray(faces, dtype=np.int32),
        normals=np.asarray(normals, dtype=np.float32) if normals is not None else None,
        uvs=np.asarray(uvs, dtype=np.float32) if uvs is not None else None,
        joints=joints_payload,
        bone_indices=bone_indices,
        bone_weights=bone_weights,
        require_skinning=True,
    )
    return out_path


def _resolve_unirig_fauna_context(
    inputs: dict[str, Any],
    params: dict[str, Any],
) -> tuple[str, str, str | None, dict[str, Any] | None]:
    """Resolve skeleton_kind, rig_mode, and optional weak fauna anatomical prior for UniRig.

    Backward compatible: when ``fauna_archetype`` is omitted or ``None``, preserves
    exact PLAN-0141 humanoid/general behavior. When set, canonicalizes the fauna clade
    and selects ``rig_mode="general_articulated"`` (aligned with ``kGeneralArticulated``).
    """
    raw_fauna = params.get("fauna_archetype")
    if raw_fauna is None:
        raw_fauna = inputs.get("fauna_archetype")

    if raw_fauna is None or (isinstance(raw_fauna, str) and not raw_fauna.strip()):
        skeleton_kind = str(params.get("skeleton_kind", "humanoid"))
        if skeleton_kind not in ("humanoid", "general"):
            raise ValueError(f"Unsupported skeleton_kind: {skeleton_kind!r}")
        rig_mode = "humanoid_4pose" if skeleton_kind == "humanoid" else "general_articulated"
        return skeleton_kind, rig_mode, None, None

    canonical_fauna = canonicalize_fauna_archetype(str(raw_fauna))
    policy = resolve_fauna_open_surface_policy(canonical_fauna)
    guide = resolve_fauna_topology_guide(canonical_fauna)
    skeleton_kind = str(params.get("skeleton_kind", "general"))
    if skeleton_kind not in ("humanoid", "general"):
        raise ValueError(f"Unsupported skeleton_kind: {skeleton_kind!r}")
    rig_mode = "general_articulated"
    fauna_prior: dict[str, Any] = {
        "archetype": canonical_fauna,
        "requested_archetype": str(raw_fauna),
        "rig_mode": rig_mode,
        "requires_open_surface": bool(policy["requires_open_surface"]),
        "topology_policy": str(policy["topology_policy"]),
        "joint_ring_labels": list(guide["joint_ring_labels"]),
    }
    return skeleton_kind, rig_mode, canonical_fauna, fauna_prior


class UnirigAdapter(BaseServingAdapter):
    """UniRig automated humanoid & articulated skeleton + skinning adapter (PLAN-0141 / PLAN-0142)."""

    meta = AdapterMetadata(
        service_name="unirig",
        model_repo="VAST-AI/UniRig",
        role="autorig",
        min_vram_gb=10,
    )
    license_id = "MIT"

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        verts_raw = inputs.get("vertices")
        verts = (
            decode_ndarray(verts_raw, dtype=np.float32)
            if verts_raw is not None
            else np.linspace(-0.5, 0.5, 16 * 3, dtype=np.float32).reshape(16, 3)
        )
        nv = int(verts.shape[0])
        skeleton_kind, rig_mode, canonical_fauna, fauna_prior = _resolve_unirig_fauna_context(
            inputs, params
        )
        num_joints = max(4, min(65, int(params.get("num_joints", 65))))

        with torch.no_grad():
            v_t = torch.from_numpy(verts).to(device=device, dtype=torch.float32)
            v_min = v_t.min(dim=0, keepdim=True).values
            v_span = (v_t.max(dim=0, keepdim=True).values - v_min).clamp(min=1e-6)
            v_rel = (v_t - v_min) / v_span
            feats = torch.cat([v_t, v_rel], dim=-1)
            raw_out = model(feats)
            if isinstance(raw_out, tuple):
                logits_all, joint_offsets_t = raw_out
                joint_offsets = joint_offsets_t.detach().cpu().numpy().astype(np.float32)
            else:
                logits_all = raw_out
                joint_offsets = None
            logits = logits_all[:, :num_joints]
            top_vals, top_idx = torch.topk(logits, k=4, dim=-1)
            probs = torch.softmax(top_vals, dim=-1)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-6)
            bone_indices = top_idx.to(torch.uint16).detach().cpu().numpy()
            bone_weights = probs.detach().cpu().numpy().astype(np.float32)

        assert bone_indices.shape == (nv, 4)
        joint_names, bone_parents, joint_positions, ibms = build_canonical_skeleton_layout(
            num_joints=num_joints,
            skeleton_kind=skeleton_kind,
            bbox_min=verts.min(axis=0),
            bbox_max=verts.max(axis=0),
            joint_offsets=joint_offsets,
        )
        out: dict[str, Any] = {
            "schema_version": "rig_output_v1",
            "skeleton_kind": skeleton_kind,
            "num_joints": num_joints,
            "joint_names": joint_names,
            "bone_parents": bone_parents,
            "joint_positions": encode_ndarray(joint_positions),
            "inverse_bind_matrices": encode_ndarray(ibms),
            "bone_indices": encode_ndarray(bone_indices),
            "bone_weights": encode_ndarray(bone_weights),
            "weights_loaded": True,
            "device": str(device),
            "exported_glb_path": None,
            "fauna_archetype": canonical_fauna,
            "archetype_hint": canonical_fauna,
            "rig_mode": rig_mode,
            "fauna_prior": fauna_prior,
        }
        export_path = params.get("export_glb_path")
        if export_path and inputs.get("faces") is not None:
            from dervgen_serving.studio_adapters import (
                _allowed_input_roots_for_adapter,
                _resolve_safe_output_path,
            )

            safe_export = _resolve_safe_output_path(
                str(export_path),
                _allowed_input_roots_for_adapter(self.cas_dir),
                allow_temp_root=self.allow_mock,
            )
            faces = decode_ndarray(inputs["faces"], dtype=np.int32)
            normals = (
                decode_ndarray(inputs["normals"], dtype=np.float32)
                if inputs.get("normals") is not None
                else None
            )
            uvs = (
                decode_ndarray(inputs["uvs"], dtype=np.float32)
                if inputs.get("uvs") is not None
                else None
            )
            out["exported_glb_path"] = export_rigged_glb(
                str(safe_export), verts, faces, out, normals=normals, uvs=uvs
            )
        return self._mark_mock_output(out, synthetic_reference=True)

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        if not (self.allow_mock and params.get("allow_mock") is not False):
            raise ServiceWeightsUnavailableError(
                f"{ServiceWeightsUnavailableError.error_code}: UniRig real weights missing and "
                "allow_mock=False (fail-closed)",
                agent_fix_hint="Stage real UniRig weights into CAS or start serving with --allow-mock in tests.",
            )
        verts_raw = inputs.get("vertices")
        if verts_raw is not None:
            verts = decode_ndarray(verts_raw, dtype=np.float32)
            nv = int(verts.shape[0])
        else:
            nv = 16
            verts = np.linspace(-0.5, 0.5, nv * 3, dtype=np.float32).reshape(nv, 3)
        skeleton_kind, rig_mode, canonical_fauna, fauna_prior = _resolve_unirig_fauna_context(
            inputs, params
        )
        num_joints = max(4, min(65, int(params.get("num_joints", 17))))
        y = verts[:, 1]
        y_span = float(np.max(y) - np.min(y)) if nv > 0 else 1.0
        t = (y - float(np.min(y))) / y_span if y_span > 1e-6 else np.full(nv, 0.5, dtype=np.float32)
        low_j = min(11, num_joints - 1)
        mid_j = min(1, num_joints - 1)
        hi_j = min(2, num_joints - 1)
        j0 = np.where(t < 0.35, low_j, np.where(t < 0.70, mid_j, hi_j)).astype(np.uint16)
        j1 = np.zeros(nv, dtype=np.uint16)
        bone_indices = np.stack([j0, j1, j1, j1], axis=1)
        bone_weights = np.tile(np.array([[0.75, 0.25, 0.0, 0.0]], dtype=np.float32), (nv, 1))
        joint_names, bone_parents, joint_positions, ibms = build_canonical_skeleton_layout(
            num_joints=num_joints,
            skeleton_kind=skeleton_kind,
            bbox_min=verts.min(axis=0),
            bbox_max=verts.max(axis=0),
        )
        out: dict[str, Any] = {
            "schema_version": "rig_output_v1",
            "skeleton_kind": skeleton_kind,
            "num_joints": num_joints,
            "joint_names": joint_names,
            "bone_parents": bone_parents,
            "joint_positions": encode_ndarray(joint_positions),
            "inverse_bind_matrices": encode_ndarray(ibms),
            "bone_indices": encode_ndarray(bone_indices),
            "bone_weights": encode_ndarray(bone_weights),
            "exported_glb_path": None,
            "fauna_archetype": canonical_fauna,
            "archetype_hint": canonical_fauna,
            "rig_mode": rig_mode,
            "fauna_prior": fauna_prior,
            "is_mock": True,
        }
        export_path = params.get("export_glb_path")
        if export_path and inputs.get("faces") is not None:
            from dervgen_serving.studio_adapters import (
                _allowed_input_roots_for_adapter,
                _resolve_safe_output_path,
            )

            safe_export = _resolve_safe_output_path(
                str(export_path),
                _allowed_input_roots_for_adapter(self.cas_dir),
                allow_temp_root=self.allow_mock,
            )
            faces = decode_ndarray(inputs["faces"], dtype=np.int32)
            out["exported_glb_path"] = export_rigged_glb(str(safe_export), verts, faces, out)
        return out


class GvhmrAdapter(BaseServingAdapter):
    """GVHMR gravity-grounded full-body + camera trajectory adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="gvhmr",
        model_repo="zju3dv/GVHMR",
        role="world_mocap",
        min_vram_gb=16,
    )
    commercial_allowed = False
    license_id = "NonCommercial-Research"
    commercial_safe_alternative = "wham_comm"
    enforce_commercial_firewall = True
    requires_torch = False

    def weights_ready(self) -> bool:
        """Delegate to runtime_ready() so worker-backed GVHMR reports ready consistently."""
        return self.runtime_ready()

    def runtime_ready(self) -> bool:
        """Ready when DERVGEN_RECON_WORKER_GVHMR is configured or weights/runner exist."""
        if os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip():
            return True
        return self._base_runtime_ready()

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        # Real upstream GVHMR isolated worker path when DERVGEN_RECON_WORKER_GVHMR & video_path are provided
        has_worker = bool(os.environ.get("DERVGEN_RECON_WORKER_GVHMR", "").strip())
        if has_worker and inputs.get("video_path"):
            from synapse.mocap.motion_extract import MotionExtractionConfig, extract_video_motion

            from dervgen_serving.studio_adapters import (
                _allowed_input_roots_for_adapter,
                _resolve_safe_image_path,
            )

            safe_vpath = _resolve_safe_image_path(
                str(inputs["video_path"]),
                _allowed_input_roots_for_adapter(self.cas_dir),
            )
            res = extract_video_motion(
                str(safe_vpath),
                config=MotionExtractionConfig(
                    backend="gvhmr",
                    camera_mode=str(params.get("camera_mode", "auto")),  # type: ignore[arg-type]
                    fps_override=float(params["fps"]) if params.get("fps") else None,
                    apply_zero_slip_ik=bool(params.get("apply_zero_slip_ik", True)),
                    allow_mock=False,
                ),
            )
            cam_mats = (
                np.stack(
                    [ext.transform for ext in res.camera_trajectory.extrinsics], axis=0
                ).astype(np.float32)
                if res.camera_trajectory.extrinsics
                else np.repeat(
                    np.eye(4, dtype=np.float32)[None, :, :], res.kinematics.frame_count, axis=0
                )
            )
            rots = (
                np.asarray(res.kinematics.joint_rotations_xyzw, dtype=np.float32)
                if res.kinematics.joint_rotations_xyzw is not None
                else np.zeros((res.kinematics.frame_count, 22, 4), dtype=np.float32)
            )
            return {
                "joint_positions": encode_ndarray(
                    np.asarray(res.kinematics.joint_positions, dtype=np.float32)
                ),
                "joint_rotations": encode_ndarray(rots),
                "camera_trajectory": encode_ndarray(cam_mats),
                "foot_contact": encode_ndarray(
                    np.asarray(res.kinematics.foot_contacts, dtype=np.float32)
                ),
                "fps": float(res.kinematics.fps),
                "joint_names": list(res.kinematics.joint_names),
                "parent_indices": list(res.kinematics.parent_indices),
                "skeleton_convention": res.kinematics.skeleton_convention,
                "weights_loaded": True,
                "is_mock": False,
                "inference_backend": "isolated_worker_gvhmr",
            }
        if has_worker and not self._synthetic_reference_allowed(params):
            raise ValueError(
                "gvhmr isolated worker is configured via DERVGEN_RECON_WORKER_GVHMR "
                "and requires a valid inputs['video_path']."
            )

        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise ServiceWeightsUnavailableError(
                f"PyTorch runtime unavailable for service '{self.meta.service_name}'.",
                agent_fix_hint="Configure DERVGEN_RECON_WORKER_GVHMR or run in CUDA image.",
            ) from exc
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)
        t = int(frames.shape[0])
        fps = float(params.get("fps", 30.0))

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            jp_t, rot_t, cam_xyz, foot_t = model(rgb)
            jp_t = jp_t.clone()
            jp_t[:, 0, 1] = jp_t[:, 0, 1] + 0.92
            cam_t = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0).repeat(t, 1, 1)
            cam_t[:, :3, 3] = cam_xyz
            cam_t[:, 2, 3] = cam_t[:, 2, 3] + 2.5
            return self._mark_mock_output(
                {
                    "joint_positions": encode_ndarray(
                        jp_t.detach().cpu().numpy().astype(np.float32)
                    ),
                    "joint_rotations": encode_ndarray(
                        rot_t.detach().cpu().numpy().astype(np.float32)
                    ),
                    "camera_trajectory": encode_ndarray(
                        cam_t.detach().cpu().numpy().astype(np.float32)
                    ),
                    "foot_contact": encode_ndarray(
                        foot_t.detach().cpu().numpy().astype(np.float32)
                    ),
                    "fps": fps,
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        fps = float(params.get("fps", 30.0))
        jp = np.zeros((t, 65, 3), dtype=np.float32)
        jp[:, 0, 1] = 0.92
        rot = np.zeros((t, 65, 4), dtype=np.float32)
        rot[:, :, 3] = 1.0
        cam = np.repeat(np.eye(4, dtype=np.float32)[None, ...], t, axis=0)
        cam[:, 2, 3] = 2.5
        return {
            "joint_positions": encode_ndarray(jp),
            "joint_rotations": encode_ndarray(rot),
            "camera_trajectory": encode_ndarray(cam),
            "foot_contact": encode_ndarray(np.ones((t, 2), dtype=np.float32)),
            "fps": fps,
            "is_mock": True,
        }


class HamerAdapter(BaseServingAdapter):
    """HaMeR dexterous 15-bone per hand reconstruction adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="hamer",
        model_repo="geopavlakos/hamer",
        role="hand_recon",
        min_vram_gb=12,
    )
    commercial_allowed = False
    license_id = "MANO-NonCommercial"
    commercial_safe_alternative = "wham_comm"
    enforce_commercial_firewall = True

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        from dervgen_serving._adapter_helpers import decorate_research_worker_output
        from dervgen_serving._studio.dispatch_3d import ReconModelRunnerRegistry

        svc_dir = self.cas_dir / self.meta.service_name
        model_dir = svc_dir if svc_dir.is_dir() else None
        if ReconModelRunnerRegistry.is_native_runtime_available(
            self.meta.service_name, params=params, model_dir=model_dir
        ):
            raw = ReconModelRunnerRegistry.run_real_3d(
                self.meta.service_name, model_dir, inputs, params
            )
            return decorate_research_worker_output(
                raw, service_name=self.meta.service_name, license_id=self.license_id
            )
        return super()._infer_with_weights(inputs, params)

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            lh, rh, conf = model(rgb)
            return self._mark_mock_output(
                {
                    "left_hand_joints": encode_ndarray(
                        lh.detach().cpu().numpy().astype(np.float32)
                    ),
                    "right_hand_joints": encode_ndarray(
                        rh.detach().cpu().numpy().astype(np.float32)
                    ),
                    "hand_confidence": encode_ndarray(
                        conf.detach().cpu().numpy().astype(np.float32)
                    ),
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        lh = np.zeros((t, 15, 3), dtype=np.float32)
        lh[:, :, 0] = 0.18
        lh[:, :, 1] = 0.95
        rh = lh.copy()
        rh[:, :, 0] = -0.18
        return {
            "left_hand_joints": encode_ndarray(lh),
            "right_hand_joints": encode_ndarray(rh),
            "hand_confidence": encode_ndarray(np.full((t, 2), 0.93, dtype=np.float32)),
            "is_mock": True,
        }


class SmirkAdapter(BaseServingAdapter):
    """SMIRK facial ARKit52 & gaze reconstruction adapter (RFC 0094 PR-131-03)."""

    meta = AdapterMetadata(
        service_name="smirk",
        model_repo="georgeretsi/smirk",
        role="face_expression",
        min_vram_gb=8,
    )
    commercial_allowed = False
    license_id = "FLAME-NonCommercial"
    commercial_safe_alternative = "face_landmark_ba"
    enforce_commercial_firewall = True

    def _infer_with_weights(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        from dervgen_serving._adapter_helpers import decorate_research_worker_output
        from dervgen_serving._studio.dispatch_3d import ReconModelRunnerRegistry

        svc_dir = self.cas_dir / self.meta.service_name
        model_dir = svc_dir if svc_dir.is_dir() else None
        if ReconModelRunnerRegistry.is_native_runtime_available(
            self.meta.service_name, params=params, model_dir=model_dir
        ):
            raw = ReconModelRunnerRegistry.run_real_3d(
                self.meta.service_name, model_dir, inputs, params
            )
            return decorate_research_worker_output(
                raw,
                service_name=self.meta.service_name,
                license_id=self.license_id,
                extra_defaults={"blendshape_names": list(ARKIT52_NAMES)},
            )
        return super()._infer_with_weights(inputs, params)

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        torch = importlib.import_module("torch")
        device, model = self._load_strict_model(torch, params=params)
        frames = _decode_frames_input(inputs)
        if frames.shape[0] < 2:
            frames = np.repeat(frames, 2, axis=0)

        with torch.no_grad():
            rgb = _frames_to_nchw_tensor(torch, frames, device)
            weights, jaw, gaze = model(rgb)
            return self._mark_mock_output(
                {
                    "arkit52_weights": encode_ndarray(
                        weights.detach().cpu().numpy().astype(np.float32)
                    ),
                    "jaw_pose": encode_ndarray(jaw.detach().cpu().numpy().astype(np.float32)),
                    "gaze_direction": encode_ndarray(
                        gaze.detach().cpu().numpy().astype(np.float32)
                    ),
                    "blendshape_names": list(ARKIT52_NAMES),
                    "weights_loaded": True,
                    "device": str(device),
                },
                synthetic_reference=True,
            )

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        frames = _decode_frames_input(inputs)
        t = max(2, int(frames.shape[0]))
        weights = np.full((t, 52), 0.15, dtype=np.float32)
        jaw = np.zeros((t, 3), dtype=np.float32)
        gaze = np.zeros((t, 2, 3), dtype=np.float32)
        gaze[:, :, 2] = 1.0
        return {
            "arkit52_weights": encode_ndarray(weights),
            "jaw_pose": encode_ndarray(jaw),
            "gaze_direction": encode_ndarray(gaze),
            "blendshape_names": list(ARKIT52_NAMES),
            "is_mock": True,
        }
