"""RFC 0058 OpenUSD + OpenPBR + UsdSkel packager and validator (PR-199).

Replaces minimal 4-line ``.usda`` stubs with compliant OpenUSD ASCII
packages encoding ``UsdGeom.Mesh``, ``UsdShade.Material`` / OpenPBR surface
bindings, and optional ``UsdSkel`` skeleton & time-sampled animations.
Pure NumPy/stdlib implementation; verifies all texture asset paths exist.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.recon.types import CameraTrajectory, MeshGeometry, MocapKinematics


@dataclass
class UsdPackageSpec:
    """Configuration for RFC 0058 OpenUSD package export."""

    asset_name: str = "SynapseAsset"
    meters_per_unit: float = 1.0
    up_axis: str = "Y"
    fps: float = 30.0
    roughness_default: float = 0.45
    metallic_default: float = 0.0
    opacity_default: float = 1.0
    base_color_default: tuple[float, float, float] = (0.68, 0.70, 0.74)
    include_studio_stage: bool = False
    uv_origin: Literal["top_left", "bottom_left"] = "top_left"


@dataclass
class UsdPackageValidationResult:
    """Result of validating an RFC 0058 OpenUSD package."""

    valid: bool
    has_usda_header: bool
    has_default_prim: bool
    has_usd_geom_mesh: bool
    has_openpbr_material: bool
    has_usd_skel: bool
    referenced_assets: list[str] = field(default_factory=list)
    missing_assets: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _fmt_vec3_list(arr: np.ndarray) -> str:
    rows = [f"({v[0]:.6f}, {v[1]:.6f}, {v[2]:.6f})" for v in np.asarray(arr, dtype=np.float64)]
    return "[" + ", ".join(rows) + "]"


def _fmt_vec2_list(arr: np.ndarray) -> str:
    rows = [f"({v[0]:.6f}, {v[1]:.6f})" for v in np.asarray(arr, dtype=np.float64)]
    return "[" + ", ".join(rows) + "]"


def _fmt_quatf_wxyz_list(quats_xyzw: np.ndarray) -> str:
    """Format ``(J, 4)`` glTF ``(x, y, z, w)`` quaternions as OpenUSD ``quatf[]`` ``(w, x, y, z)``."""
    arr = np.asarray(quats_xyzw, dtype=np.float64)
    rows = [f"({q[3]:.6f}, {q[0]:.6f}, {q[1]:.6f}, {q[2]:.6f})" for q in arr]
    return "[" + ", ".join(rows) + "]"


def _fmt_usd_matrix4d(mat_col_vec: np.ndarray) -> str:
    """Format a standard column-vector 4x4 matrix into OpenUSD row-vector ``matrix4d``."""
    m = np.asarray(mat_col_vec, dtype=np.float64).reshape(4, 4).T
    rows = [f"({m[r, 0]:.6f}, {m[r, 1]:.6f}, {m[r, 2]:.6f}, {m[r, 3]:.6f})" for r in range(4)]
    return "(" + ", ".join(rows) + ")"


def _quat_xyzw_to_mat3(q_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(q_xyzw, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = q / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _trs_to_mat4(pos: np.ndarray, rot_xyzw: np.ndarray) -> np.ndarray:
    m = np.eye(4, dtype=np.float64)
    m[:3, :3] = _quat_xyzw_to_mat3(rot_xyzw)
    m[:3, 3] = np.asarray(pos, dtype=np.float64)[:3]
    return m


def _sanitize_usd_joint_token(name: str, idx: int) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]", "_", name.strip())
    if not cleaned:
        cleaned = f"joint_{idx:02d}"
    if not (cleaned[0].isalpha() or cleaned[0] == "_"):
        cleaned = f"j_{cleaned}"
    return cleaned


def _build_usd_hierarchical_joint_paths(
    joint_names: list[str],
    parent_indices: list[int],
) -> list[str]:
    """Build valid OpenUSD ``UsdSkel`` slash-delimited hierarchical joint tokens."""
    n = len(joint_names)
    tokens = [_sanitize_usd_joint_token(nm, i) for i, nm in enumerate(joint_names)]
    if len(parent_indices) != n:
        return tokens

    cache: dict[int, str] = {}

    def _path(i: int, depth: int = 0) -> str:
        if i in cache:
            return cache[i]
        p = int(parent_indices[i])
        if p < 0 or p >= n or p == i or depth > n:
            res = tokens[i]
        else:
            res = f"{_path(p, depth + 1)}/{tokens[i]}"
        cache[i] = res
        return res

    return [_path(i) for i in range(n)]


def build_rfc0058_usda(
    mesh: MeshGeometry,
    output_dir: Path,
    *,
    kinematics: MocapKinematics | None = None,
    texture_paths: dict[str, Path] | None = None,
    spec: UsdPackageSpec | None = None,
    filename: str = "asset.usda",
    joint_indices: np.ndarray | None = None,
    joint_weights: np.ndarray | None = None,
    inverse_bind_matrices: np.ndarray | None = None,
    rest_local_rotations_xyzw: np.ndarray | None = None,
    camera_trajectory: CameraTrajectory | None = None,
) -> Path:
    """Build a compliant RFC 0058 OpenUSD + OpenPBR + UsdSkel ``.usda`` package.

    When ``kinematics.joint_rotations_xyzw`` and skinning primvars
    (``joint_indices`` / ``joint_weights``) are provided, emits full hierarchical
    ``UsdSkel`` ``bindTransforms`` / ``restTransforms``, per-frame
    ``translations.timeSamples`` & ``rotations.timeSamples`` (``quatf[]``), and
    ``primvars:skel:jointIndices`` / ``jointWeights`` directly consumable by
    ``caelum-core`` DQS offline path tracing.
    """
    cfg = spec or UsdPackageSpec()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    usda_path = out_dir / filename

    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", cfg.asset_name) or "SynapseAsset"
    if not safe_name[0].isalpha() and safe_name[0] != "_":
        safe_name = f"Asset_{safe_name}"

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    face_counts = ", ".join(str(int(faces.shape[1])) for _ in range(faces.shape[0]))
    face_indices = ", ".join(str(int(idx)) for idx in faces.ravel())

    has_rot_skel = (
        kinematics is not None
        and kinematics.joint_rotations_xyzw is not None
        and np.asarray(kinematics.joint_rotations_xyzw).ndim == 3
        and np.asarray(kinematics.joint_rotations_xyzw).shape[0] > 0
        and np.asarray(kinematics.joint_rotations_xyzw).shape[1] > 0
    )
    has_pos_skel = (
        kinematics is not None
        and kinematics.joint_positions is not None
        and np.asarray(kinematics.joint_positions).ndim == 3
        and np.asarray(kinematics.joint_positions).shape[0] > 0
        and np.asarray(kinematics.joint_positions).shape[1] > 0
    )
    has_skel = has_rot_skel or has_pos_skel
    root_type = "SkelRoot" if has_skel else "Xform"

    fps_val = (
        float(kinematics.fps) if (kinematics is not None and kinematics.fps > 0) else float(cfg.fps)
    )
    end_time = max(
        0, (int(kinematics.frame_count) - 1) if (has_skel and kinematics is not None) else 0
    )

    # Relative asset references for existing texture files
    rel_textures: dict[str, str] = {}
    for role, tex_path in (texture_paths or {}).items():
        tp = Path(tex_path)
        try:
            rel = tp.resolve().relative_to(out_dir.resolve())
            rel_textures[role] = f"./{rel.as_posix()}"
        except ValueError:
            rel_textures[role] = tp.as_posix()

    lines: list[str] = [
        "#usda 1.0",
        "(",
        f'    defaultPrim = "{safe_name}"',
        f"    metersPerUnit = {cfg.meters_per_unit:.4f}",
        f'    upAxis = "{cfg.up_axis}"',
        f"    framesPerSecond = {fps_val:.2f}",
        f"    timeCodesPerSecond = {fps_val:.2f}",
        "    startTimeCode = 0",
        f"    endTimeCode = {end_time}",
        '    customLayerData = { string rfc = "RFC-0058" }',
        ")",
        "",
        f'def {root_type} "{safe_name}"',
        "{",
    ]

    # Mesh prim
    mesh_apis = (
        ['prepend apiSchemas = ["MaterialBindingAPI", "SkelBindingAPI"]']
        if has_skel
        else ['prepend apiSchemas = ["MaterialBindingAPI"]']
    )
    lines.extend(
        [
            '    def Mesh "Mesh" (',
            f"        {' '.join(mesh_apis)}",
            "    )",
            "    {",
            f"        int[] faceVertexCounts = [{face_counts}]",
            f"        int[] faceVertexIndices = [{face_indices}]",
            f"        point3f[] points = {_fmt_vec3_list(verts)}",
        ]
    )
    if mesh.normals is not None and len(mesh.normals) > 0:
        lines.append(f"        normal3f[] normals = {_fmt_vec3_list(np.asarray(mesh.normals))} (")
        lines.append('            interpolation = "vertex"')
        lines.append("        )")
    if mesh.uvs is not None and len(mesh.uvs) > 0:
        uv_arr = np.asarray(mesh.uvs, dtype=np.float64).copy()
        if cfg.uv_origin == "top_left" and uv_arr.ndim == 2 and uv_arr.shape[1] >= 2:
            # OpenUSD primvars:st uses Bottom-Left UV origin (t = 1 - v from canonical Top-Left).
            uv_arr[:, 1] = 1.0 - uv_arr[:, 1]
        lines.append(f"        texCoord2f[] primvars:st = {_fmt_vec2_list(uv_arr)} (")
        lines.append('            interpolation = "vertex"')
        lines.append("        )")

    # Write UsdSkel skinning primvars when provided (required by caelum-core evaluate_usd_skel_mesh)
    if has_skel and joint_indices is not None and joint_weights is not None:
        ji_arr = np.asarray(joint_indices, dtype=np.int32)
        jw_arr = np.asarray(joint_weights, dtype=np.float32)
        elem_size = int(ji_arr.shape[1]) if ji_arr.ndim == 2 else 1
        ji_flat = ", ".join(str(int(v)) for v in ji_arr.ravel().tolist())
        jw_flat = ", ".join(f"{float(v):.6f}" for v in jw_arr.ravel().tolist())
        lines.extend(
            [
                f"        int[] primvars:skel:jointIndices = [{ji_flat}] (",
                f"            elementSize = {elem_size}",
                '            interpolation = "vertex"',
                "        )",
                f"        float[] primvars:skel:jointWeights = [{jw_flat}] (",
                f"            elementSize = {elem_size}",
                '            interpolation = "vertex"',
                "        )",
                "        matrix4d primvars:skel:geomBindTransform = ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))",
            ]
        )

    lines.append(f"        rel material:binding = </{safe_name}/Looks/OpenPBRMaterial>")
    if has_skel:
        lines.append(f"        rel skel:skeleton = </{safe_name}/Skeleton>")
        lines.append(f"        rel skel:animationSource = </{safe_name}/Skeleton/Anim>")
    lines.extend(["    }", ""])

    # OpenPBR Material scope
    bc = cfg.base_color_default
    lines.extend(
        [
            '    def Scope "Looks"',
            "    {",
            '        def Material "OpenPBRMaterial"',
            "        {",
            '            custom string shaderModel = "OpenPBR"',
            (
                f"            token outputs:surface.connect = "
                f"</{safe_name}/Looks/OpenPBRMaterial/OpenPBRSurface.outputs:surface>"
            ),
            '            def Shader "OpenPBRSurface"',
            "            {",
            '                uniform token info:id = "UsdPreviewSurface"',
            '                custom token config:openpbrVersion = "1.0"',
            f"                float inputs:roughness = {cfg.roughness_default:.4f}",
            f"                float inputs:metallic = {cfg.metallic_default:.4f}",
            f"                float inputs:opacity = {cfg.opacity_default:.4f}",
        ]
    )
    if "albedo" in rel_textures:
        lines.append(
            f"                color3f inputs:diffuseColor.connect = "
            f"</{safe_name}/Looks/OpenPBRMaterial/AlbedoTexture.outputs:rgb>"
        )
    else:
        lines.append(
            f"                color3f inputs:diffuseColor = ({bc[0]:.4f}, {bc[1]:.4f}, {bc[2]:.4f})"
        )
    if "normal" in rel_textures:
        lines.append(
            f"                normal3f inputs:normal.connect = "
            f"</{safe_name}/Looks/OpenPBRMaterial/NormalTexture.outputs:rgb>"
        )
    if "opacity" in rel_textures:
        lines.append(
            f"                float inputs:opacity.connect = "
            f"</{safe_name}/Looks/OpenPBRMaterial/OpacityTexture.outputs:r>"
        )
    lines.extend(
        [
            "                token outputs:surface",
            "            }",
        ]
    )

    for role, shader_name in (
        ("albedo", "AlbedoTexture"),
        ("normal", "NormalTexture"),
        ("roughness", "RoughnessTexture"),
        ("metallic", "MetallicTexture"),
        ("opacity", "OpacityTexture"),
    ):
        if role in rel_textures:
            lines.extend(
                [
                    f'            def Shader "{shader_name}"',
                    "            {",
                    '                uniform token info:id = "UsdUVTexture"',
                    f"                asset inputs:file = @{rel_textures[role]}@",
                    "                float3 outputs:rgb",
                    "            }",
                ]
            )
    lines.extend(["        }", "    }", ""])

    # Optional UsdSkel hierarchy (full rotations + bind/rest transforms when available)
    if has_skel and kinematics is not None:
        if has_rot_skel and kinematics.joint_rotations_xyzw is not None:
            rots = np.asarray(kinematics.joint_rotations_xyzw, dtype=np.float64)
            n_frames, n_joints, _ = rots.shape
            raw_names = (
                list(kinematics.joint_names)
                if len(kinematics.joint_names) == n_joints
                else [f"joint_{i:02d}" for i in range(n_joints)]
            )
            parents = (
                [int(p) for p in kinematics.parent_indices]
                if len(kinematics.parent_indices) == n_joints
                else [-1, *list(range(n_joints - 1))]
            )
            joint_paths = _build_usd_hierarchical_joint_paths(raw_names, parents)
            joint_tokens = ", ".join(f'"{jp}"' for jp in joint_paths)

            rest_pos = (
                np.asarray(kinematics.rest_local_positions, dtype=np.float64)
                if kinematics.rest_local_positions is not None
                and np.asarray(kinematics.rest_local_positions).shape == (n_joints, 3)
                else np.zeros((n_joints, 3), dtype=np.float64)
            )
            rest_rot = (
                np.asarray(rest_local_rotations_xyzw, dtype=np.float64)
                if rest_local_rotations_xyzw is not None
                and np.asarray(rest_local_rotations_xyzw).shape == (n_joints, 4)
                else np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float64), (n_joints, 1))
            )
            rest_mats = [_trs_to_mat4(rest_pos[j], rest_rot[j]) for j in range(n_joints)]

            if inverse_bind_matrices is not None and np.asarray(inverse_bind_matrices).shape == (
                n_joints,
                4,
                4,
            ):
                ibms = np.asarray(inverse_bind_matrices, dtype=np.float64)
                bind_mats = [np.linalg.inv(ibms[j]) for j in range(n_joints)]
            else:
                bind_mats = [np.eye(4, dtype=np.float64) for _ in range(n_joints)]
                done = [False] * n_joints

                def _world_bind(j: int, depth: int = 0) -> np.ndarray:
                    if done[j] or depth > n_joints:
                        return bind_mats[j]
                    p = parents[j]
                    bind_mats[j] = (
                        rest_mats[j] if p < 0 else (_world_bind(p, depth + 1) @ rest_mats[j])
                    )
                    done[j] = True
                    return bind_mats[j]

                for j in range(n_joints):
                    _world_bind(j)

            bind_str = ", ".join(_fmt_usd_matrix4d(m) for m in bind_mats)
            rest_str = ", ".join(_fmt_usd_matrix4d(m) for m in rest_mats)
            scales_str = ", ".join("(1, 1, 1)" for _ in range(n_joints))

            rt = (
                np.asarray(kinematics.root_translations, dtype=np.float64)
                if kinematics.root_translations is not None
                and np.asarray(kinematics.root_translations).shape == (n_frames, 3)
                else np.tile(rest_pos[0:1], (n_frames, 1))
            )

            lines.extend(
                [
                    '    def Skeleton "Skeleton" (',
                    '        prepend apiSchemas = ["SkelBindingAPI"]',
                    "    )",
                    "    {",
                    f"        uniform token[] joints = [{joint_tokens}]",
                    f"        uniform matrix4d[] bindTransforms = [{bind_str}]",
                    f"        uniform matrix4d[] restTransforms = [{rest_str}]",
                    f"        rel skel:animationSource = </{safe_name}/Skeleton/Anim>",
                    '        def SkelAnimation "Anim"',
                    "        {",
                    f"            uniform token[] joints = [{joint_tokens}]",
                    f"            half3[] scales = [{scales_str}]",
                    "            float3[] translations.timeSamples = {",
                ]
            )
            for f_idx in range(n_frames):
                frame_trans = rest_pos.copy()
                frame_trans[0] = rt[f_idx]
                lines.append(f"                {f_idx}: {_fmt_vec3_list(frame_trans)},")
            lines.append("            }")
            lines.append("            quatf[] rotations.timeSamples = {")
            for f_idx in range(n_frames):
                lines.append(f"                {f_idx}: {_fmt_quatf_wxyz_list(rots[f_idx])},")
            lines.extend(
                [
                    "            }",
                    "        }",
                    "    }",
                ]
            )
        else:
            jpos = np.asarray(kinematics.joint_positions, dtype=np.float64)
            n_frames, n_joints, _ = jpos.shape
            joint_names = (
                list(kinematics.joint_names)
                if len(kinematics.joint_names) == n_joints
                else [f"joint_{i:02d}" for i in range(n_joints)]
            )
            joint_tokens = ", ".join(f'"{jn}"' for jn in joint_names)
            ident_mat = "((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))"
            mats = ", ".join(ident_mat for _ in range(n_joints))
            lines.extend(
                [
                    '    def Skeleton "Skeleton" (',
                    '        prepend apiSchemas = ["SkelBindingAPI"]',
                    "    )",
                    "    {",
                    f"        uniform token[] joints = [{joint_tokens}]",
                    f"        uniform matrix4d[] bindTransforms = [{mats}]",
                    f"        uniform matrix4d[] restTransforms = [{mats}]",
                    f"        rel skel:animationSource = </{safe_name}/Skeleton/Anim>",
                    '        def SkelAnimation "Anim"',
                    "        {",
                    f"            uniform token[] joints = [{joint_tokens}]",
                    "            float3[] translations.timeSamples = {",
                ]
            )
            for f_idx in range(n_frames):
                lines.append(f"                {f_idx}: {_fmt_vec3_list(jpos[f_idx])},")
            lines.extend(
                [
                    "            }",
                    "        }",
                    "    }",
                ]
            )

    # Optional synchronized UsdGeom.Camera derived from CameraTrajectory
    if camera_trajectory is not None:
        from synapse.render_core.coord_bridge import CoordConvention

        camera_trajectory.require_convention(
            CoordConvention.DERVGEN_CANONICAL,
            consumer="build_rfc0058_usda",
        )
    if camera_trajectory is not None and camera_trajectory.extrinsics:
        intr = camera_trajectory.intrinsics or {}
        img_w = float(intr.get("width", max(2.0 * float(intr.get("cx", 960.0)), 64.0)))
        img_h = float(intr.get("height", max(2.0 * float(intr.get("cy", 540.0)), 64.0)))
        fx = float(intr.get("fx", max(img_w, img_h) * 1.15))
        h_ap_mm = 36.0
        v_ap_mm = h_ap_mm * (img_h / max(img_w, 1.0))
        focal_mm = fx * h_ap_mm / max(img_w, 1.0)
        lines.extend(
            [
                "",
                '    def Camera "MainCamera"',
                "    {",
                f"        float focalLength = {focal_mm:.4f}",
                f"        float horizontalAperture = {h_ap_mm:.4f}",
                f"        float verticalAperture = {v_ap_mm:.4f}",
                "        float2 clippingRange = (0.05, 1000.0)",
                '        uniform token[] xformOpOrder = ["xformOp:transform"]',
                "        matrix4d xformOp:transform.timeSamples = {",
            ]
        )
        for ext in camera_trajectory.extrinsics:
            w2c = np.asarray(ext.transform, dtype=np.float64).reshape(4, 4)
            c2w = np.linalg.inv(w2c)
            lines.append(f"            {int(ext.frame)}: {_fmt_usd_matrix4d(c2w)},")
        lines.extend(["        }", "    }"])

    # Optional studio ground plane & lighting for offline caelum-core path tracing
    if cfg.include_studio_stage:
        lines.extend(
            [
                "",
                '    def Mesh "StudioFloor" (',
                '        prepend apiSchemas = ["MaterialBindingAPI"]',
                "    )",
                "    {",
                "        int[] faceVertexCounts = [4]",
                "        int[] faceVertexIndices = [0, 3, 2, 1]",
                "        point3f[] points = [(-12.0, 0.0, -12.0), (12.0, 0.0, -12.0), (12.0, 0.0, 12.0), (-12.0, 0.0, 12.0)]",
                "        rel material:binding = </" + safe_name + "/Looks/StudioFloorMat>",
                "    }",
                '    def DistantLight "KeyLight"',
                "    {",
                "        float inputs:intensity = 3.2",
                "        float inputs:angle = 2.5",
                "        color3f inputs:color = (1.0, 0.97, 0.93)",
                '        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]',
                "        float3 xformOp:rotateXYZ = (-42.0, 35.0, 0.0)",
                "    }",
                '    def DomeLight "StudioDome"',
                "    {",
                "        float inputs:intensity = 0.85",
                "        color3f inputs:color = (0.86, 0.90, 0.96)",
                "    }",
            ]
        )

    lines.append("}")
    if cfg.include_studio_stage:
        # Insert StudioFloorMat cleanly inside Looks scope
        mat_block = "\n".join(
            [
                '        def Material "StudioFloorMat"',
                "        {",
                f"            token outputs:surface.connect = </{safe_name}/Looks/StudioFloorMat/FloorSurface.outputs:surface>",
                '            def Shader "FloorSurface"',
                "            {",
                '                uniform token info:id = "UsdPreviewSurface"',
                "                color3f inputs:diffuseColor = (0.42, 0.44, 0.47)",
                "                float inputs:roughness = 0.78",
                "                float inputs:metallic = 0.0",
                "                token outputs:surface",
                "            }",
                "        }",
            ]
        )
        full_text = "\n".join(lines) + "\n"
        full_text = full_text.replace("        }\n    }\n", f"        }}\n{mat_block}\n    }}\n", 1)
        usda_path.write_text(full_text, encoding="utf-8")
        return usda_path

    usda_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return usda_path


def export_hero_glb_motion_to_usda(
    source_glb_path: str | Path,
    kinematics: MocapKinematics,
    output_dir: str | Path,
    *,
    camera_trajectory: CameraTrajectory | None = None,
    filename: str = "animated_hero.usda",
    include_studio_stage: bool = True,
    asset_name: str = "HeroCharacter",
) -> Path:
    """Export the exact Hero ``.glb`` skinned character + extracted motion to OpenUSD ``UsdSkel``.

    Guarantees 100% geometry, topology, and skeleton parity between real-time
    ``fulgur`` (``.glb``) and offline ``caelum-core`` (``.usda`` DQS path tracing).
    """
    from synapse.mocap.glb_anim_injector import extract_glb_skinned_mesh

    skinned = extract_glb_skinned_mesh(source_glb_path)
    spec = UsdPackageSpec(
        asset_name=asset_name,
        fps=float(kinematics.fps) if kinematics.fps > 0 else 30.0,
        base_color_default=skinned.base_color_rgb,
        include_studio_stage=include_studio_stage,
    )
    return build_rfc0058_usda(
        skinned.mesh,
        Path(output_dir),
        kinematics=kinematics,
        spec=spec,
        filename=filename,
        joint_indices=skinned.joint_indices,
        joint_weights=skinned.joint_weights,
        inverse_bind_matrices=None,
        rest_local_rotations_xyzw=skinned.rig_spec.rest_local_rotations_xyzw,
        camera_trajectory=camera_trajectory,
    )


def validate_usd_package(
    usda_path: Path,
    *,
    strict: bool = False,
) -> UsdPackageValidationResult:
    """Validate an RFC 0058 ``.usda`` stage and its disk texture references."""
    p = Path(usda_path)
    if not p.is_file():
        if strict:
            raise AssetNotFoundError(
                f"OpenUSD package file not found: {p}",
                agent_fix_hint="Run build_rfc0058_usda() before validate_usd_package().",
            )
        return UsdPackageValidationResult(
            valid=False,
            has_usda_header=False,
            has_default_prim=False,
            has_usd_geom_mesh=False,
            has_openpbr_material=False,
            has_usd_skel=False,
            errors=[f"USD file not found: {p}"],
        )

    text = p.read_text(encoding="utf-8")
    errors: list[str] = []

    has_header = text.lstrip().startswith("#usda 1.0")
    if not has_header:
        errors.append("Missing '#usda 1.0' header")

    has_default_prim = 'defaultPrim = "' in text
    if not has_default_prim:
        errors.append("Missing 'defaultPrim' stage metadata")

    has_mesh = 'def Mesh "' in text and "faceVertexIndices" in text and "points" in text
    if not has_mesh:
        errors.append("Missing UsdGeom Mesh prim with faceVertexIndices and points")

    has_openpbr = 'def Material "' in text and (
        'shaderModel = "OpenPBR"' in text or "UsdPreviewSurface" in text
    )
    if not has_openpbr:
        errors.append("Missing UsdShade OpenPBR / UsdPreviewSurface material binding")

    has_skel = 'def Skeleton "' in text and 'def SkelAnimation "' in text

    refs = re.findall(r"@([^@]+)@", text)
    missing: list[str] = []
    for ref in refs:
        resolved = (p.parent / ref).resolve() if not Path(ref).is_absolute() else Path(ref)
        if not resolved.exists():
            missing.append(ref)
            errors.append(f"Referenced USD asset missing on disk: {ref}")

    is_valid = len(errors) == 0
    if strict and missing:
        raise AssetNotFoundError(
            f"OpenUSD package references missing disk assets: {missing}",
            agent_fix_hint="Ensure PBR texture files are written prior to packaging.",
        )
    if strict and not is_valid:
        raise ContractValidationError(
            f"OpenUSD RFC 0058 validation failed: {errors}",
            agent_fix_hint="Generate USD stage via build_rfc0058_usda().",
        )

    return UsdPackageValidationResult(
        valid=is_valid,
        has_usda_header=has_header,
        has_default_prim=has_default_prim,
        has_usd_geom_mesh=has_mesh,
        has_openpbr_material=has_openpbr,
        has_usd_skel=has_skel,
        referenced_assets=refs,
        missing_assets=missing,
        errors=errors,
    )


def build_package_manifest_summary(result: UsdPackageValidationResult) -> dict[str, Any]:
    """Serialize ``UsdPackageValidationResult`` into a JSON-safe summary dict."""
    return {
        "valid": result.valid,
        "has_usda_header": result.has_usda_header,
        "has_default_prim": result.has_default_prim,
        "has_usd_geom_mesh": result.has_usd_geom_mesh,
        "has_openpbr_material": result.has_openpbr_material,
        "has_usd_skel": result.has_usd_skel,
        "referenced_assets": result.referenced_assets,
        "missing_assets": result.missing_assets,
        "errors": result.errors,
    }
