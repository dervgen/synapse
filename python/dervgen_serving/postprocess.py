"""Native @aether//geo & @aether//io post-processing bridge for dervgen_serving (RFC 0099 / RFC 0100).

Strictly adheres to INV-099-08 / INV-0100-01 / R-PY-01:
- All heavy mesh topology ops (optimize_reconstructed_mesh, remesh_quad_dominant,
  repair_manifold_for_print, compute_topology_stats) and multi-format exports
  (.glb/.fbx/.obj/.stl/.usdz) are delegated directly to the compiled C++20
  ``aether_geo`` cp312 extension.
- Never implements Python per-vertex / per-face fallback loops; fails closed if
  ``aether_geo`` is missing.
- Routes all 14 ``STUDIO_MODEL_PROFILES`` explicitly (7 mesh recipes + 7 non-mesh bypasses).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from synapse.recon.geometry.fauna_priors import (
    OpenSurfaceSealingViolationError,
    guard_fauna_open_surface_policy,
    resolve_fauna_open_surface_policy,
    resolve_fauna_topology_guide,
)

from dervgen_serving.studio_adapters import validate_finite_mesh

SUPPORTED_EXPORT_FORMATS: tuple[str, ...] = ("glb", "fbx", "obj", "stl", "usdz")
SUPPORTED_OPT_PRESETS: tuple[str, ...] = (
    "game_ready",
    "sculpt_quad",
    "print_watertight",
    "foliage_open",
    "lookdev_high",
)


class NativeGeometryBackendUnavailableError(RuntimeError):
    """Raised when the compiled C++20 aether_geo extension is unavailable (INV-099-08)."""

    error_code: str = "ERR_AETHER_GEO_UNAVAILABLE"


@dataclass(frozen=True)
class PostProcessConfig:
    """Configuration for RFC 0099 / RFC 0101 Studio mesh post-processing and multi-format export."""

    target_quads: int = 15000
    feature_angle_deg: float = 35.0
    repair_for_print: bool = True
    weld_epsilon_mm: float = 0.01
    export_formats: tuple[str, ...] = ("glb",)
    fauna_archetype: str | None = None
    body_length_m: float = 2.0
    enforce_x_symmetry: bool = True
    seal_boundary_holes: bool | None = None


@dataclass(frozen=True)
class StudioMeshOptRecipe:
    """RFC 0100 model-family routing recipe aligned 1:1 with ``STUDIO_MODEL_PROFILES``."""

    model_id: str
    route: str  # "mesh_opt" | "bypass_2d" | "bypass_texture" | "bypass_rig"
    default_policy: str = "auto"  # "auto" | "strict" | "open_surface_allowed"
    symmetry: str = "none"  # "none" | "auto_detect" | "force_axis_x"
    apply_uv_delight: bool = False
    hard_edge_angle_deg: float = 40.0
    preserve_open_boundaries: bool = False
    notes: str = ""


STUDIO_MESH_OPT_RECIPES: dict[str, StudioMeshOptRecipe] = {
    "trellis2": StudioMeshOptRecipe(
        model_id="trellis2",
        route="mesh_opt",
        default_policy="auto",
        symmetry="none",
        preserve_open_boundaries=True,
        notes="Respect OPEN_SURFACE_ALLOWED for foliage/thin shells; preserve PBR ORM + Opacity.",
    ),
    "trellis": StudioMeshOptRecipe(
        model_id="trellis",
        route="mesh_opt",
        default_policy="strict",
        symmetry="none",
        notes="26-direction interior shell culling + Taubin 1-pass + 2K Albedo/Normal/AO bake.",
    ),
    "hunyuan3d": StudioMeshOptRecipe(
        model_id="hunyuan3d",
        route="mesh_opt",
        default_policy="strict",
        symmetry="none",
        apply_uv_delight=True,
        notes="Bake unified UV BaseColor then run UV-space synapse.recon.delight shadow removal.",
    ),
    "triposg": StudioMeshOptRecipe(
        model_id="triposg",
        route="mesh_opt",
        default_policy="strict",
        symmetry="auto_detect",
        hard_edge_angle_deg=35.0,
        notes="35 deg hard-edge preservation + crease sharpening for hard-surface SDF-DiT meshes.",
    ),
    "instantmesh": StudioMeshOptRecipe(
        model_id="instantmesh",
        route="mesh_opt",
        default_policy="strict",
        symmetry="auto_detect",
        notes="Force UV unwrap and bake COLOR_0 vertex colors into 2K BaseColor + Normal + AO.",
    ),
    "dust3r_sam2": StudioMeshOptRecipe(
        model_id="dust3r_sam2",
        route="mesh_opt",
        default_policy="auto",
        symmetry="none",
        notes="PCA axis alignment + Y=0 grounding + debris culling + Taubin 2-pass + COLOR_0 bake.",
    ),
    "composable_human": StudioMeshOptRecipe(
        model_id="composable_human",
        route="mesh_opt",
        default_policy="strict",
        symmetry="force_axis_x",
        notes="Align X symmetry and preserve 18-part wearable/skeleton boundary integrity.",
    ),
    "flux": StudioMeshOptRecipe(
        model_id="flux",
        route="bypass_2d",
        notes="2D concept image generation; bypasses 3D MeshOpt-Pipe.",
    ),
    "mv_adapter_iclight": StudioMeshOptRecipe(
        model_id="mv_adapter_iclight",
        route="bypass_texture",
        notes="2D/multi-view relighting and retexturing; bypasses 3D geometry retopology.",
    ),
    "unirig": StudioMeshOptRecipe(
        model_id="unirig",
        route="bypass_rig",
        notes="Auto-rigging service; bypasses MeshOpt-Pipe (optional verify_deform_flow check).",
    ),
    "wan4_open": StudioMeshOptRecipe(
        model_id="wan4_open",
        route="bypass_video",
        notes="RFC 0116 self-hosted video/multiview frame synthesis; bypasses 3D MeshOpt-Pipe.",
    ),
    "diffusion_renderer": StudioMeshOptRecipe(
        model_id="diffusion_renderer",
        route="bypass_intrinsic",
        notes="RFC 0116 physical de-lighting & intrinsic PBR estimation; bypasses 3D MeshOpt-Pipe.",
    ),
    "gvhmr_motion": StudioMeshOptRecipe(
        model_id="gvhmr_motion",
        route="bypass_mocap",
        notes="RFC 0116 world-space skeletal motion extraction; bypasses 3D MeshOpt-Pipe.",
    ),
    "vdm_upscaler_8k": StudioMeshOptRecipe(
        model_id="vdm_upscaler_8k",
        route="bypass_upscale",
        notes="RFC 0116 8K displacement/VDM texture upscaler; bypasses 3D MeshOpt-Pipe.",
    ),
}


def get_studio_mesh_opt_recipe(model_id: str) -> StudioMeshOptRecipe:
    """Resolve the RFC 0100 optimization recipe for a ``STUDIO_MODEL_PROFILES`` model ID."""
    key = model_id.strip().lower()
    if key not in STUDIO_MESH_OPT_RECIPES:
        raise ValueError(
            f"Unknown Studio model_id {model_id!r}; expected one of {sorted(STUDIO_MESH_OPT_RECIPES)}"
        )
    return STUDIO_MESH_OPT_RECIPES[key]


def _load_aether_geo(backend: Any | None = None) -> Any:
    if backend is not None:
        return backend
    try:
        return importlib.import_module("aether_geo")
    except ImportError as exc:
        raise NativeGeometryBackendUnavailableError(
            "aether_geo cp312 native extension is required for RFC 0099/0100 geometry post-processing "
            "(INV-099-08 / INV-0100-01 / R-PY-01; pure-Python mesh loops are forbidden)"
        ) from exc


def apply_uv_space_delight(
    base_color_path: Path,
    normal_map_path: Path | None = None,
    *,
    output_path: Path | None = None,
    delight_fn: Any | None = None,
) -> Path | None:
    """Apply vectorized UV-space de-lighting on a single baked 2D BaseColor map.

    Avoids multi-view seam discontinuities by running ``synapse.recon.delight.delight``
    once in unified UV atlas space after high-to-low BVH baking.
    """
    if not base_color_path.is_file():
        return None
    try:
        from PIL import Image
    except ImportError:
        return None

    albedo_img = Image.open(base_color_path).convert("RGBA")
    albedo_rgba = np.asarray(albedo_img, dtype=np.uint8)
    albedo_rgb = albedo_rgba[..., :3]

    if normal_map_path is not None and normal_map_path.is_file():
        normal_rgb = np.asarray(Image.open(normal_map_path).convert("RGB"), dtype=np.float32)
        normal_vec = (normal_rgb / 255.0) * 2.0 - 1.0
    else:
        normal_vec = np.zeros_like(albedo_rgb, dtype=np.float32)
        normal_vec[..., 2] = 1.0

    if delight_fn is None:
        from synapse.recon.delight import delight as _delight

        delight_fn = _delight

    delit_rgb = np.asarray(delight_fn(albedo_rgb, normal_vec, albedo_rgb), dtype=np.uint8)
    out_rgba = np.concatenate([delit_rgb, albedo_rgba[..., 3:4]], axis=-1)
    dest = output_path or base_color_path.with_name(f"{base_color_path.stem}_delit.png")
    Image.fromarray(out_rgba, mode="RGBA").save(dest)
    return dest


def optimize_studio_mesh(
    input_path_or_bytes: str | Path | bytes,
    output_dir: Path,
    *,
    model_id: str,
    preset: str = "game_ready",
    policy: str | None = None,
    target_faces: int | None = None,
    texture_resolution: int = 2048,
    gutter_px: int = 8,
    export_formats: tuple[str, ...] = ("glb",),
    generate_lods: bool = True,
    enable_uv_delight: bool | None = None,
    fauna_archetype: str | None = None,
    body_length_m: float = 2.0,
    enforce_x_symmetry: bool = True,
    seal_boundary_holes: bool | None = None,
    backend: Any | None = None,
    delight_fn: Any | None = None,
) -> dict[str, Any]:
    """Run RFC 0100 / RFC 0101 MeshOpt-Pipe via native ``aether_geo`` using model-family routing."""
    recipe = get_studio_mesh_opt_recipe(model_id)
    if recipe.route != "mesh_opt":
        return {
            "bypassed": True,
            "route": recipe.route,
            "model_id": recipe.model_id,
            "reason": recipe.notes,
            "passed": True,
        }

    if preset not in SUPPORTED_OPT_PRESETS:
        raise ValueError(f"Unsupported optimization preset: {preset!r}")

    invalid_fmts = [f for f in export_formats if f.lower() not in SUPPORTED_EXPORT_FORMATS]
    if invalid_fmts:
        raise ValueError(f"Unsupported export formats: {invalid_fmts!r}")

    geo = _load_aether_geo(backend)

    fauna_policy: dict[str, Any] | None = None
    fauna_guide: dict[str, Any] | None = None
    if fauna_archetype is not None:
        fauna_policy = guard_fauna_open_surface_policy(
            fauna_archetype,
            policy=policy,
            preset=preset,
            seal_boundary_holes=seal_boundary_holes,
            backend=geo,
        )
        fauna_guide = resolve_fauna_topology_guide(
            fauna_archetype,
            body_length_m=body_length_m,
            enforce_x_symmetry=enforce_x_symmetry,
            target_quads=int(target_faces) if target_faces is not None else 20000,
            backend=geo,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    src = str(input_path_or_bytes) if isinstance(input_path_or_bytes, Path) else input_path_or_bytes

    if fauna_policy is not None and fauna_policy["requires_open_surface"]:
        effective_policy = "open_surface_allowed"
    else:
        effective_policy = policy or recipe.default_policy

    report = dict(
        geo.optimize_reconstructed_mesh(
            src,
            str(output_dir),
            preset=preset,
            family_hint=recipe.model_id,
            policy=effective_policy,
            target_faces=target_faces,
            texture_resolution=int(texture_resolution),
            gutter_px=int(gutter_px),
            export_formats=[f.lower() for f in export_formats],
            generate_lods=bool(generate_lods),
        )
    )
    report["bypassed"] = False
    report["route"] = recipe.route
    report["recipe_symmetry"] = recipe.symmetry
    if fauna_policy is not None and fauna_guide is not None:
        report["effective_policy"] = effective_policy
        report["fauna_archetype"] = fauna_policy["archetype"]
        report["fauna_open_surface_policy"] = fauna_policy
        report["fauna_topology_guide"] = fauna_guide
        report["topology_guide_spec"] = fauna_guide
        report["seal_boundary_holes"] = bool(fauna_policy["seal_boundary_holes"])

    should_delight = recipe.apply_uv_delight if enable_uv_delight is None else enable_uv_delight
    baked_maps = dict(report.get("baked_maps") or {})
    uv_delight_applied = False
    if should_delight and "base_color" in baked_maps:
        base_path = Path(baked_maps["base_color"])
        normal_path = Path(baked_maps["tangent_normal"]) if "tangent_normal" in baked_maps else None
        delit_path = apply_uv_space_delight(base_path, normal_path, delight_fn=delight_fn)
        if delit_path is not None:
            baked_maps["base_color_delit"] = str(delit_path)
            report["baked_maps"] = baked_maps
            uv_delight_applied = True
    report["uv_delight_applied"] = uv_delight_applied
    return report


def postprocess_and_export_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_dir: Path,
    stem: str,
    *,
    config: PostProcessConfig | None = None,
    backend: Any | None = None,
) -> dict[str, Any]:
    """Run native @aether//geo remesh + manifold repair + multi-format export (RFC 0099 / RFC 0101)."""
    cfg = config or PostProcessConfig()
    verts = np.asarray(vertices, dtype=np.float32)
    tris = np.asarray(faces, dtype=np.int32)
    validate_finite_mesh(verts, tris)

    invalid_fmts = [f for f in cfg.export_formats if f.lower() not in SUPPORTED_EXPORT_FORMATS]
    if invalid_fmts:
        raise ValueError(f"Unsupported export format: {invalid_fmts[0]!r}")

    geo = _load_aether_geo(backend)

    fauna_policy: dict[str, Any] | None = None
    fauna_guide: dict[str, Any] | None = None
    if cfg.fauna_archetype is not None:
        fauna_policy = guard_fauna_open_surface_policy(
            cfg.fauna_archetype,
            repair_for_print=cfg.repair_for_print,
            seal_boundary_holes=cfg.seal_boundary_holes,
            backend=geo,
        )
        fauna_guide = resolve_fauna_topology_guide(
            cfg.fauna_archetype,
            body_length_m=cfg.body_length_m,
            enforce_x_symmetry=cfg.enforce_x_symmetry,
            target_quads=cfg.target_quads,
            backend=geo,
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    cur_v, cur_f = verts, tris
    repaired_stats: dict[str, Any] = {}
    if cfg.repair_for_print:
        rep = geo.repair_manifold_for_print(cur_v, cur_f, weld_epsilon_mm=cfg.weld_epsilon_mm)
        cur_v = np.asarray(rep["vertices"], dtype=np.float32)
        cur_f = np.asarray(rep["faces"], dtype=np.int32)
        repaired_stats = {
            "is_manifold": bool(rep["is_manifold"]),
            "is_watertight": bool(rep["is_watertight"]),
            "non_manifold_edges": int(rep["non_manifold_edges"]),
        }

    effective_feature_angle = (
        float(fauna_guide["feature_angle_deg"])
        if fauna_guide is not None and cfg.feature_angle_deg == 35.0
        else cfg.feature_angle_deg
    )
    remeshed = geo.remesh_quad_dominant(
        cur_v,
        cur_f,
        target_quads=cfg.target_quads,
        feature_angle_deg=effective_feature_angle,
    )
    out_v = np.asarray(remeshed["vertices"], dtype=np.float32)
    out_f = np.asarray(remeshed["faces"], dtype=np.int32)
    stats = geo.compute_topology_stats(out_v, out_f)

    forbid_watertight = bool(fauna_policy is not None and fauna_policy["requires_open_surface"])

    def _export_one(fmt: str) -> tuple[str, str]:
        ext = fmt.lower()
        dest = output_dir / f"{stem}.{ext}"
        geo.export_mesh_multi_format(
            str(dest),
            out_v,
            out_f,
            require_watertight_stl=(
                ext == "stl" and cfg.repair_for_print and not forbid_watertight
            ),
        )
        return ext, str(dest)

    exported = dict(_export_one(fmt) for fmt in cfg.export_formats)

    result: dict[str, Any] = {
        "exported_files": exported,
        "quad_ratio": float(remeshed.get("quad_ratio", 0.0)),
        "total_polygons": int(remeshed.get("total_polygons", len(out_f))),
        "repair": repaired_stats,
        "topology_stats": dict(stats),
    }
    if fauna_policy is not None and fauna_guide is not None:
        result["fauna_archetype"] = fauna_policy["archetype"]
        result["fauna_open_surface_policy"] = fauna_policy
        result["fauna_topology_guide"] = fauna_guide
        result["topology_guide_spec"] = fauna_guide
        result["seal_boundary_holes"] = bool(fauna_policy["seal_boundary_holes"])
    return result


__all__ = [
    "STUDIO_MESH_OPT_RECIPES",
    "SUPPORTED_EXPORT_FORMATS",
    "SUPPORTED_OPT_PRESETS",
    "NativeGeometryBackendUnavailableError",
    "OpenSurfaceSealingViolationError",
    "PostProcessConfig",
    "StudioMeshOptRecipe",
    "apply_uv_space_delight",
    "get_studio_mesh_opt_recipe",
    "optimize_studio_mesh",
    "postprocess_and_export_mesh",
    "resolve_fauna_open_surface_policy",
    "resolve_fauna_topology_guide",
]
