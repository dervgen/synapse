"""RFC 0091 wearable material descriptors, Toksvig/wrinkle stats, and manifold body-skin templates."""

from __future__ import annotations

from typing import Any

import numpy as np

from synapse.bridge.aether_bridge import require_aether_geo
from synapse.errors import ContractValidationError
from synapse.recon._human_rig import (
    HUMANOID_SKELETON_SPEC,
    WEARABLE_SLOT_DEFAULTS,
    compute_rigid_humanoid_skinning,
)

# RFC 0091 MaterialCategory (0..18) canonical 19-class SSOT aligned 1:1 with aether/asset_ir/material_ir.h
MATERIAL_CATEGORY_NAMES: dict[int, str] = dict(
    enumerate(
        (
            "GenericDielectric",
            "Skin",
            "Eye",
            "Hair",
            "HosieryWeave",
            "SilkSatin",
            "Leather",
            "WoodVarnished",
            "MarbleStone",
            "PreciousMetal",
            "Gemstone",
            "EmissiveScreen",
            "Foliage",
            "NailKeratin",
            "CrystalQuartz",
            "KnitSweater",
            "LingerieLace",
            "NacreHornButton",
            "ScreenDisplay",
        )
    )
)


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
            tv = (
                float(cooked)
                if isinstance(cooked, (int, float, np.integer, np.floating))
                else float(np.mean(cooked))
            )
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

    wrinkle_slots = {
        "body_skin",
        "apparel_inner",
        "apparel_mid",
        "apparel_outer",
        "hosiery",
        "gloves",
    }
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
        gold = (0.92, 0.78, 0.38, 1.0)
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
            "brooch": (0.90, 0.76, 0.35, 1.0),
        }
        if slot_name in {
            "necklace",
            "bracelet_l",
            "bracelet_r",
            "anklet_l",
            "anklet_r",
            "earring_l",
            "earring_r",
            "ring",
        }:
            base_srgb = gold
        else:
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


def _make_gnm_udim_mat(
    name: str,
    tile: int,
    cat: int,
    base_rgba: list[float],
    roughness: float,
    *,
    alpha_mode: str = "OPAQUE",
    extras: dict[str, Any] | None = None,
    **opt_fields: Any,
) -> dict[str, Any]:
    mat: dict[str, Any] = {
        "name": name,
        "udim_tile": tile,
        "material_category": cat,
        "material_category_name": MATERIAL_CATEGORY_NAMES[cat],
        "base_color_factor": base_rgba,
        "metallic_factor": 0.0,
        "roughness_factor": roughness,
        "alpha_mode": alpha_mode,
        "extras": {"gnm_udim_tile": tile, **(extras or {})},
    }
    mat.update(opt_fields)
    return mat


def build_gnm_udim_material_descriptors(
    *,
    pbr_pack: Any = None,
    texture_rel_paths: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build 7 MaterialIR-v2 / glTF material descriptors for GNM UDIM tiles ``1001..1007``."""
    tex_paths = texture_rel_paths or {}
    skin_rough = (
        float(np.clip(float(np.mean(pbr_pack.roughness)), 0.22, 0.88))
        if pbr_pack is not None and hasattr(pbr_pack, "roughness")
        else 0.44
    )
    skin_extras: dict[str, Any] = {
        "gnm_component": "skin",
        "albedo_path": tex_paths.get("albedo", ""),
        "normal_path": tex_paths.get("normal", ""),
    }
    if pbr_pack is not None and hasattr(pbr_pack, "to_material_ir_v2_dict"):
        skin_extras["material_ir_v2"] = pbr_pack.to_material_ir_v2_dict(tex_paths)
    skin_mat = _make_gnm_udim_mat(
        "gnm_udim_1001_skin",
        1001,
        1,
        [0.80, 0.62, 0.52, 1.0],
        skin_rough,
        subsurface=1.0,
        extras=skin_extras,
    )

    def _eye_in(tile: int, side: str) -> dict[str, Any]:
        return _make_gnm_udim_mat(
            f"gnm_udim_{tile}_{side}_eye_interior",
            tile,
            2,
            [0.92, 0.90, 0.88, 1.0],
            0.32,
            extras={
                "gnm_component": f"{side}_eye_interior",
                "eye_role": "interior_iris_sclera",
                "iris_detail_path": tex_paths.get("iris_detail", ""),
            },
        )

    def _eye_ex(tile: int, side: str) -> dict[str, Any]:
        return _make_gnm_udim_mat(
            f"gnm_udim_{tile}_{side}_eye_exterior",
            tile,
            2,
            [1.0, 1.0, 1.0, 0.12],
            0.02,
            alpha_mode="BLEND",
            ior=1.376,
            extras={"gnm_component": f"{side}_eye_exterior", "eye_role": "exterior_cornea"},
        )

    teeth_gums = _make_gnm_udim_mat(
        "gnm_udim_1006_teeth_and_gums",
        1006,
        0,
        [0.92, 0.89, 0.82, 1.0],
        0.18,
        extras={"gnm_component": "teeth_and_gums", "oral_role": "teeth_enamel_gums", "coat": 0.80},
    )
    tongue = _make_gnm_udim_mat(
        "gnm_udim_1007_tongue",
        1007,
        1,
        [0.68, 0.30, 0.32, 1.0],
        0.22,
        subsurface=0.85,
        extras={"gnm_component": "tongue", "oral_role": "tongue_mucosa"},
    )
    return [
        skin_mat,
        _eye_in(1002, "left"),
        _eye_ex(1003, "left"),
        _eye_in(1004, "right"),
        _eye_ex(1005, "right"),
        teeth_gums,
        tongue,
    ]


def build_gnm_oral_split_materials(
    *,
    pbr_pack: Any = None,
    oral_subpack: Any = None,
    texture_rel_paths: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Build 8 GNM material descriptors splitting UDIM 1006 into enamel + gums & textured tongue."""
    base_7 = build_gnm_udim_material_descriptors(
        pbr_pack=pbr_pack, texture_rel_paths=texture_rel_paths
    )
    tex_paths = texture_rel_paths or {}
    enamel_rgb, gum_rgb, tongue_rgb = (
        [0.88, 0.85, 0.79, 1.0],
        [0.62, 0.29, 0.31, 1.0],
        [0.62, 0.28, 0.30, 1.0],
    )
    enamel_rough, gum_rough, tongue_rough = 0.14, 0.34, 0.42
    enamel_ior, enamel_coat, gum_sss, tongue_coat = 1.62, 0.85, 0.78, 0.55

    if oral_subpack is not None:
        for alb_attr, mask_attr, dst in (
            ("udim_1006_tooth_enamel_albedo", "udim_1006_tooth_enamel_mask", enamel_rgb),
            ("udim_1006_gum_mucosa_albedo", "udim_1006_gum_mucosa_mask", gum_rgb),
        ):
            if hasattr(oral_subpack, alb_attr) and hasattr(oral_subpack, mask_attr):
                m = np.asarray(getattr(oral_subpack, mask_attr), dtype=np.float64) > 0.5
                if np.any(m):
                    mc = np.mean(
                        np.asarray(getattr(oral_subpack, alb_attr), dtype=np.float64)[m], axis=0
                    )
                    dst[:3] = [float(mc[0]), float(mc[1]), float(mc[2])]
        if hasattr(oral_subpack, "udim_1007_tongue_albedo"):
            tg_c = np.mean(
                np.asarray(oral_subpack.udim_1007_tongue_albedo, dtype=np.float64).reshape(-1, 3),
                axis=0,
            )
            tongue_rgb = [float(tg_c[0]), float(tg_c[1]), float(tg_c[2]), 1.0]
        if hasattr(oral_subpack, "udim_1006_tooth_enamel_roughness"):
            enamel_rough = float(np.mean(oral_subpack.udim_1006_tooth_enamel_roughness))
        if hasattr(oral_subpack, "udim_1006_gum_mucosa_roughness"):
            gum_rough = float(np.mean(oral_subpack.udim_1006_gum_mucosa_roughness))
        if hasattr(oral_subpack, "udim_1007_tongue_roughness"):
            tongue_rough = float(np.mean(oral_subpack.udim_1007_tongue_roughness))
        enamel_ior = float(getattr(oral_subpack, "tooth_enamel_ior", enamel_ior))
        enamel_coat = float(getattr(oral_subpack, "tooth_enamel_coat", enamel_coat))
        gum_sss = float(getattr(oral_subpack, "gum_mucosa_subsurface", gum_sss))
        tongue_coat = float(getattr(oral_subpack, "tongue_saliva_coat", tongue_coat))

    teeth_enamel = _make_gnm_udim_mat(
        "gnm_udim_1006_teeth_enamel",
        1006,
        0,
        enamel_rgb,
        float(np.clip(enamel_rough, 0.06, 0.30)),
        ior=enamel_ior,
        coat=enamel_coat,
        extras={
            "gnm_component": "teeth_enamel",
            "oral_role": "oral_tooth_enamel",
            "ior": enamel_ior,
            "coat": enamel_coat,
            "albedo_path": tex_paths.get("oral_tooth_enamel_albedo", ""),
            "roughness_path": tex_paths.get("oral_tooth_enamel_roughness", ""),
        },
    )
    gum_mucosa = _make_gnm_udim_mat(
        "gnm_udim_1006_gum_mucosa",
        1006,
        1,
        gum_rgb,
        float(np.clip(gum_rough, 0.20, 0.55)),
        subsurface=gum_sss,
        extras={
            "gnm_component": "gum_mucosa",
            "oral_role": "oral_gum_mucosa",
            "subsurface": gum_sss,
            "albedo_path": tex_paths.get("oral_gum_mucosa_albedo", ""),
            "normal_path": tex_paths.get("oral_gum_mucosa_normal", ""),
        },
    )
    tongue_textured = _make_gnm_udim_mat(
        "gnm_udim_1007_tongue",
        1007,
        1,
        tongue_rgb,
        float(np.clip(tongue_rough, 0.20, 0.55)),
        subsurface=0.85,
        coat=tongue_coat,
        extras={
            "gnm_component": "tongue",
            "oral_role": "tongue_mucosa_papillae",
            "saliva_coat": tongue_coat,
            "has_papillae_micro_normal": True,
            "albedo_path": tex_paths.get("oral_tongue_albedo", ""),
            "normal_path": tex_paths.get("oral_tongue_normal", ""),
            "roughness_path": tex_paths.get("oral_tongue_roughness", ""),
            "wetness_path": tex_paths.get("oral_tongue_wetness", ""),
        },
    )
    return [*base_7[:5], teeth_enamel, gum_mucosa, tongue_textured]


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
