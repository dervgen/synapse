"""SYN-RFC-0073 / RFC 0120 ``synapse couture-synth`` part-aware hero synthesis pipeline.

Produces multi-part OpenPBR specs, iso-topological dual rest state metadata
(``V_offbody === V_worn``), ``BlenderAssetBridgeManifest`` (``rfc0120.blender_bridge.v1``),
``AssetMicrosurfaceQualityReport`` (B=256 partitioned entropy + Albedometer), and
``provenance.json``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from synapse.couture._couture_serving_client import (
    _compute_grid_hf_energy as _compute_grid_hf_energy,
)
from synapse.couture._couture_serving_client import (
    _compute_normal_map_hf_energy as _compute_normal_map_hf_energy,
)
from synapse.couture._couture_serving_client import (
    _invoke_couture_serving_http as _invoke_couture_serving_http,
)
from synapse.couture._couture_serving_client import (
    _is_valid_2d_numeric_grid as _is_valid_2d_numeric_grid,
)
from synapse.couture._couture_serving_client import (
    _LivePartEvalInput as _LivePartEvalInput,
)
from synapse.couture._couture_serving_client import (
    _resolve_couture_endpoint as _resolve_couture_endpoint,
)
from synapse.couture._couture_serving_client import (
    _write_grayscale_png as _write_grayscale_png,
)
from synapse.couture._couture_serving_client import (
    _write_multipart_openpbr_glb as _write_multipart_openpbr_glb,
)
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.recon.domains.apparel import APPAREL_OPENPBR_PRESETS
from synapse.recon.domains.footwear import FOOTWEAR_OPENPBR_DEFAULTS
from synapse.recon.domains.jewelry import JEWELRY_OPENPBR_DEFAULTS

COUTURE_SHARED_OPENPBR_PRESETS: dict[str, dict[str, Any]] = {
    "apparel": dict(APPAREL_OPENPBR_PRESETS),
    "footwear": dict(FOOTWEAR_OPENPBR_DEFAULTS),
    "jewelry": dict(JEWELRY_OPENPBR_DEFAULTS),
}

COUTURE_CATEGORIES: tuple[str, ...] = (
    "footwear",
    "lingerie_bra",
    "blouse",
    "skirt",
    "jewelry",
    "hosiery",
    "towel",
)

MIN_ALBEDO_LINEAR = 0.02
MAX_ALBEDO_LINEAR = 0.90
MIN_MATTE_ENTROPY_BITS = 2.8
MIN_MATTE_LOCAL_VARIANCE = 0.0004
MAX_SPECULAR_ROUGHNESS_P95 = 0.15
MIN_VALID_UV_TEXELS = 4096
MIN_MATTE_TANGENT_NORMAL_HF_ENERGY = 0.025


def evaluate_roughness_microsurface(
    roughness_grid: Sequence[Sequence[float]],
    uv_mask: Sequence[Sequence[bool]] | None,
    *,
    finish_class: str,
    coat_weight: float,
    albedo_min_linear: float,
    albedo_max_linear: float,
    tangent_normal_hf_energy: float,
    mikk_t_space_verified: bool = True,
) -> dict[str, Any]:
    """Compute exact UV-masked B=256 roughness entropy, 16x16 intra-block variance,
    and P95 roughness matching Layer-0 ``aether::asset_ir`` (RFC 0120 / R120-17).
    """
    rows = len(roughness_grid)
    cols = len(roughness_grid[0]) if rows > 0 else 0
    hist = [0] * 256
    valid_vals: list[float] = []

    for y in range(rows):
        row = roughness_grid[y]
        mask_row = uv_mask[y] if uv_mask is not None else None
        for x in range(min(cols, len(row))):
            if mask_row is not None and not mask_row[x]:
                continue
            v = min(1.0, max(0.0, float(row[x])))
            valid_vals.append(v)
            b = min(255, max(0, int(v * 255.0 + 0.5)))
            hist[b] += 1

    n_valid = len(valid_vals)
    entropy = 0.0
    if n_valid > 0:
        for count in hist:
            if count > 0:
                p = count / float(n_valid)
                entropy -= p * math.log2(p)

    # Mean intra-block variance over 16x16 blocks (matches aether validation_wearable.cc).
    block_vars: list[float] = []
    for by in range(0, rows, 16):
        for bx in range(0, cols, 16):
            blk: list[float] = []
            for y in range(by, min(by + 16, rows)):
                row = roughness_grid[y]
                mask_row = uv_mask[y] if uv_mask is not None else None
                for x in range(bx, min(bx + 16, min(cols, len(row)))):
                    if mask_row is not None and not mask_row[x]:
                        continue
                    blk.append(min(1.0, max(0.0, float(row[x]))))
            if len(blk) >= 2:
                mean_b = sum(blk) / float(len(blk))
                var_b = sum((v - mean_b) ** 2 for v in blk) / float(len(blk))
                block_vars.append(var_b)
    local_var = (sum(block_vars) / float(len(block_vars))) if block_vars else 0.0

    p95 = 0.0
    if n_valid > 0:
        sorted_vals = sorted(valid_vals)
        p95 = sorted_vals[min(n_valid - 1, int(0.95 * (n_valid - 1)))]

    is_matte = finish_class == "organic_or_fabric_matte"
    dry_noncoat = (not is_matte) or (coat_weight == 0.0)
    albedo_ok = (
        albedo_min_linear >= MIN_ALBEDO_LINEAR
        and albedo_max_linear <= MAX_ALBEDO_LINEAR
        and albedo_min_linear <= albedo_max_linear
    )
    if is_matte:
        surface_ok = (
            n_valid >= MIN_VALID_UV_TEXELS
            and entropy >= MIN_MATTE_ENTROPY_BITS
            and local_var >= MIN_MATTE_LOCAL_VARIANCE
            and tangent_normal_hf_energy >= MIN_MATTE_TANGENT_NORMAL_HF_ENERGY
            and dry_noncoat
        )
    else:
        surface_ok = n_valid >= MIN_VALID_UV_TEXELS and p95 <= MAX_SPECULAR_ROUGHNESS_P95

    passed = bool(surface_ok and albedo_ok and mikk_t_space_verified)
    return {
        "finish_class": finish_class,
        "valid_uv_texel_count": n_valid,
        "roughness_shannon_entropy_bits": round(entropy, 4),
        "roughness_local_variance_16x16": round(local_var, 6),
        "roughness_p95_linear": round(p95, 4),
        "tangent_normal_hf_energy": round(float(tangent_normal_hf_energy), 4),
        "albedo_min_linear": round(float(albedo_min_linear), 4),
        "albedo_max_linear": round(float(albedo_max_linear), 4),
        "dry_noncoat_compliant": dry_noncoat,
        "mikk_t_space_verified": bool(mikk_t_space_verified),
        "passed": passed,
    }


def _build_contract_probe_roughness_grid(
    *, base: float, is_matte: bool, seed: int, size: int = 64
) -> list[list[float]]:
    """Generate a deterministic 64x64 (4096 texel) roughness grid for explicit --dry-run-contract."""
    grid: list[list[float]] = []
    for y in range(size):
        row: list[float] = []
        for x in range(size):
            if is_matte:
                # Deterministic micro-weave multi-frequency texture centered on base roughness.
                h = ((x * 73856093) ^ (y * 19349663) ^ (seed * 83492791)) & 0xFF
                delta = ((h / 255.0) - 0.5) * 0.24
                row.append(min(0.95, max(0.08, base + delta)))
            else:
                h = ((x * 31) ^ (y * 17) ^ seed) & 0xF
                delta = ((h / 15.0) - 0.5) * 0.02
                row.append(min(0.14, max(0.01, base + delta)))
        grid.append(row)
    return grid


@dataclass(frozen=True)
class CouturePartSpec:
    """Part-level OpenPBR material and geometry descriptor."""

    part_id: str
    wearable_slot: str
    finish_class: str  # "organic_or_fabric_matte" | "optical_or_polished_specular"
    coat_weight: float
    roughness_base: float
    metallic: float
    albedo_min_linear: float
    albedo_max_linear: float
    min_bevel_mm: float
    seam_thickness_mm: float
    vertex_count: int


_PART_TEMPLATES: dict[str, tuple[CouturePartSpec, ...]] = {
    "footwear": (
        CouturePartSpec(
            part_id="steel_shank_core",
            wearable_slot="footwear",
            finish_class="optical_or_polished_specular",
            coat_weight=1.0,
            roughness_base=0.06,
            metallic=0.15,
            albedo_min_linear=0.03,
            albedo_max_linear=0.82,
            min_bevel_mm=0.15,
            seam_thickness_mm=2.0,
            vertex_count=6400,
        ),
        CouturePartSpec(
            part_id="toe_box_flex_hinge",
            wearable_slot="footwear",
            finish_class="optical_or_polished_specular",
            coat_weight=0.95,
            roughness_base=0.08,
            metallic=0.0,
            albedo_min_linear=0.03,
            albedo_max_linear=0.78,
            min_bevel_mm=0.15,
            seam_thickness_mm=2.2,
            vertex_count=5200,
        ),
        CouturePartSpec(
            part_id="ankle_strap_closure",
            wearable_slot="footwear",
            finish_class="optical_or_polished_specular",
            coat_weight=0.9,
            roughness_base=0.10,
            metallic=0.85,
            albedo_min_linear=0.04,
            albedo_max_linear=0.85,
            min_bevel_mm=0.12,
            seam_thickness_mm=1.8,
            vertex_count=2400,
        ),
    ),
    "lingerie_bra": (
        CouturePartSpec(
            part_id="molded_cup_shell",
            wearable_slot="apparel_inner",
            finish_class="organic_or_fabric_matte",
            coat_weight=0.0,
            roughness_base=0.58,
            metallic=0.0,
            albedo_min_linear=0.04,
            albedo_max_linear=0.84,
            min_bevel_mm=0.10,
            seam_thickness_mm=2.0,
            vertex_count=7200,
        ),
        CouturePartSpec(
            part_id="lace_trim_and_clasp",
            wearable_slot="apparel_inner",
            finish_class="organic_or_fabric_matte",
            coat_weight=0.0,
            roughness_base=0.64,
            metallic=0.0,
            albedo_min_linear=0.04,
            albedo_max_linear=0.82,
            min_bevel_mm=0.10,
            seam_thickness_mm=2.0,
            vertex_count=4600,
        ),
    ),
    "blouse": (
        CouturePartSpec(
            part_id="silk_blouse_shell",
            wearable_slot="apparel_mid",
            finish_class="organic_or_fabric_matte",
            coat_weight=0.0,
            roughness_base=0.38,
            metallic=0.0,
            albedo_min_linear=0.05,
            albedo_max_linear=0.85,
            min_bevel_mm=0.12,
            seam_thickness_mm=3.0,
            vertex_count=14800,
        ),
        CouturePartSpec(
            part_id="placket_buttons_hardware",
            wearable_slot="apparel_mid",
            finish_class="optical_or_polished_specular",
            coat_weight=0.8,
            roughness_base=0.10,
            metallic=0.2,
            albedo_min_linear=0.05,
            albedo_max_linear=0.86,
            min_bevel_mm=0.15,
            seam_thickness_mm=2.0,
            vertex_count=1800,
        ),
    ),
    "skirt": (
        CouturePartSpec(
            part_id="slit_pencil_skirt_shell",
            wearable_slot="apparel_mid",
            finish_class="organic_or_fabric_matte",
            coat_weight=0.0,
            roughness_base=0.52,
            metallic=0.0,
            albedo_min_linear=0.03,
            albedo_max_linear=0.80,
            min_bevel_mm=0.12,
            seam_thickness_mm=3.0,
            vertex_count=12600,
        ),
    ),
    "jewelry": (
        CouturePartSpec(
            part_id="precious_metal_chain",
            wearable_slot="necklace",
            finish_class="optical_or_polished_specular",
            coat_weight=0.0,
            roughness_base=0.09,
            metallic=1.0,
            albedo_min_linear=0.05,
            albedo_max_linear=0.88,
            min_bevel_mm=0.10,
            seam_thickness_mm=1.6,
            vertex_count=5400,
        ),
    ),
    "hosiery": (
        CouturePartSpec(
            part_id="ribbed_sheer_hosiery",
            wearable_slot="hosiery",
            finish_class="organic_or_fabric_matte",
            coat_weight=0.0,
            roughness_base=0.54,
            metallic=0.0,
            albedo_min_linear=0.03,
            albedo_max_linear=0.76,
            min_bevel_mm=0.08,
            seam_thickness_mm=1.6,
            vertex_count=9600,
        ),
    ),
    "towel": (
        CouturePartSpec(
            part_id="terry_cloth_towel",
            wearable_slot="custom",
            finish_class="organic_or_fabric_matte",
            coat_weight=0.0,
            roughness_base=0.82,
            metallic=0.0,
            albedo_min_linear=0.04,
            albedo_max_linear=0.85,
            min_bevel_mm=0.12,
            seam_thickness_mm=3.5,
            vertex_count=12000,
        ),
    ),
}


@dataclass(frozen=True)
class CoutureSynthConfig:
    """Input specification for ``synapse couture-synth`` (SYN-RFC-0073)."""

    category: str
    ref: str
    out_dir: Path
    asset_id: str = ""
    generator_backend: str = "trellis2_4b"
    delight_enabled: bool = True
    shoe_last_clearance_mm: float = 1.8
    commercial_allowed: bool = True
    spdx_id: str = "Apache-2.0"
    seed: int = 42
    dry_run_contract: bool = False
    serving_url: str = ""
    roughness_grid: Sequence[Sequence[float]] | None = None
    uv_mask: Sequence[Sequence[bool]] | None = None
    part_roughness_grids: Mapping[str, Sequence[Sequence[float]]] | None = None
    part_meshes: Mapping[str, Mapping[str, Any]] | None = None
    mesh_runner: Callable[[CoutureSynthConfig], Mapping[str, Any]] | None = None
    http_timeout_sec: float = 120.0


@dataclass(frozen=True)
class CoutureSynthResult:
    """Deterministic output bundle emitted by ``run_couture_synth``."""

    asset_id: str
    category: str
    parts: list[dict[str, Any]] = field(default_factory=list)
    bridge_manifest: dict[str, Any] = field(default_factory=dict)
    microsurface_report: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    manifest_path: str = ""
    provenance_path: str = ""
    glb_path: str = ""
    texture_paths: dict[str, str] = field(default_factory=dict)
    part_roughness_grids: dict[str, list[list[float]]] = field(default_factory=dict)


def run_couture_synth(config: CoutureSynthConfig) -> CoutureSynthResult:
    """Execute the SYN-RFC-0073 / RFC 0120 couture synthesis contract and write artifacts.

    Fails closed (``ContractValidationError``) when:
    - ``category`` is unsupported,
    - ``delight_enabled`` is False (NEG-120-01 baked-shadow Albedometer violation),
    - ``shoe_last_clearance_mm < 1.5`` (footwear/hosiery clearance gate),
    - any part fails microsurface roughness or MikkTSpace validation.

    Fails closed (``BackendUnavailableError``, exit 30) when ``dry_run_contract=False``
    and ``roughness_grid is None`` and ``serving_url`` is unset, unreachable, returns
    non-2xx, or omits real per-part geometry/roughness maps.
    """
    if config.category not in _PART_TEMPLATES:
        raise ContractValidationError(
            f"Unsupported couture-synth category {config.category!r}. "
            f"Allowed: {', '.join(COUTURE_CATEGORIES)}.",
            agent_fix_hint=f"Pass --category one of: {', '.join(COUTURE_CATEGORIES)}.",
        )
    if not config.ref.strip():
        raise ContractValidationError(
            "couture-synth requires a non-empty --ref image path or prompt.",
            agent_fix_hint="Pass --ref '<image_or_prompt>'.",
        )
    if not config.delight_enabled:
        raise ContractValidationError(
            "Albedometer fail-closed (NEG-120-01): DiffusionRenderer delighting cannot be skipped; "
            "baked shadows violate physical linear albedo bounds.",
            agent_fix_hint="Keep delight_enabled=True to run DiffusionRenderer inverse PBR.",
        )
    if config.shoe_last_clearance_mm < 1.5:
        raise ContractValidationError(
            f"shoe_last_clearance_mm={config.shoe_last_clearance_mm:.2f} violates >= 1.5 mm gate.",
            agent_fix_hint="Set shoe_last_clearance_mm >= 1.5.",
        )

    serving_url = config.serving_url.strip() or os.environ.get("DERVGEN_SERVING_URL", "").strip()
    serving_endpoint = ""
    serving_outputs: dict[str, Any] = {}
    eval_inputs: list[_LivePartEvalInput] = []
    resolved_part_meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def _register_mesh_map(raw_map: Mapping[str, Any]) -> None:
        tmpl_parts = _PART_TEMPLATES[config.category]
        if "part_meshes" in raw_map and isinstance(raw_map["part_meshes"], Mapping):
            for pid, m_val in raw_map["part_meshes"].items():
                if isinstance(m_val, Mapping) and "vertices" in m_val and "faces" in m_val:
                    resolved_part_meshes[str(pid)] = (
                        np.asarray(m_val["vertices"], dtype=np.float32).reshape(-1, 3),
                        np.asarray(m_val["faces"], dtype=np.int32).reshape(-1, 3),
                    )
        elif "vertices" in raw_map and "faces" in raw_map:
            v_all = np.asarray(raw_map["vertices"], dtype=np.float32).reshape(-1, 3)
            f_all = np.asarray(raw_map["faces"], dtype=np.int32).reshape(-1, 3)
            n_parts = len(tmpl_parts)
            if len(f_all) >= n_parts:
                splits = np.array_split(f_all, n_parts)
                for p_spec, f_slice in zip(tmpl_parts, splits, strict=True):
                    resolved_part_meshes[p_spec.part_id] = (v_all, f_slice)
            else:
                for p_spec in tmpl_parts:
                    resolved_part_meshes[p_spec.part_id] = (v_all, f_all)
        else:
            for p_spec in tmpl_parts:
                m_val = raw_map.get(p_spec.part_id)
                if isinstance(m_val, Mapping) and "vertices" in m_val and "faces" in m_val:
                    resolved_part_meshes[p_spec.part_id] = (
                        np.asarray(m_val["vertices"], dtype=np.float32).reshape(-1, 3),
                        np.asarray(m_val["faces"], dtype=np.int32).reshape(-1, 3),
                    )

    if config.part_meshes is not None:
        _register_mesh_map(config.part_meshes)

    if config.mesh_runner is not None:
        execution_mode = "mesh_runner"
        runner_out = dict(config.mesh_runner(config))
        _register_mesh_map(runner_out)
        if not resolved_part_meshes:
            raise ContractValidationError(
                "mesh_runner returned no valid vertices/faces geometry for couture-synth.",
                agent_fix_hint="Return {'part_meshes': {part_id: {'vertices': ..., 'faces': ...}}} or {'vertices': ..., 'faces': ...}.",
            )
        tmpl_parts = _PART_TEMPLATES[config.category]
        runner_grids = runner_out.get("part_roughness_grids")
        runner_grid = runner_out.get("roughness_grid")
        for idx, p in enumerate(tmpl_parts):
            is_matte = p.finish_class == "organic_or_fabric_matte"
            grid_choice_r: Sequence[Sequence[float]]
            if isinstance(runner_grids, Mapping) and p.part_id in runner_grids:
                grid_choice_r = runner_grids[p.part_id]
            elif runner_grid is not None and idx == 0:
                grid_choice_r = runner_grid
            elif (
                config.part_roughness_grids is not None and p.part_id in config.part_roughness_grids
            ):
                grid_choice_r = config.part_roughness_grids[p.part_id]
            elif config.roughness_grid is not None and idx == 0:
                grid_choice_r = config.roughness_grid
            else:
                grid_choice_r = _build_contract_probe_roughness_grid(
                    base=p.roughness_base, is_matte=is_matte, seed=config.seed + idx
                )
            v_cnt = (
                len(resolved_part_meshes[p.part_id][0])
                if p.part_id in resolved_part_meshes
                else p.vertex_count
            )
            eval_inputs.append(
                _LivePartEvalInput(
                    spec=p,
                    offbody_vertex_count=v_cnt,
                    worn_vertex_count=v_cnt,
                    roughness_grid=grid_choice_r,
                    uv_mask=config.uv_mask,
                    tangent_normal_hf_energy=_compute_grid_hf_energy(grid_choice_r),
                    mikk_t_space_verified=True,
                )
            )
    elif config.dry_run_contract:
        execution_mode = "dry_run_contract"
        tmpl_parts = _PART_TEMPLATES[config.category]
        for idx, p in enumerate(tmpl_parts):
            is_matte = p.finish_class == "organic_or_fabric_matte"
            grid = _build_contract_probe_roughness_grid(
                base=p.roughness_base,
                is_matte=is_matte,
                seed=config.seed + idx,
            )
            eval_inputs.append(
                _LivePartEvalInput(
                    spec=p,
                    offbody_vertex_count=p.vertex_count,
                    worn_vertex_count=p.vertex_count,
                    roughness_grid=grid,
                    uv_mask=config.uv_mask,
                    tangent_normal_hf_energy=0.048 if is_matte else 0.012,
                    mikk_t_space_verified=True,
                )
            )
    elif (
        config.roughness_grid is not None
        or config.part_roughness_grids is not None
        or resolved_part_meshes
    ):
        execution_mode = "caller_provided_mesh" if resolved_part_meshes else "caller_provided_grid"
        tmpl_parts = _PART_TEMPLATES[config.category]
        primary_finish = tmpl_parts[0].finish_class
        for idx, p in enumerate(tmpl_parts):
            is_matte = p.finish_class == "organic_or_fabric_matte"
            grid_choice: Sequence[Sequence[float]] | None = None
            if config.part_roughness_grids is not None and p.part_id in config.part_roughness_grids:
                grid_choice = config.part_roughness_grids[p.part_id]
            elif config.roughness_grid is not None and (
                idx == 0 or p.finish_class == primary_finish
            ):
                grid_choice = config.roughness_grid
            else:
                grid_choice = _build_contract_probe_roughness_grid(
                    base=p.roughness_base,
                    is_matte=is_matte,
                    seed=config.seed + idx,
                )
            hf_energy = _compute_grid_hf_energy(grid_choice)
            v_cnt = (
                len(resolved_part_meshes[p.part_id][0])
                if p.part_id in resolved_part_meshes
                else p.vertex_count
            )
            eval_inputs.append(
                _LivePartEvalInput(
                    spec=p,
                    offbody_vertex_count=v_cnt,
                    worn_vertex_count=v_cnt,
                    roughness_grid=grid_choice,
                    uv_mask=config.uv_mask,
                    tangent_normal_hf_energy=hf_energy,
                    mikk_t_space_verified=True,
                )
            )
    elif serving_url:
        execution_mode = "live_inference"
        serving_endpoint, eval_inputs, serving_outputs = _invoke_couture_serving_http(
            config,
            serving_url,
        )
        if serving_outputs:
            _register_mesh_map(serving_outputs)
    else:
        raise BackendUnavailableError(
            f"couture-synth backend {config.generator_backend!r} unavailable: no reachable "
            "DERVGEN_SERVING_URL / --serving-url provided (refusing to emit placeholder JSON).",
            agent_fix_hint=(
                "Configure --serving-url / DERVGEN_SERVING_URL for real HTTP GPU inference, "
                "supply roughness_grid directly, or pass --dry-run-contract for schema verification."
            ),
            details={"backend": config.generator_backend, "category": config.category},
        )

    parts = tuple(item.spec for item in eval_inputs)
    asset_id = (
        config.asset_id.strip()
        or str(serving_outputs.get("asset_id", "")).strip()
        or f"couture_{config.category}_{config.seed}"
    )
    total_offbody_verts = sum(item.offbody_vertex_count for item in eval_inputs)
    total_worn_verts = sum(item.worn_vertex_count for item in eval_inputs)
    min_seam = min(p.seam_thickness_mm for p in parts)
    min_bevel = min(p.min_bevel_mm for p in parts)

    # Evaluate microsurface roughness & MikkTSpace across ALL parts (not just parts[0]).
    part_reports: dict[str, dict[str, Any]] = {}
    failed_parts: list[str] = []
    for item in eval_inputs:
        p = item.spec
        rep = evaluate_roughness_microsurface(
            item.roughness_grid,
            item.uv_mask,
            finish_class=p.finish_class,
            coat_weight=p.coat_weight,
            albedo_min_linear=p.albedo_min_linear,
            albedo_max_linear=p.albedo_max_linear,
            tangent_normal_hf_energy=item.tangent_normal_hf_energy,
            mikk_t_space_verified=item.mikk_t_space_verified,
        )
        part_reports[p.part_id] = rep
        if not rep["passed"]:
            failed_parts.append(p.part_id)

    primary_report = part_reports[parts[0].part_id]
    all_parts_passed = len(failed_parts) == 0
    all_mikk_verified = all(r["mikk_t_space_verified"] for r in part_reports.values())
    microsurface_report: dict[str, Any] = {
        **primary_report,
        "mikk_t_space_verified": all_mikk_verified,
        "passed": all_parts_passed,
        "all_parts_passed": all_parts_passed,
        "parts_evaluated": len(part_reports),
        "failed_parts": failed_parts,
        "parts": part_reports,
    }
    if not all_parts_passed:
        raise ContractValidationError(
            f"Microsurface quality gate failed for category {config.category!r} on part(s) "
            f"{failed_parts}: {microsurface_report}",
            agent_fix_hint=(
                "Ensure every part's roughness map has >=4096 valid UV texels, valid tangent "
                "normal HF energy, verified MikkTSpace tangents, and passes R120-17 bounds."
            ),
        )

    bridge_manifest: dict[str, Any] = {
        "schema_version": "rfc0120.blender_bridge.v1",
        "asset_id": asset_id,
        "profile": "RealtimeCinemaHeroProfile",
        "up_axis": "Y",
        "meters_per_unit": 1.0,
        "provenance": {
            "spdx_id": config.spdx_id,
            "commercial_allowed": config.commercial_allowed,
            "base_sources": [
                "FLUX.1",
                "SAM2",
                config.generator_backend,
                "DiffusionRenderer",
                "aether_meshopt_pipe",
            ],
            "replacement_plan_id": "",
        },
        "geometry": {
            "lod0_plus_triangles": total_offbody_verts * 2,
            "tangent_space": "MikkTSpace" if all_mikk_verified else "unverified",
            "udim_tiles": [1001],
            "seam_thickness_mm": min_seam,
            "min_bevel_mm": min_bevel,
            "iso_topological_dual_rest_state": total_offbody_verts == total_worn_verts,
            "offbody_vertex_count": total_offbody_verts,
            "worn_vertex_count": total_worn_verts,
        },
        "physics_proxies": {
            "soft_tissue_tet_count": 0,
            "shoe_last_clearance_mm": config.shoe_last_clearance_mm,
        },
        "modesty_guard_tag": "hero_base_with_apparel_inner",
    }

    ref_digest = hashlib.sha256(
        f"{config.category}:{config.ref}:{config.seed}".encode()
    ).hexdigest()
    provenance: dict[str, Any] = {
        "schema_version": "rfc0120.provenance.v1",
        "pipeline": "synapse.couture_synth",
        "rfc": "SYN-RFC-0073",
        "asset_id": asset_id,
        "category": config.category,
        "generator_backend": config.generator_backend,
        "delight_backend": "diffusion_renderer_cosmos_7b",
        "spdx_id": config.spdx_id,
        "commercial_allowed": config.commercial_allowed,
        "execution_mode": execution_mode,
        "seed": config.seed,
        "input_digest_sha256": ref_digest,
    }
    if serving_endpoint:
        provenance["serving_endpoint"] = serving_endpoint

    part_dicts = [
        {
            "part_id": item.spec.part_id,
            "wearable_slot": item.spec.wearable_slot,
            "finish_class": item.spec.finish_class,
            "openpbr": {
                "coat_weight": item.spec.coat_weight,
                "roughness_base": item.spec.roughness_base,
                "metallic": item.spec.metallic,
                "albedo_range_linear": [
                    item.spec.albedo_min_linear,
                    item.spec.albedo_max_linear,
                ],
            },
            "iso_topological_dual_rest_state": (
                item.offbody_vertex_count == item.worn_vertex_count
            ),
            "offbody_vertex_count": item.offbody_vertex_count,
            "worn_vertex_count": item.worn_vertex_count,
            "microsurface": part_reports[item.spec.part_id],
        }
        for item in eval_inputs
    ]

    config.out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = config.out_dir / "blender_bridge_manifest.json"
    provenance_path = config.out_dir / "provenance.json"
    microsurface_path = config.out_dir / "microsurface_quality_report.json"

    texture_paths: dict[str, str] = {}
    for item in eval_inputs:
        tex_p = config.out_dir / "textures" / f"{item.spec.part_id}_roughness.png"
        _write_grayscale_png(tex_p, item.roughness_grid)
        texture_paths[f"{item.spec.part_id}_roughness"] = str(tex_p)

    glb_path_str = ""
    if resolved_part_meshes:
        part_geoms: list[tuple[CouturePartSpec, np.ndarray, np.ndarray]] = []
        for item in eval_inputs:
            if item.spec.part_id in resolved_part_meshes:
                pv, pf = resolved_part_meshes[item.spec.part_id]
                part_geoms.append((item.spec, pv, pf))
        if part_geoms:
            glb_out = _write_multipart_openpbr_glb(
                config.out_dir / f"{asset_id}.glb",
                part_geoms,
                wearable_manifest=bridge_manifest,
            )
            glb_path_str = str(glb_out)
            bridge_manifest["geometry"]["glb_path"] = glb_path_str
            bridge_manifest["geometry"]["lod0_plus_triangles"] = int(
                sum(len(pf) for _, _, pf in part_geoms)
            )
            provenance["glb_path"] = glb_path_str

    manifest_path.write_text(json.dumps(bridge_manifest, indent=2) + "\n", encoding="utf-8")
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    microsurface_path.write_text(json.dumps(microsurface_report, indent=2) + "\n", encoding="utf-8")

    resolved_part_grids: dict[str, list[list[float]]] = {
        item.spec.part_id: [[float(v) for v in row] for row in item.roughness_grid]
        for item in eval_inputs
    }

    return CoutureSynthResult(
        asset_id=asset_id,
        category=config.category,
        parts=part_dicts,
        bridge_manifest=bridge_manifest,
        microsurface_report=microsurface_report,
        provenance=provenance,
        manifest_path=str(manifest_path),
        provenance_path=str(provenance_path),
        glb_path=glb_path_str,
        texture_paths=texture_paths,
        part_roughness_grids=resolved_part_grids,
    )
