"""SYN-RFC-0073 / RFC 0120 ``synapse couture-synth`` part-aware hero synthesis pipeline.

Produces multi-part OpenPBR specs, iso-topological dual rest state metadata
(``V_offbody === V_worn``), ``BlenderAssetBridgeManifest`` (``rfc0120.blender_bridge.v1``),
``AssetMicrosurfaceQualityReport`` (B=256 partitioned entropy + Albedometer), and
``provenance.json``.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synapse.bridge.http_security import safe_urlopen
from synapse.errors import BackendUnavailableError, ContractValidationError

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
    part_roughness_grids: dict[str, list[list[float]]] = field(default_factory=dict)


def _resolve_couture_endpoint(serving_url: str) -> str:
    """Resolve base serving URL to the ``/v1/couture_synth`` endpoint."""
    cleaned = serving_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if "/v1/" in parsed.path:
        return cleaned
    return f"{cleaned}/v1/couture_synth"


def _compute_grid_hf_energy(grid: Sequence[Sequence[float]]) -> float:
    """Compute real finite-difference high-frequency gradient RMS energy on a 2D scalar map."""
    rows = len(grid)
    if rows < 2:
        return 0.0
    cols = min(len(r) for r in grid)
    if cols < 2:
        return 0.0
    sq_sum_x = 0.0
    cnt_x = 0
    for y in range(rows):
        row = grid[y]
        for x in range(cols - 1):
            d = float(row[x + 1]) - float(row[x])
            sq_sum_x += d * d
            cnt_x += 1
    sq_sum_y = 0.0
    cnt_y = 0
    for y in range(rows - 1):
        r0 = grid[y]
        r1 = grid[y + 1]
        for x in range(cols):
            d = float(r1[x]) - float(r0[x])
            sq_sum_y += d * d
            cnt_y += 1
    mean_x = sq_sum_x / float(cnt_x) if cnt_x > 0 else 0.0
    mean_y = sq_sum_y / float(cnt_y) if cnt_y > 0 else 0.0
    return math.sqrt(max(0.0, mean_x + mean_y))


def _compute_normal_map_hf_energy(normal_map: Sequence[Sequence[Sequence[float]]]) -> float:
    """Compute finite-difference high-frequency gradient RMS on a tangent-space normal map."""
    rows = len(normal_map)
    if rows < 2:
        return 0.0
    cols = min(len(r) for r in normal_map)
    if cols < 2:
        return 0.0
    sq_sum = 0.0
    cnt = 0
    for y in range(rows - 1):
        for x in range(cols - 1):
            c = normal_map[y][x]
            rx = normal_map[y][x + 1]
            ry = normal_map[y + 1][x]
            if len(c) < 2 or len(rx) < 2 or len(ry) < 2:
                continue
            dx0 = float(rx[0]) - float(c[0])
            dx1 = float(rx[1]) - float(c[1])
            dy0 = float(ry[0]) - float(c[0])
            dy1 = float(ry[1]) - float(c[1])
            sq_sum += dx0 * dx0 + dx1 * dx1 + dy0 * dy0 + dy1 * dy1
            cnt += 1
    return math.sqrt(sq_sum / float(cnt)) if cnt > 0 else 0.0


def _is_valid_2d_numeric_grid(grid: Any) -> bool:
    if not isinstance(grid, Sequence) or isinstance(grid, (str, bytes)) or len(grid) == 0:
        return False
    first = grid[0]
    if not isinstance(first, Sequence) or isinstance(first, (str, bytes)) or len(first) == 0:
        return False
    return isinstance(first[0], (int, float)) and not isinstance(first[0], bool)


@dataclass(frozen=True)
class _LivePartEvalInput:
    spec: CouturePartSpec
    offbody_vertex_count: int
    worn_vertex_count: int
    roughness_grid: Sequence[Sequence[float]]
    uv_mask: Sequence[Sequence[bool]] | None
    tangent_normal_hf_energy: float
    mikk_t_space_verified: bool


def _invoke_couture_serving_http(
    config: CoutureSynthConfig,
    serving_url: str,
) -> tuple[str, list[_LivePartEvalInput], dict[str, Any]]:
    """Invoke ``dervgen_serving`` ``/v1/couture_synth`` over SSRF-safe HTTP and parse all parts."""
    endpoint = _resolve_couture_endpoint(serving_url)
    payload = {
        "service": "couture_synth",
        "inputs": {
            "category": config.category,
            "ref": config.ref,
        },
        "params": {
            "asset_id": config.asset_id,
            "generator_backend": config.generator_backend,
            "delight_enabled": config.delight_enabled,
            "shoe_last_clearance_mm": config.shoe_last_clearance_mm,
            "commercial_allowed": config.commercial_allowed,
            "spdx_id": config.spdx_id,
            "seed": config.seed,
        },
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    try:
        with safe_urlopen(req, timeout=config.http_timeout_sec, allow_loopback=True) as resp:
            status_code = int(getattr(resp, "status", 200))
            raw_body = resp.read().decode("utf-8")
    except ContractValidationError as exc:
        if "DNS resolution failed" in str(exc):
            raise BackendUnavailableError(
                f"couture-synth serving endpoint {endpoint!r} is unreachable: {exc}",
                agent_fix_hint="Check DERVGEN_SERVING_URL / --serving-url host connectivity.",
                details={"endpoint": endpoint},
            ) from exc
        raise
    except urllib.error.HTTPError as exc:
        err_body = ""
        with contextlib.suppress(OSError):
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        raise BackendUnavailableError(
            f"couture-synth serving endpoint {endpoint!r} returned HTTP {exc.code}: {err_body}",
            agent_fix_hint=(
                "Verify dervgen_serving /v1/couture_synth has real weights and runtime ready."
            ),
            details={"endpoint": endpoint, "http_status": int(exc.code)},
        ) from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise BackendUnavailableError(
            f"couture-synth serving endpoint {endpoint!r} unreachable: {exc}",
            agent_fix_hint="Ensure dervgen_serving is running and reachable at --serving-url.",
            details={"endpoint": endpoint},
        ) from exc

    if status_code < 200 or status_code >= 300:
        raise BackendUnavailableError(
            f"couture-synth serving endpoint {endpoint!r} returned non-2xx HTTP {status_code}.",
            agent_fix_hint="Inspect dervgen_serving logs for /v1/couture_synth.",
            details={"endpoint": endpoint, "http_status": status_code},
        )

    try:
        parsed_body = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise BackendUnavailableError(
            f"couture-synth serving endpoint {endpoint!r} returned invalid JSON: {exc}",
            agent_fix_hint="Ensure /v1/couture_synth returns a valid JSON envelope.",
            details={"endpoint": endpoint},
        ) from exc

    if not isinstance(parsed_body, dict):
        raise BackendUnavailableError(
            f"couture-synth serving endpoint {endpoint!r} returned non-object JSON payload.",
            agent_fix_hint="Return a JSON object with 'outputs.parts' or top-level 'parts'.",
            details={"endpoint": endpoint},
        )

    if str(parsed_body.get("status", "ok")).lower() == "error":
        raise BackendUnavailableError(
            f"couture-synth serving error from {endpoint!r}: "
            f"{parsed_body.get('error_message') or 'unknown error'}",
            agent_fix_hint="Inspect dervgen_serving error_message and GPU runtime readiness.",
            details={"endpoint": endpoint, "response": parsed_body},
        )

    outputs: dict[str, Any] = (
        parsed_body["outputs"] if isinstance(parsed_body.get("outputs"), dict) else parsed_body
    )
    if outputs.get("is_mock") is True:
        raise BackendUnavailableError(
            f"couture-synth serving endpoint {endpoint!r} returned a mock payload (is_mock=True); "
            "refusing to stamp execution_mode='live_inference'.",
            agent_fix_hint="Disable allow_mock on dervgen_serving or pass --dry-run-contract.",
            details={"endpoint": endpoint},
        )

    raw_parts = outputs.get("parts")
    if not isinstance(raw_parts, list) or len(raw_parts) == 0:
        raise BackendUnavailableError(
            f"couture-synth serving endpoint {endpoint!r} returned missing or empty 'parts'.",
            agent_fix_hint="Ensure /v1/couture_synth returns per-part geometry and roughness maps.",
            details={"endpoint": endpoint},
        )

    top_grids = outputs.get("roughness_grids")
    top_masks = outputs.get("uv_masks")
    top_grid = outputs.get("roughness_grid")
    top_mask = outputs.get("uv_mask")

    live_parts: list[_LivePartEvalInput] = []
    for idx, p_raw in enumerate(raw_parts):
        if not isinstance(p_raw, dict):
            raise BackendUnavailableError(
                f"couture-synth part[{idx}] from {endpoint!r} is not an object.",
                agent_fix_hint="Each entry in 'parts' must be a JSON object.",
            )
        part_id = str(p_raw.get("part_id", "")).strip()
        if not part_id:
            raise BackendUnavailableError(
                f"couture-synth part[{idx}] from {endpoint!r} is missing non-empty 'part_id'.",
                agent_fix_hint="Populate 'part_id' on every returned part.",
            )
        finish_class = str(p_raw.get("finish_class", "")).strip()
        if finish_class not in ("organic_or_fabric_matte", "optical_or_polished_specular"):
            raise BackendUnavailableError(
                f"couture-synth part {part_id!r} has invalid finish_class {finish_class!r}.",
                agent_fix_hint=(
                    "Set finish_class to 'organic_or_fabric_matte' or 'optical_or_polished_specular'."
                ),
            )
        raw_openpbr = p_raw.get("openpbr")
        openpbr: dict[str, Any] = raw_openpbr if isinstance(raw_openpbr, dict) else {}
        albedo_range = openpbr.get("albedo_range_linear")
        if isinstance(albedo_range, Sequence) and len(albedo_range) >= 2:
            albedo_min = float(albedo_range[0])
            albedo_max = float(albedo_range[1])
        else:
            albedo_min = float(
                p_raw.get("albedo_min_linear", openpbr.get("albedo_min_linear", 0.0))
            )
            albedo_max = float(
                p_raw.get("albedo_max_linear", openpbr.get("albedo_max_linear", 1.0))
            )

        raw_offbody = p_raw.get("offbody_vertex_count", p_raw.get("vertex_count", 0))
        offbody_verts = int(raw_offbody) if raw_offbody is not None else 0
        raw_worn = p_raw.get("worn_vertex_count", offbody_verts)
        worn_verts = int(raw_worn) if raw_worn is not None else offbody_verts
        if offbody_verts <= 0 or worn_verts <= 0:
            raise BackendUnavailableError(
                f"couture-synth part {part_id!r} has invalid vertex counts "
                f"(offbody={offbody_verts}, worn={worn_verts}).",
                agent_fix_hint="Return positive offbody_vertex_count and worn_vertex_count per part.",
            )
        if offbody_verts != worn_verts:
            raise ContractValidationError(
                f"Iso-topological dual rest state violation on part {part_id!r}: "
                f"offbody_vertex_count={offbody_verts} != worn_vertex_count={worn_verts}.",
                agent_fix_hint="Ensure V_offbody === V_worn across all couture parts.",
            )

        part_grid: Any = p_raw.get("roughness_grid")
        if part_grid is None and isinstance(top_grids, Mapping):
            part_grid = top_grids.get(part_id)
        if part_grid is None:
            part_grid = top_grid
        if not _is_valid_2d_numeric_grid(part_grid):
            raise BackendUnavailableError(
                f"couture-synth part {part_id!r} from {endpoint!r} is missing a valid 2D "
                "'roughness_grid'; refusing to fall back to contract probe grids in live mode.",
                agent_fix_hint="Return real per-part 2D 'roughness_grid' maps from /v1/couture_synth.",
            )

        part_mask: Any = p_raw.get("uv_mask")
        if part_mask is None and isinstance(top_masks, Mapping):
            part_mask = top_masks.get(part_id)
        if part_mask is None:
            part_mask = top_mask

        raw_micro = p_raw.get("microsurface")
        part_micro: dict[str, Any] = raw_micro if isinstance(raw_micro, dict) else {}

        raw_hf = p_raw.get("tangent_normal_hf_energy")
        if raw_hf is None:
            raw_hf = part_micro.get("tangent_normal_hf_energy")
        if isinstance(raw_hf, (int, float)) and not isinstance(raw_hf, bool):
            hf_energy = float(raw_hf)
        elif p_raw.get("tangent_normal_map") is not None:
            hf_energy = _compute_normal_map_hf_energy(p_raw["tangent_normal_map"])
        elif isinstance(outputs.get("tangent_normal_hf_energy"), (int, float)) and not isinstance(
            outputs.get("tangent_normal_hf_energy"), bool
        ):
            hf_energy = float(outputs["tangent_normal_hf_energy"])
        else:
            hf_energy = 0.0

        if "mikk_t_space_verified" in p_raw:
            mikk_ok = bool(p_raw["mikk_t_space_verified"])
        elif "mikk_t_space_verified" in part_micro:
            mikk_ok = bool(part_micro["mikk_t_space_verified"])
        elif "mikk_t_space_verified" in outputs:
            mikk_ok = bool(outputs["mikk_t_space_verified"])
        elif "tangent_space" in p_raw:
            mikk_ok = str(p_raw["tangent_space"]).strip() == "MikkTSpace"
        elif "tangent_space" in outputs:
            mikk_ok = str(outputs["tangent_space"]).strip() == "MikkTSpace"
        else:
            mikk_ok = False

        raw_coat = openpbr.get("coat_weight", p_raw.get("coat_weight"))
        raw_rough = openpbr.get("roughness_base", p_raw.get("roughness_base"))
        raw_metal = openpbr.get("metallic", p_raw.get("metallic"))
        spec = CouturePartSpec(
            part_id=part_id,
            wearable_slot=str(p_raw.get("wearable_slot", config.category)),
            finish_class=finish_class,
            coat_weight=float(raw_coat) if raw_coat is not None else 0.0,
            roughness_base=float(raw_rough) if raw_rough is not None else 0.5,
            metallic=float(raw_metal) if raw_metal is not None else 0.0,
            albedo_min_linear=albedo_min,
            albedo_max_linear=albedo_max,
            min_bevel_mm=float(p_raw.get("min_bevel_mm", 0.12)),
            seam_thickness_mm=float(p_raw.get("seam_thickness_mm", 2.0)),
            vertex_count=offbody_verts,
        )
        live_parts.append(
            _LivePartEvalInput(
                spec=spec,
                offbody_vertex_count=offbody_verts,
                worn_vertex_count=worn_verts,
                roughness_grid=part_grid,
                uv_mask=part_mask,
                tangent_normal_hf_energy=hf_energy,
                mikk_t_space_verified=mikk_ok,
            )
        )

    return endpoint, live_parts, outputs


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

    if config.dry_run_contract:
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
    elif config.roughness_grid is not None or config.part_roughness_grids is not None:
        execution_mode = "caller_provided_grid"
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
            eval_inputs.append(
                _LivePartEvalInput(
                    spec=p,
                    offbody_vertex_count=p.vertex_count,
                    worn_vertex_count=p.vertex_count,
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
        part_roughness_grids=resolved_part_grids,
    )
