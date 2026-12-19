"""Serving HTTP client, OpenPBR GLB writer, and HF energy checks for CoutureSynth."""

from __future__ import annotations

import contextlib
import json
import math
import struct
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from synapse.couture.synth import CouturePartSpec, CoutureSynthConfig

import numpy as np

from synapse.bridge.http_security import safe_urlopen
from synapse.errors import BackendUnavailableError, ContractValidationError


def _write_grayscale_png(path: Path, grid: Sequence[Sequence[float]]) -> Path:
    """Write a 2D [0, 1] scalar map as an RFC-2083 8-bit grayscale PNG."""
    arr = np.clip(np.asarray(grid, dtype=np.float32), 0.0, 1.0)
    if arr.ndim != 2 or arr.size == 0:
        arr = np.full((8, 8), 0.5, dtype=np.float32)
    u8 = np.rint(arr * 255.0).astype(np.uint8)
    from synapse.io.png import write_png_stdlib

    return write_png_stdlib(path, u8)


def _write_multipart_openpbr_glb(
    out_path: Path,
    part_geometries: Sequence[tuple[CouturePartSpec, np.ndarray, np.ndarray]],
    *,
    wearable_manifest: Mapping[str, Any],
) -> Path:
    """Write a valid multi-part glTF 2.0 binary ``.glb`` with OpenPBR materials per part."""
    bin_chunks: list[bytes] = []
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    materials: list[dict[str, Any]] = []
    primitives: list[dict[str, Any]] = []
    offset = 0

    def _append_bytes(raw: bytes, target: int) -> tuple[int, int]:
        nonlocal offset
        pad = (4 - (len(raw) % 4)) % 4
        padded = raw + (b"\x00" * pad)
        bv_idx = len(buffer_views)
        buffer_views.append(
            {"buffer": 0, "byteOffset": offset, "byteLength": len(raw), "target": target}
        )
        bin_chunks.append(padded)
        offset += len(padded)
        return bv_idx, len(raw)

    for p_idx, (spec, verts_in, faces_in) in enumerate(part_geometries):
        verts = np.asarray(verts_in, dtype=np.float32).reshape(-1, 3)
        faces = np.asarray(faces_in, dtype=np.uint32).reshape(-1, 3)
        if len(verts) == 0 or len(faces) == 0:
            continue
        vmin = [float(x) for x in verts.min(axis=0)]
        vmax = [float(x) for x in verts.max(axis=0)]
        pos_bv, _ = _append_bytes(verts.tobytes(), 34962)
        pos_acc = len(accessors)
        accessors.append(
            {
                "bufferView": pos_bv,
                "componentType": 5126,
                "count": len(verts),
                "type": "VEC3",
                "min": vmin,
                "max": vmax,
            }
        )
        idx_bv, _ = _append_bytes(faces.ravel().tobytes(), 34963)
        idx_acc = len(accessors)
        accessors.append(
            {
                "bufferView": idx_bv,
                "componentType": 5125,
                "count": int(faces.size),
                "type": "SCALAR",
            }
        )
        base_gray = 0.5 * (spec.albedo_min_linear + spec.albedo_max_linear)
        materials.append(
            {
                "name": spec.part_id,
                "pbrMetallicRoughness": {
                    "baseColorFactor": [base_gray, base_gray, base_gray, 1.0],
                    "metallicFactor": float(spec.metallic),
                    "roughnessFactor": float(spec.roughness_base),
                },
                "extras": {
                    "openpbr": {
                        "wearable_slot": spec.wearable_slot,
                        "finish_class": spec.finish_class,
                        "coat_weight": float(spec.coat_weight),
                        "roughness_base": float(spec.roughness_base),
                        "metallic": float(spec.metallic),
                    }
                },
            }
        )
        primitives.append(
            {
                "attributes": {"POSITION": pos_acc},
                "indices": idx_acc,
                "material": p_idx,
                "mode": 4,
            }
        )

    bin_blob = b"".join(bin_chunks)
    gltf_doc: dict[str, Any] = {
        "asset": {
            "version": "2.0",
            "generator": "synapse.couture.synth",
            "extras": {"wearable_manifest": dict(wearable_manifest)},
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "couture_assembly"}],
        "meshes": [{"name": "couture_parts", "primitives": primitives}],
        "materials": materials,
        "buffers": [{"byteLength": len(bin_blob)}],
        "bufferViews": buffer_views,
        "accessors": accessors,
    }
    json_bytes = json.dumps(gltf_doc, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_chunk = json_bytes + (b" " * json_pad)
    bin_pad = (4 - (len(bin_blob) % 4)) % 4
    bin_chunk = bin_blob + (b"\x00" * bin_pad)
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    from synapse.io.glb import CHUNK_BIN, CHUNK_JSON, GLB_MAGIC

    glb = (
        struct.pack("<III", GLB_MAGIC, 2, total_len)
        + struct.pack("<II", len(json_chunk), CHUNK_JSON)
        + json_chunk
        + struct.pack("<II", len(bin_chunk), CHUNK_BIN)
        + bin_chunk
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(glb)
    return out_path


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
    if not endpoint.startswith(("http://", "https://")):
        raise BackendUnavailableError(f"Unsupported couture serving URL scheme: {endpoint!r}")
    req = urllib.request.Request(  # noqa: S310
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
