"""Deterministic controllable defect synthesis factory (SYN-RFC-0076 / PR-EV03).

Tier-3 ``synapse.bench`` module (zero imports from ``synapse.training``,
``synapse.rsi``, or ``synapse.rl``) that synthesizes 4-domain x 3-severity
(``mild``, ``medium``, ``severe``) controllable defect samples with exact
ground-truth annotations:

- ``geometry``: reuses Tier-2 :func:`synapse.recon.geometry.defects.extract_defect_face_mask`
  to emit per-face ``DefectAnnotation3D`` masks for open holes, degenerate faces,
  non-manifold pinch/extrusion, and surface spikes.
- ``pbr_delighting``: injects analytic directional shading + specular highlight onto
  clean diffuse albedo with exact recorded lighting parameters (reverse delighting GT).
- ``face_texture``: injects deterministic core facial feature shift, waxy pore blur,
  or UV seam chromatic step.
- ``dynamic_4d``: injects deterministic foot-contact sliding and cloth inward penetration.

Outputs neutral ``DefectSampleRecord`` JSONL rows consumable unidirectionally by
``training/jev_defect_factory.py`` and registers derived fingerprints under the
isolated ``defect-synth-v1`` lock domain with ``parent_task_id`` tracking.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

from synapse.errors import ContractValidationError
from synapse.models.decontam import (
    DecontamLock,
    DecontamLockEntry,
    HashSpace,
    assert_no_decontam_collision,
    compute_image_simhash64,
)
from synapse.recon.geometry.defects import extract_defect_face_mask

DefectDomain = Literal["geometry", "pbr_delighting", "face_texture", "dynamic_4d"]
DefectSeverity = Literal["mild", "medium", "severe"]

DEFECT_SYNTH_LOCK_BENCHMARK = "defect-synth-v1"

SEVERITY_SCALE: dict[DefectSeverity, float] = {
    "mild": 1.0,
    "medium": 2.5,
    "severe": 5.0,
}

SUPPORTED_DEFECT_TYPES: dict[DefectDomain, tuple[str, ...]] = {
    "geometry": ("open_hole", "non_manifold_fin", "surface_spike", "degenerate_collapse"),
    "pbr_delighting": ("directional_shadow", "specular_bake", "cross_light_pair"),
    "face_texture": ("plastic_wax_skin", "core_feature_drift", "uv_seam_step"),
    "dynamic_4d": ("cloth_penetration", "foot_sliding", "hair_strobe_flicker"),
}


class DefectAnnotation3D(BaseModel):
    """Exact face-level 3D defect ground-truth annotation backed by ``extract_defect_face_mask``."""

    num_faces: int = Field(..., ge=0)
    defect_face_indices: list[int] = Field(default_factory=list)
    defect_ratio: float = Field(..., ge=0.0, le=1.0)
    boundary_edge_ratio: float = Field(..., ge=0.0, le=1.0)
    reasons: dict[str, list[int]] = Field(default_factory=dict)


class DefectSampleRecord(BaseModel):
    """Neutral JSONL record consumable by downstream evaluation & Jev corpus compilers."""

    schema_version: Literal["defect_synth_sample_v1"] = "defect_synth_sample_v1"
    sample_id: str
    parent_task_id: str | None = None
    domain: DefectDomain
    defect_type: str
    severity: DefectSeverity
    seed: int
    hash_space: HashSpace
    simhash64: str
    sha256: str
    severity_score: float = Field(..., ge=0.0)
    params: dict[str, Any] = Field(default_factory=dict)
    annotation_3d: DefectAnnotation3D | None = None


@dataclass(frozen=True)
class SynthesizedDefectResult:
    """In-memory synthesis output pairing degraded payload with neutral metadata record."""

    record: DefectSampleRecord
    degraded_payload: dict[str, Any]


def _sha256_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for arr in arrays:
        contig = np.ascontiguousarray(arr)
        h.update(str(contig.shape).encode("ascii"))
        h.update(str(contig.dtype).encode("ascii"))
        h.update(contig.tobytes())
    return h.hexdigest()


def _compute_geometry_simhash64(vertices: np.ndarray) -> str:
    """Deterministic 64-bit geometric SimHash from normalized vertex coordinates."""
    v = np.asarray(vertices, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise ContractValidationError(
            f"Expected [V, 3] vertices for geometry SimHash64, got {v.shape}.",
            agent_fix_hint="Provide non-empty [V, 3] float vertex positions.",
        )
    centered = v - np.mean(v, axis=0, keepdims=True)
    scale = float(np.max(np.linalg.norm(centered, axis=1)))
    if scale > 1e-12:
        centered = centered / scale
    # Fixed deterministic random-hyperplane SimHash in 3D + radial moments (64 bits)
    rng = np.random.default_rng(20260076)
    planes = rng.normal(0.0, 1.0, size=(64, 4))
    feats = np.concatenate([centered, np.linalg.norm(centered, axis=1, keepdims=True)], axis=1)
    proj = feats @ planes.T  # [V, 64]
    acc = np.sum(np.sign(proj), axis=0)
    bits = 0
    for idx in range(64):
        if float(acc[idx]) >= 0.0:
            bits |= 1 << (63 - idx)
    return f"0x{bits:016x}"


def _box_blur_2d(img: np.ndarray, radius: int) -> np.ndarray:
    """Pure-NumPy separable box blur for deterministic waxy skin smoothing."""
    if radius <= 0:
        return img.copy()
    k = 2 * radius + 1
    pad_x = np.pad(img, ((0, 0), (radius, radius), (0, 0)), mode="edge")
    csum_x = np.cumsum(pad_x, axis=1)
    # Prepend zero column for exact window sum
    zero_col = np.zeros((pad_x.shape[0], 1, pad_x.shape[2]), dtype=np.float64)
    csum_x = np.concatenate([zero_col, csum_x], axis=1)
    tmp = (csum_x[:, k:, :] - csum_x[:, :-k, :]) / float(k)

    pad_y = np.pad(tmp, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    csum_y = np.cumsum(pad_y, axis=0)
    zero_row = np.zeros((1, pad_y.shape[1], pad_y.shape[2]), dtype=np.float64)
    csum_y = np.concatenate([zero_row, csum_y], axis=0)
    return np.asarray((csum_y[k:, :, :] - csum_y[:-k, :, :]) / float(k), dtype=np.float64)


def _synth_geometry_defect(
    clean_input: dict[str, Any],
    defect_type: str,
    severity: DefectSeverity,
    seed: int,
) -> tuple[dict[str, Any], float, dict[str, Any], DefectAnnotation3D, str, str]:
    verts = np.asarray(clean_input.get("vertices"), dtype=np.float64).copy()
    faces = np.asarray(clean_input.get("faces"), dtype=np.int64).copy()
    if verts.ndim != 2 or verts.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] < 3:
        raise ContractValidationError(
            "Geometry defect synthesis requires clean_input['vertices'] ([V,3]) and ['faces'] ([F,3+]).",
            agent_fix_hint="Pass vertices [V,3] and faces [F,3] in clean_input.",
        )

    rng = np.random.default_rng(seed)
    scale = SEVERITY_SCALE[severity]
    n_faces = len(faces)
    params: dict[str, Any] = {"scale": scale}

    if defect_type == "open_hole":
        drop_count = max(1, min(n_faces - 1, round(scale * max(1.0, n_faces * 0.03))))
        drop_idx = rng.choice(n_faces, size=drop_count, replace=False)
        keep_mask = np.ones(n_faces, dtype=bool)
        keep_mask[drop_idx] = False
        faces = faces[keep_mask]
        params["dropped_faces"] = int(drop_count)
    elif defect_type == "non_manifold_fin":
        fin_count = max(1, round(scale))
        new_verts: list[np.ndarray] = [verts]
        extra_faces: list[np.ndarray] = []
        v_offset = len(verts)
        for idx in range(min(fin_count, n_faces)):
            a, b = int(faces[idx, 0]), int(faces[idx, 1])
            mid = 0.5 * (verts[a] + verts[b])
            apex = mid + np.array([0.0, 0.05 * scale, 0.03 * scale], dtype=np.float64)
            new_verts.append(apex[np.newaxis, :])
            extra_faces.append(np.array([[a, b, v_offset]], dtype=np.int64))
            v_offset += 1
        verts = np.vstack(new_verts)
        faces = np.vstack([faces, *extra_faces])
        params["non_manifold_fins_added"] = len(extra_faces)
    elif defect_type == "degenerate_collapse":
        collapse_count = max(1, min(n_faces, round(scale)))
        for idx in range(collapse_count):
            v0 = int(faces[idx, 0])
            v1 = int(faces[idx, 1])
            verts[v1] = verts[v0]
        params["collapsed_edges"] = collapse_count
    else:  # surface_spike
        spike_count = max(1, min(len(verts), round(scale * 2.0)))
        spike_ids = rng.choice(len(verts), size=spike_count, replace=False)
        amp = 0.02 * scale
        centroid = np.mean(verts, axis=0)
        dirs = verts[spike_ids] - centroid
        norms = np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-8)
        verts[spike_ids] = verts[spike_ids] + (dirs / norms) * amp
        params["spiked_vertices"] = int(spike_count)
        params["spike_amplitude_m"] = round(amp, 6)

    defect_info = extract_defect_face_mask(
        verts,
        faces,
        check_intersections=True,
        include_boundary_faces=True,
    )
    summary = defect_info["summary"]
    defect_indices = [int(i) for i in defect_info["defect_faces"].tolist()]
    annotation = DefectAnnotation3D(
        num_faces=int(summary["num_faces"]),
        defect_face_indices=defect_indices,
        defect_ratio=float(summary["defect_ratio"]),
        boundary_edge_ratio=float(summary["boundary_edge_ratio"]),
        reasons={k: [int(i) for i in v] for k, v in defect_info["reasons"].items()},
    )

    # Monotonic severity metric: combine geometric displacement + topological defect ratio
    orig_v = np.asarray(clean_input["vertices"], dtype=np.float64)
    disp_mm = (
        float(np.mean(np.linalg.norm(verts[: len(orig_v)] - orig_v, axis=1))) * 1000.0
        if len(verts) >= len(orig_v)
        else 0.0
    )
    sev_score = round(disp_mm + 100.0 * annotation.defect_ratio + 0.1 * scale, 6)

    simhash = _compute_geometry_simhash64(verts)
    sha = _sha256_arrays(verts, faces)
    payload = {"vertices": verts, "faces": faces, "defect_mask": defect_info["face_mask"]}
    return payload, sev_score, params, annotation, simhash, sha


def _synth_pbr_delighting_defect(
    clean_input: dict[str, Any],
    defect_type: str,
    severity: DefectSeverity,
    seed: int,
) -> tuple[dict[str, Any], float, dict[str, Any], None, str, str]:
    albedo = np.clip(np.asarray(clean_input.get("albedo"), dtype=np.float64), 0.0, 1.0)
    if albedo.ndim != 3 or albedo.shape[-1] != 3:
        raise ContractValidationError(
            "pbr_delighting synthesis requires clean_input['albedo'] with shape [H, W, 3].",
            agent_fix_hint="Provide linear float [H, W, 3] clean albedo texture.",
        )
    h, w, _ = albedo.shape
    scale = SEVERITY_SCALE[severity]
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    nx = (xx / max(w - 1, 1)) * 2.0 - 1.0
    ny = (yy / max(h - 1, 1)) * 2.0 - 1.0
    nz = np.sqrt(np.clip(1.0 - 0.35 * (nx * nx + ny * ny), 0.05, 1.0))
    n_vec = np.stack([nx, ny, nz], axis=-1)
    n_vec /= np.maximum(np.linalg.norm(n_vec, axis=-1, keepdims=True), 1e-8)

    az_deg = float(rng.uniform(25.0, 75.0))
    el_deg = float(rng.uniform(20.0, 55.0))
    az, el = np.deg2rad(az_deg), np.deg2rad(el_deg)
    light_dir = np.array(
        [np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)],
        dtype=np.float64,
    )
    ndotl = np.clip(np.sum(n_vec * light_dir[None, None, :], axis=-1), 0.0, 1.0)

    shadow_strength = min(0.85, 0.14 * scale)
    spec_strength = min(0.75, 0.10 * scale)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    half_vec = light_dir + view_dir
    half_vec /= float(np.linalg.norm(half_vec))
    ndoth = np.clip(np.sum(n_vec * half_vec[None, None, :], axis=-1), 0.0, 1.0)
    specular = (ndoth**24) * spec_strength

    if defect_type == "specular_bake":
        lit = np.clip(albedo + specular[..., None], 0.0, 1.0)
    elif defect_type == "cross_light_pair":
        lit = np.clip(albedo * (1.0 - shadow_strength * (1.0 - ndotl[..., None])), 0.0, 1.0)
    else:  # directional_shadow
        lit = np.clip(
            albedo * (1.0 - shadow_strength * (1.0 - ndotl[..., None])) + 0.5 * specular[..., None],
            0.0,
            1.0,
        )

    sev_score = round(float(np.mean(np.abs(lit - albedo))) * 100.0, 6)
    params = {
        "azimuth_deg": round(az_deg, 3),
        "elevation_deg": round(el_deg, 3),
        "shadow_strength": round(shadow_strength, 4),
        "specular_strength": round(spec_strength, 4),
    }
    simhash = compute_image_simhash64(lit)
    sha = _sha256_arrays(lit)
    return {"lit_albedo": lit, "clean_albedo": albedo}, sev_score, params, None, simhash, sha


def _synth_face_texture_defect(
    clean_input: dict[str, Any],
    defect_type: str,
    severity: DefectSeverity,
    seed: int,
) -> tuple[dict[str, Any], float, dict[str, Any], None, str, str]:
    del seed
    albedo = np.clip(np.asarray(clean_input.get("albedo"), dtype=np.float64), 0.0, 1.0)
    if albedo.ndim != 3 or albedo.shape[-1] != 3:
        raise ContractValidationError(
            "face_texture synthesis requires clean_input['albedo'] with shape [H, W, 3].",
            agent_fix_hint="Provide linear float [H, W, 3] facial UV albedo.",
        )
    h, w, _ = albedo.shape
    scale = SEVERITY_SCALE[severity]
    degraded = albedo.copy()
    params: dict[str, Any] = {"scale": scale}

    if defect_type == "plastic_wax_skin":
        radius = max(1, round(scale * 1.5))
        blurred = _box_blur_2d(albedo, radius=radius)
        blend = min(1.0, 0.20 * scale)
        degraded = np.clip((1.0 - blend) * albedo + blend * blurred, 0.0, 1.0)
        params["blur_radius_px"] = radius
        params["wax_blend"] = round(blend, 4)
    elif defect_type == "uv_seam_step":
        delta = min(0.35, 0.05 * scale)
        degraded[:, w // 2 :, :] = np.clip(degraded[:, w // 2 :, :] - delta, 0.0, 1.0)
        params["seam_step_delta"] = round(delta, 4)
    else:  # core_feature_drift
        shift_px = max(1, round(scale))
        y0, y1 = h // 4, (3 * h) // 4
        x0, x1 = w // 4, (3 * w) // 4
        degraded[y0:y1, x0:x1, :] = np.roll(albedo[y0:y1, x0:x1, :], shift=shift_px, axis=1)
        params["core_shift_px"] = shift_px

    sev_score = round(float(np.mean(np.abs(degraded - albedo))) * 100.0 + 0.05 * scale, 6)
    simhash = compute_image_simhash64(degraded)
    sha = _sha256_arrays(degraded)
    return (
        {"degraded_albedo": degraded, "clean_albedo": albedo},
        sev_score,
        params,
        None,
        simhash,
        sha,
    )


def _synth_dynamic_4d_defect(
    clean_input: dict[str, Any],
    defect_type: str,
    severity: DefectSeverity,
    seed: int,
) -> tuple[dict[str, Any], float, dict[str, Any], None, str, str]:
    scale = SEVERITY_SCALE[severity]
    rng = np.random.default_rng(seed)
    verts_seq = np.asarray(clean_input.get("verts_seq"), dtype=np.float64).copy()
    if verts_seq.ndim != 3 or verts_seq.shape[-1] != 3 or verts_seq.shape[0] < 2:
        raise ContractValidationError(
            "dynamic_4d synthesis requires clean_input['verts_seq'] with shape [T, V, 3] (T >= 2).",
            agent_fix_hint="Provide [T, V, 3] mesh or joint trajectory in metres.",
        )

    params: dict[str, Any] = {"scale": scale}
    if defect_type == "cloth_penetration":
        # Push vertices radially inward toward per-frame centroid by 2mm * scale
        inward_m = 0.002 * scale
        center = np.mean(verts_seq, axis=1, keepdims=True)
        radial = verts_seq - center
        norms = np.maximum(np.linalg.norm(radial, axis=-1, keepdims=True), 1e-8)
        verts_seq = verts_seq - (radial / norms) * inward_m
        params["inward_penetration_mm"] = round(inward_m * 1000.0, 4)
        sev_score = round(inward_m * 1000.0, 6)
    elif defect_type == "hair_strobe_flicker":
        amp = 0.004 * scale
        signs = np.array([1.0 if t % 2 == 0 else -1.0 for t in range(verts_seq.shape[0])])
        verts_seq = verts_seq + signs[:, None, None] * amp
        params["flicker_displacement_mm"] = round(amp * 1000.0, 4)
        sev_score = round(amp * 1000.0, 6)
    else:  # foot_sliding
        slide_m = 0.005 * scale
        drift = np.linspace(0.0, slide_m, verts_seq.shape[0], dtype=np.float64)
        verts_seq[..., 0] = verts_seq[..., 0] + drift[:, None]
        verts_seq += rng.normal(0.0, 0.0005 * scale, size=verts_seq.shape)
        params["foot_slide_drift_mm"] = round(slide_m * 1000.0, 4)
        sev_score = round(slide_m * 1000.0, 6)

    simhash = _compute_geometry_simhash64(verts_seq.reshape(-1, 3))
    sha = _sha256_arrays(verts_seq)
    return {"verts_seq": verts_seq}, sev_score, params, None, simhash, sha


def synthesize_defect_sample(
    clean_input: dict[str, Any],
    *,
    domain: DefectDomain,
    defect_type: str,
    severity: DefectSeverity,
    seed: int = 42,
    sample_id: str | None = None,
    parent_task_id: str | None = None,
    decontam_lock: DecontamLock | None = None,
    register_in_lock: bool = False,
) -> SynthesizedDefectResult:
    """Synthesize one deterministic controllable defect sample across 4 domains x 3 severities.

    When ``decontam_lock`` is provided, checks for cross-benchmark collisions while
    explicitly exempting ``parent_task_id`` (preventing self-collision on mild
    perturbations of a clean GT parent, RV-469-04). When ``register_in_lock=True``,
    appends the derived sample to the isolated ``defect-synth-v1`` lock domain so
    training corpora can never ingest it.
    """
    if domain not in SUPPORTED_DEFECT_TYPES:
        raise ContractValidationError(
            f"Unsupported defect domain: {domain!r}.",
            agent_fix_hint=f"Use one of {sorted(SUPPORTED_DEFECT_TYPES.keys())}.",
        )
    if defect_type not in SUPPORTED_DEFECT_TYPES[domain]:
        raise ContractValidationError(
            f"Unsupported defect_type {defect_type!r} for domain {domain!r}.",
            agent_fix_hint=f"Use one of {SUPPORTED_DEFECT_TYPES[domain]}.",
        )
    if severity not in SEVERITY_SCALE:
        raise ContractValidationError(
            f"Unsupported severity {severity!r}. Expected 'mild', 'medium', or 'severe'.",
            agent_fix_hint="Pass severity in {'mild', 'medium', 'severe'}.",
        )

    hash_space: HashSpace
    ann3d: DefectAnnotation3D | None
    if domain == "geometry":
        payload, sev_score, params, ann3d, simhash, sha = _synth_geometry_defect(
            clean_input, defect_type, severity, seed
        )
        hash_space = "geometry_3d"
    elif domain == "pbr_delighting":
        payload, sev_score, params, ann3d, simhash, sha = _synth_pbr_delighting_defect(
            clean_input, defect_type, severity, seed
        )
        hash_space = "image_perceptual_2d"
    elif domain == "face_texture":
        payload, sev_score, params, ann3d, simhash, sha = _synth_face_texture_defect(
            clean_input, defect_type, severity, seed
        )
        hash_space = "image_perceptual_2d"
    else:
        payload, sev_score, params, ann3d, simhash, sha = _synth_dynamic_4d_defect(
            clean_input, defect_type, severity, seed
        )
        hash_space = "geometry_3d"

    resolved_id = sample_id or f"{domain}_{defect_type}_{severity}_s{seed}"
    if decontam_lock is not None:
        ignore_ids = (parent_task_id,) if parent_task_id else ()
        assert_no_decontam_collision(
            decontam_lock,
            simhash64=simhash,
            sha256=sha,
            hash_space=hash_space,
            ignore_task_ids=ignore_ids,
            candidate_id=resolved_id,
        )
        if register_in_lock:
            if DEFECT_SYNTH_LOCK_BENCHMARK not in decontam_lock.locked_benchmarks:
                decontam_lock.locked_benchmarks.append(DEFECT_SYNTH_LOCK_BENCHMARK)
            decontam_lock.entries.append(
                DecontamLockEntry(
                    benchmark=DEFECT_SYNTH_LOCK_BENCHMARK,
                    task_id=resolved_id,
                    sha256=sha,
                    geometry_simhash64=simhash,
                    hash_space=hash_space,
                    parent_task_id=parent_task_id,
                )
            )

    record = DefectSampleRecord(
        sample_id=resolved_id,
        parent_task_id=parent_task_id,
        domain=domain,
        defect_type=defect_type,
        severity=severity,
        seed=seed,
        hash_space=hash_space,
        simhash64=simhash,
        sha256=sha,
        severity_score=sev_score,
        params=params,
        annotation_3d=ann3d,
    )
    return SynthesizedDefectResult(record=record, degraded_payload=payload)


def write_defect_records_jsonl(records: list[DefectSampleRecord], path: Path) -> None:
    """Write neutral ``DefectSampleRecord`` items to a JSONL manifest for downstream consumption."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(r.model_dump(exclude_none=True), sort_keys=True) for r in records]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


__all__ = [
    "DEFECT_SYNTH_LOCK_BENCHMARK",
    "SEVERITY_SCALE",
    "SUPPORTED_DEFECT_TYPES",
    "DefectAnnotation3D",
    "DefectDomain",
    "DefectSampleRecord",
    "DefectSeverity",
    "SynthesizedDefectResult",
    "synthesize_defect_sample",
    "write_defect_records_jsonl",
]
