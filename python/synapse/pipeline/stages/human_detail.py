# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pipeline stages for SYN-RFC-0081 (muscle_detail_recon) & SYN-RFC-0082 (oral_auricular_micro_groom)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, cast

from synapse.errors import ContractValidationError
from synapse.pipeline.registry import BundleManifest, register_stage


@register_stage("muscle_detail_recon")
def handle_muscle_detail_recon(manifest: BundleManifest) -> dict[str, object]:
    """Execute SYN-RFC-0081 inverse muscle, soft-tissue & subdermal detail reconstruction."""
    from synapse.recon.muscle_detail.muscle_ingest import load_pose_mesh_file
    from synapse.recon.muscle_detail.pipeline import (
        MuscleDetailReconConfig,
        run_muscle_detail_recon,
    )

    rel_raw = manifest.inputs.get("relaxed_mesh") or manifest.params.get("relaxed_mesh")
    flx_raw = manifest.inputs.get("flexed_mesh") or manifest.params.get("flexed_mesh")
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    if not rel_raw or not flx_raw or not out_raw:
        raise ContractValidationError(
            "Stage 'muscle_detail_recon' requires relaxed_mesh, flexed_mesh, and output_dir.",
            agent_fix_hint="Provide relaxed_mesh, flexed_mesh in inputs and output_dir in outputs/params.",
        )

    profile_str = str(manifest.params.get("body_profile", "average"))
    if profile_str not in ("athletic", "average", "high_adipose"):
        raise ContractValidationError(
            f"Unsupported body_profile: {profile_str!r}.",
            agent_fix_hint="Set body_profile to 'athletic', 'average', or 'high_adipose'.",
        )
    profile_val = cast(Literal["athletic", "average", "high_adipose"], profile_str)

    relaxed_obs = load_pose_mesh_file(str(rel_raw), pose_label="relaxed", frame_index=0)
    flexed_obs = load_pose_mesh_file(str(flx_raw), pose_label="flexed", frame_index=1)
    cfg = MuscleDetailReconConfig(
        character_id=str(manifest.params.get("character_id", manifest.job_id or "character_01")),
        body_profile=profile_val,
        commercial_only=bool(manifest.params.get("commercial_only", True)),
        require_gpu_backend=bool(manifest.params.get("require_gpu_backend", False)),
        output_dir=Path(str(out_raw)),
    )
    res = run_muscle_detail_recon(
        relaxed_obs=relaxed_obs,
        flexed_obs=flexed_obs,
        config=cfg,
    )
    summary = cast(dict[str, object], res.to_summary_dict())
    output_paths: dict[str, str] = {"output_dir": str(out_raw)}
    for k, v in res.exported_files.items():
        if v:
            output_paths[str(k)] = str(v)
    summary["output_paths"] = output_paths
    return summary


@register_stage("oral_auricular_micro_groom")
def handle_oral_auricular_micro_groom(manifest: BundleManifest) -> dict[str, object]:
    """Execute SYN-RFC-0082 FACS12, auricular, oral & 3D micro-groom reconstruction stage."""
    from synapse.recon.domains.oral_groom_pipeline import run_oral_groom_bundle

    in_raw = manifest.inputs.get("input_manifest") or manifest.params.get("input_manifest")
    mesh_raw = manifest.inputs.get("mesh_path") or manifest.params.get("mesh_path")
    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    if not in_raw or not mesh_raw or not out_raw:
        raise ContractValidationError(
            "Stage 'oral_auricular_micro_groom' requires input_manifest, mesh_path, and output_dir.",
            agent_fix_hint="Provide input_manifest and mesh_path in inputs and output_dir in outputs/params.",
        )
    modes_raw = manifest.params.get("modes", ["facs12", "auricular", "oral", "micro_groom"])
    if isinstance(modes_raw, str):
        modes = {m.strip() for m in modes_raw.split(",") if m.strip()}
    else:
        modes = {str(m).strip() for m in modes_raw if str(m).strip()}
    res = run_oral_groom_bundle(
        input_path=Path(str(in_raw)),
        mesh_path=Path(str(mesh_raw)),
        output_dir=Path(str(out_raw)),
        modes=modes,
        commercial_only=bool(manifest.params.get("commercial_only", True)),
        require_gpu=bool(manifest.params.get("require_gpu", False)),
    )
    summary = cast(dict[str, object], dict(res))
    output_paths: dict[str, str] = {"output_dir": str(out_raw)}
    artifacts = res.get("artifacts")
    if isinstance(artifacts, dict):
        for k, v in artifacts.items():
            if v:
                output_paths[str(k)] = str(v)
    bm_path = res.get("bundle_manifest_path")
    if bm_path:
        output_paths["bundle_manifest"] = str(bm_path)
    summary["output_paths"] = output_paths
    return summary


@register_stage("physio_av_gravity_dermal")
def handle_physio_av_gravity_dermal(manifest: BundleManifest) -> dict[str, object]:
    """Execute SYN-RFC-0083 audio-to-physio, gravity-free rest pose, and makeup decoupling stage."""
    import json

    import numpy as np

    from synapse.audio_physio import (
        AudioPhysioExtractionConfig,
        extract_audio_physio_track,
        load_wav_mono,
        verify_audio_physio_track,
    )
    from synapse.recon.gravity_dermal import (
        GravityInversionConfig,
        MakeupDecoupleConfig,
        decouple_makeup_layers,
        invert_gravity_rest_pose,
    )

    out_raw = manifest.outputs.get("output_dir") or manifest.params.get("output_dir")
    if not out_raw:
        raise ContractValidationError(
            "Stage 'physio_av_gravity_dermal' requires output_dir in outputs or params.",
            agent_fix_hint="Provide output_dir and at least one of audio_wav, mesh_npz, or makeup_npz.",
        )
    out_dir = Path(str(out_raw))
    out_dir.mkdir(parents=True, exist_ok=True)
    char_id = str(manifest.params.get("character_id", manifest.job_id or "actor_01"))

    audio_raw = manifest.inputs.get("audio_wav") or manifest.params.get("audio_wav")
    mesh_raw = manifest.inputs.get("mesh_npz") or manifest.params.get("mesh_npz")
    makeup_raw = manifest.inputs.get("makeup_npz") or manifest.params.get("makeup_npz")
    if not any((audio_raw, mesh_raw, makeup_raw)):
        raise ContractValidationError(
            "Stage 'physio_av_gravity_dermal' requires at least one of audio_wav, mesh_npz, makeup_npz.",
            agent_fix_hint="Provide audio_wav, mesh_npz, and/or makeup_npz in manifest.inputs.",
        )

    summary: dict[str, object] = {"character_id": char_id, "subpipelines": {}}
    subs: dict[str, object] = {}

    if audio_raw:
        wav, sr = load_wav_mono(str(audio_raw))
        track = extract_audio_physio_track(
            wav,
            sample_rate_hz=sr,
            config=AudioPhysioExtractionConfig(
                character_id=char_id,
                output_fps=float(manifest.params.get("fps", 60.0)),
            ),
        )
        ver = verify_audio_physio_track(track, raise_on_fail=True)
        track.save_json(out_dir / "autonomic_physio_track.json")
        track.save_npz(out_dir / "autonomic_physio_track.npz")
        subs["audio_physio"] = {
            "num_frames": len(track.frames),
            "clock_locked": track.clock.clock_locked,
            "mean_respiration_rate_hz": round(ver.mean_respiration_rate_hz, 4),
            "passed": ver.passed,
        }

    if mesh_raw:
        with np.load(str(mesh_raw), allow_pickle=False) as data:
            gpack = invert_gravity_rest_pose(
                np.asarray(data["scan_positions"], dtype=np.float64),
                np.asarray(data["tets"], dtype=np.int32),
                np.asarray(data["fixed_mask"], dtype=np.bool_),
                np.asarray(data["zone_ids"], dtype=np.int32),
                GravityInversionConfig(character_id=char_id),
                raise_on_quality_fail=True,
            )
        gpack.save_npz(out_dir / "gravity_free_rest_pose.npz")
        subs["gravity_inversion"] = gpack.to_summary_dict()

    if makeup_raw:
        with np.load(str(makeup_raw), allow_pickle=False) as data:
            mpack = decouple_makeup_layers(
                np.asarray(data["observed_rgb"], dtype=np.float32),
                lip_mask=np.asarray(data["lip_mask"], dtype=np.bool_),
                eye_mask=np.asarray(data["eye_mask"], dtype=np.bool_),
                foundation_mask=np.asarray(data["foundation_mask"], dtype=np.bool_),
                bare_ref_mask=np.asarray(data["bare_ref_mask"], dtype=np.bool_),
                config=MakeupDecoupleConfig(
                    character_id=char_id,
                    fitzpatrick_type=int(manifest.params.get("fitzpatrick_type", 3)),
                ),
                expect_bare_skin=bool(manifest.params.get("expect_bare_skin", False)),
                raise_on_quality_fail=True,
            )
        mpack.save_npz(out_dir / "makeup_decouple_pack.npz")
        subs["makeup_decouple"] = mpack.to_summary_dict()

    summary["subpipelines"] = subs
    summary["passed"] = True
    summary_json_p = out_dir / "physio_av_gravity_dermal_summary.json"
    output_paths: dict[str, str] = {"summary_json": str(summary_json_p)}
    if audio_raw:
        output_paths["autonomic_physio_json"] = str(out_dir / "autonomic_physio_track.json")
        output_paths["autonomic_physio_npz"] = str(out_dir / "autonomic_physio_track.npz")
    if mesh_raw:
        output_paths["gravity_free_rest_pose_npz"] = str(out_dir / "gravity_free_rest_pose.npz")
    if makeup_raw:
        output_paths["makeup_decouple_pack_npz"] = str(out_dir / "makeup_decouple_pack.npz")
    summary["output_paths"] = output_paths
    summary_json_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


__all__ = [
    "handle_muscle_detail_recon",
    "handle_oral_auricular_micro_groom",
    "handle_physio_av_gravity_dermal",
]
