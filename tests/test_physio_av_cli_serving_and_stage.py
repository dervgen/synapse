# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tests for SYN-RFC-0083 CLI, Stage #40, and Serving #43 nonverbal_audio_synth (NEG-AV83-06)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from dervgen_serving._adapters.audio_physio import NonverbalAudioSynthAdapter
from dervgen_serving._adapters.base import ServiceWeightsUnavailableError
from dervgen_serving._adapters.embed_registry import get_adapter
from dervgen_serving._studio.security import CommercialLicenseViolationError
from dervgen_serving.schemas import SERVING_SERVICES
from synapse.audio_physio import (
    STANDARD_AUDIO_SAMPLE_RATE_HZ,
    save_wav_mono,
    synthesize_deterministic_dsp_probe,
)
from synapse.cli._app import main_synapse
from synapse.errors import ExitCode
from synapse.pipeline.bundle_worker import BundleManifest, get_registered_stages
from synapse.pipeline.stages.human_detail import handle_physio_av_gravity_dermal
from synapse.recon.gravity_dermal import (
    GRAVITY_STANDING_MPS2,
    build_soft_tissue_phantom_tet_mesh,
    solve_forward_static_equilibrium,
    synthesize_face_makeup_probe,
)
from synapse.recon.muscle_detail.contracts import TissueZoneId


def test_serving_43_nonverbal_audio_synth_fail_closed_and_spdx(tmp_path: Path) -> None:
    """NEG-AV83-06: nonverbal_audio_synth blocks NC licenses & fails closed without weights."""
    assert "nonverbal_audio_synth" in SERVING_SERVICES
    adapter = get_adapter("nonverbal_audio_synth", cas_dir=tmp_path, allow_mock=False)
    assert isinstance(adapter, NonverbalAudioSynthAdapter)
    assert adapter.commercial_allowed is True
    assert adapter.runtime_ready() is False

    # Missing weights MUST raise ServiceWeightsUnavailableError (never fabricate fake sine waves)
    with pytest.raises(ServiceWeightsUnavailableError):
        adapter.infer({"tags": ["pant", "sigh"]}, {"commercial_only": True})

    # Non-commercial weight license MUST be blocked by commercial firewall
    with pytest.raises(CommercialLicenseViolationError):
        adapter.infer(
            {"tags": ["pant"]},
            {"commercial_only": True, "weight_license": "CC-BY-NC-4.0"},
        )

    # Unsupported paralinguistic tag MUST raise ValueError
    with pytest.raises(ValueError, match="Unsupported paralinguistic tag"):
        adapter.infer({"tags": ["unsupported_tag"]}, {"commercial_only": True})

    # Explicit server-side mock contract test returns tagged is_mock=True with empty audio
    mock_adapter = get_adapter("nonverbal_audio_synth", cas_dir=tmp_path, allow_mock=True)
    res = mock_adapter.infer({"tags": ["gasp", "swallow"]}, {})
    assert res["is_mock"] is True
    assert res["weights_loaded"] is False
    assert res["waveform_48khz_b64"] == ""


def test_cli_audio_physio_extract_and_synth_exit_codes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI audio-physio extract succeeds with --json; synth enforces Exit 10 & Exit 30."""
    wav, _, _ = synthesize_deterministic_dsp_probe("pant_fast", duration_sec=2.0, breath_hz=1.5)
    wav_path = save_wav_mono(tmp_path / "pant.wav", wav, STANDARD_AUDIO_SAMPLE_RATE_HZ)
    out_dir = tmp_path / "audio_out"

    rc = main_synapse(
        [
            "--json",
            "audio-physio",
            "extract",
            "--audio",
            str(wav_path),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == int(ExitCode.OK)
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "ok"
    assert payload["clock_locked"] is True
    assert Path(payload["json_path"]).is_file()
    assert Path(payload["npz_path"]).is_file()

    # Unlocked clock fails closed with Exit 40
    rc_unlock = main_synapse(
        [
            "--json",
            "audio-physio",
            "extract",
            "--audio",
            str(wav_path),
            "--out",
            str(tmp_path / "audio_unlock"),
            "--unlocked-clock",
        ]
    )
    assert rc_unlock == int(ExitCode.CIRCUIT_BREAKER)
    _ = capsys.readouterr()

    # Synth with non-commercial license fails closed with Exit 10
    rc_nc = main_synapse(
        [
            "--json",
            "audio-physio",
            "synth",
            "--tags",
            "pant,sigh",
            "--weight-license",
            "CC-BY-NC-4.0",
        ]
    )
    assert rc_nc == int(ExitCode.CONTRACT_ERROR)
    _ = capsys.readouterr()

    # Synth with commercial license but missing serving endpoint fails closed with Exit 30
    rc_30 = main_synapse(
        [
            "--json",
            "audio-physio",
            "synth",
            "--tags",
            "pant,sigh",
            "--weight-license",
            "Apache-2.0",
        ]
    )
    assert rc_30 == int(ExitCode.BACKEND_UNAVAILABLE)
    _ = capsys.readouterr()


def test_cli_recon_invert_gravity_and_decouple_makeup_and_stage_40(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI invert-gravity, decouple-makeup, and Stage #40 run cleanly end-to-end."""
    assert "physio_av_gravity_dermal" in set(get_registered_stages())

    # Prepare gravity mesh NPZ
    rest, tets, fixed_mask, zone_ids = build_soft_tissue_phantom_tet_mesh(
        TissueZoneId.kBreastMammary
    )
    scan_1g, _, _ = solve_forward_static_equilibrium(
        rest, tets, fixed_mask, zone_ids, GRAVITY_STANDING_MPS2
    )
    mesh_npz = tmp_path / "scan_1g.npz"
    np.savez(
        mesh_npz,
        scan_positions=scan_1g,
        tets=tets,
        fixed_mask=fixed_mask,
        zone_ids=zone_ids,
    )

    rc_g = main_synapse(
        [
            "--json",
            "recon",
            "invert-gravity",
            "--mesh-npz",
            str(mesh_npz),
            "--out",
            str(tmp_path / "grav_out"),
        ]
    )
    assert rc_g == int(ExitCode.OK)
    g_out = json.loads(capsys.readouterr().out)
    assert g_out["passed"] is True
    assert g_out["standing_replay_rmse_mm"] <= 0.6

    # Prepare makeup NPZ
    img, lip_m, eye_m, fnd_m, ref_m = synthesize_face_makeup_probe(4, apply_makeup=True, size=48)
    mk_npz = tmp_path / "face_makeup.npz"
    np.savez(
        mk_npz,
        observed_rgb=img,
        lip_mask=lip_m,
        eye_mask=eye_m,
        foundation_mask=fnd_m,
        bare_ref_mask=ref_m,
    )

    rc_m = main_synapse(
        [
            "--json",
            "recon",
            "decouple-makeup",
            "--input-npz",
            str(mk_npz),
            "--fitzpatrick",
            "4",
            "--out",
            str(tmp_path / "mk_out"),
        ]
    )
    assert rc_m == int(ExitCode.OK)
    m_out = json.loads(capsys.readouterr().out)
    assert m_out["passed"] is True
    assert m_out["recon_psnr_db"] >= 34.0

    # Stage #40 combined execution
    wav, _, _ = synthesize_deterministic_dsp_probe("breath_slow", duration_sec=2.0, breath_hz=0.5)
    wav_path = save_wav_mono(tmp_path / "stage_breath.wav", wav, STANDARD_AUDIO_SAMPLE_RATE_HZ)
    stage_out = tmp_path / "stage_out"
    manifest = BundleManifest(
        job_id="job_av83_01",
        stage="physio_av_gravity_dermal",
        inputs={
            "audio_wav": str(wav_path),
            "mesh_npz": str(mesh_npz),
            "makeup_npz": str(mk_npz),
        },
        outputs={"output_dir": str(stage_out)},
        params={"character_id": "hero_av83", "fitzpatrick_type": 4},
    )
    res = handle_physio_av_gravity_dermal(manifest)
    assert res["passed"] is True
    assert (stage_out / "physio_av_gravity_dermal_summary.json").is_file()
