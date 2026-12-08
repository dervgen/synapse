"""Unit tests for RFC 0120 / SYN-RFC-0073 couture-synth CLI, viseme track, and serving routes."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path

import pytest
from dervgen_serving.adapters import ServiceWeightsUnavailableError, get_adapter
from dervgen_serving.schemas import SERVING_SERVICES
from synapse.cli import main_synapse
from synapse.couture import (
    CoutureSynthConfig,
    evaluate_roughness_microsurface,
    run_couture_synth,
)
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.recon.viseme_performance import (
    STANDARD_VISEMES,
    VisemeTrackConfig,
    WordTiming,
    build_wgp21_performance_track,
    extract_word_timings_from_audio,
)


def test_couture_synth_fails_closed_exit30_without_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    monkeypatch.delenv("SYNAPSE_COUTURE_WEIGHTS_DIR", raising=False)
    out_dir = tmp_path / "no_backend"
    rc = main_synapse(
        [
            "couture-synth",
            "--category",
            "blouse",
            "--ref",
            "french_white_silk_blouse_prompt",
            "--out",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == int(ExitCode.BACKEND_UNAVAILABLE)
    assert not (out_dir / "blender_bridge_manifest.json").exists()


def test_couture_synth_cli_dry_run_contract_emits_manifest_and_provenance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    monkeypatch.delenv("SYNAPSE_COUTURE_WEIGHTS_DIR", raising=False)
    out_dir = tmp_path / "silk_blouse"
    rc = main_synapse(
        [
            "couture-synth",
            "--category",
            "blouse",
            "--ref",
            "french_white_silk_blouse_prompt",
            "--out",
            str(out_dir),
            "--dry-run-contract",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["category"] == "blouse"
    assert payload["part_count"] == 2
    assert payload["microsurface_report"]["dry_noncoat_compliant"] is True
    assert payload["microsurface_report"]["roughness_shannon_entropy_bits"] >= 2.8
    assert payload["microsurface_report"]["valid_uv_texel_count"] >= 4096

    manifest = json.loads((out_dir / "blender_bridge_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "rfc0120.blender_bridge.v1"
    assert manifest["geometry"]["iso_topological_dual_rest_state"] is True
    assert manifest["geometry"]["offbody_vertex_count"] == manifest["geometry"]["worn_vertex_count"]
    provenance = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["execution_mode"] == "dry_run_contract"


def test_couture_synth_neg12001_rejects_skipped_delighting_and_flat_roughness(
    tmp_path: Path,
) -> None:
    cfg = CoutureSynthConfig(
        category="footwear",
        ref="patent_stiletto_12cm",
        out_dir=tmp_path / "fail_delight",
        delight_enabled=False,
        dry_run_contract=True,
    )
    with pytest.raises(ContractValidationError, match="NEG-120-01"):
        run_couture_synth(cfg)

    # Constant flat roughness map on organic_or_fabric_matte MUST fail microsurface gate.
    flat_grid = [[0.55] * 64 for _ in range(64)]
    rep = evaluate_roughness_microsurface(
        flat_grid,
        None,
        finish_class="organic_or_fabric_matte",
        coat_weight=0.0,
        albedo_min_linear=0.05,
        albedo_max_linear=0.80,
        tangent_normal_hf_energy=0.04,
    )
    assert rep["passed"] is False
    assert rep["roughness_shannon_entropy_bits"] < 0.01


def test_wgp21_viseme_performance_track_phase_locked_wav_and_neg12007(tmp_path: Path) -> None:
    words = [
        WordTiming(word="mama", start_s=0.0, end_s=0.4, rms_energy=0.8),
        WordTiming(word="mirror", start_s=0.45, end_s=0.95, rms_energy=0.7),
    ]
    track = build_wgp21_performance_track(words, VisemeTrackConfig(), out_dir=tmp_path)
    assert track["schema_version"] == "wgp.2.1.performance_track"
    assert track["clock_source"] == "aether::audio::AudioSampleClock"
    assert len(track["viseme_names"]) == len(STANDARD_VISEMES) == 15
    assert track["pre_roll_s"] >= 0.75
    assert track["provenance"]["license_tier"] == "research_only"
    assert len(track["frames"]) >= 50
    assert (tmp_path / "performance_track.wgp21.json").is_file()

    # Real 48 kHz WAV PCM extraction computes non-zero RMS energy and exact sample rate.
    wav_path = tmp_path / "dialogue_48k.wav"
    sr = 48000
    n_samples = sr // 2
    samples = [int(12000 * math.sin(2.0 * math.pi * 220.0 * i / sr)) for i in range(n_samples)]
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))

    extracted, detected_sr = extract_word_timings_from_audio(
        wav_path, transcript_hint="mama mirror"
    )
    assert detected_sr == 48000
    assert len(extracted) == 2
    assert extracted[0].rms_energy > 0.1

    # Fail-closed ExitCode 30 when no Whisper backend installed and no transcript_hint given.
    with pytest.raises(BackendUnavailableError) as exc_info:
        extract_word_timings_from_audio(wav_path, backend="missing_whisper_backend")
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # NEG-120-07: unlocking AudioSampleClock or drift > 25 ms must fail-closed.
    with pytest.raises(ContractValidationError, match="NEG-120-07"):
        build_wgp21_performance_track(words, VisemeTrackConfig(lock_to_audio_sample_clock=False))
    with pytest.raises(ContractValidationError, match="NEG-120-07"):
        build_wgp21_performance_track(words, VisemeTrackConfig(max_sync_error_ms=40.0))


def test_dervgen_serving_registers_couture_synth_and_motion_extract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "couture_synth" in SERVING_SERVICES
    assert "motion_extract" in SERVING_SERVICES

    monkeypatch.delenv("SYNAPSE_COUTURE_WEIGHTS_DIR", raising=False)
    monkeypatch.delenv("DERVGEN_RECON_WORKER_GVHMR", raising=False)

    couture_adapter = get_adapter("couture_synth", allow_mock=False)
    with pytest.raises(ServiceWeightsUnavailableError):
        couture_adapter._infer_torch({"category": "blouse", "ref": "silk"}, {})

    motion_adapter = get_adapter("motion_extract", allow_mock=False)
    with pytest.raises(ServiceWeightsUnavailableError):
        motion_adapter._infer_torch({"video_path": "clip.mp4"}, {})
