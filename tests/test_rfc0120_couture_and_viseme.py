"""Unit tests for RFC 0120 / SYN-RFC-0073 couture-synth CLI and WGP 2.1 viseme track."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.cli import main_synapse
from synapse.couture import CoutureSynthConfig, run_couture_synth
from synapse.errors import ContractValidationError
from synapse.recon.viseme_performance import (
    STANDARD_VISEMES,
    VisemeTrackConfig,
    WordTiming,
    build_wgp21_performance_track,
)


def test_couture_synth_cli_emits_iso_topological_manifest_and_provenance(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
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
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["category"] == "blouse"
    assert payload["part_count"] == 2
    assert payload["microsurface_report"]["dry_noncoat_compliant"] is True
    assert payload["microsurface_report"]["roughness_shannon_entropy_bits"] >= 2.8

    manifest = json.loads((out_dir / "blender_bridge_manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "rfc0120.blender_bridge.v1"
    assert manifest["geometry"]["iso_topological_dual_rest_state"] is True
    assert manifest["geometry"]["offbody_vertex_count"] == manifest["geometry"]["worn_vertex_count"]
    assert (out_dir / "provenance.json").is_file()


def test_couture_synth_neg12001_rejects_skipped_delighting(tmp_path: Path) -> None:
    cfg = CoutureSynthConfig(
        category="footwear",
        ref="patent_stiletto_12cm",
        out_dir=tmp_path / "fail_delight",
        delight_enabled=False,
    )
    with pytest.raises(ContractValidationError, match="NEG-120-01"):
        run_couture_synth(cfg)


def test_wgp21_viseme_performance_track_phase_locked_and_neg12007(tmp_path: Path) -> None:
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

    # NEG-120-07: unlocking AudioSampleClock or drift > 25 ms must fail-closed.
    with pytest.raises(ContractValidationError, match="NEG-120-07"):
        build_wgp21_performance_track(words, VisemeTrackConfig(lock_to_audio_sample_clock=False))
    with pytest.raises(ContractValidationError, match="NEG-120-07"):
        build_wgp21_performance_track(words, VisemeTrackConfig(max_sync_error_ms=40.0))
