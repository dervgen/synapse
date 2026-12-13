# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""CLI subcommands ``synapse audio-physio {extract,synth}`` (SYN-RFC-0083)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from synapse.cli.common import (
    AssetNotFoundError,
    ContractValidationError,
    ExitCode,
    SynapseError,
    _run_with_json_mode,
)
from synapse.errors import BackendUnavailableError


def register_audio_physio_subparser(
    subparsers: Any,
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register ``synapse audio-physio {extract,synth}`` subcommand tree."""
    parents = [json_parent] if json_parent is not None else []
    ap_parser = subparsers.add_parser(
        "audio-physio",
        help="SYN-RFC-0083 paralinguistic audio synthesis & 48 kHz Audio-to-Physio curves",
        parents=parents,
    )
    ap_sub = ap_parser.add_subparsers(dest="audio_physio_command")

    ext_p = ap_sub.add_parser(
        "extract",
        help="Extract 48 kHz clock-locked autonomic physiological curves from WAV/NPZ audio",
        parents=parents,
    )
    ext_p.add_argument("--audio", required=True, help="Input mono/stereo WAV or NPZ waveform")
    ext_p.add_argument("--out", "-o", required=True, help="Output directory for JSON + NPZ track")
    ext_p.add_argument(
        "--fps", type=float, default=60.0, help="Output video frame rate (default 60)"
    )
    ext_p.add_argument("--character-id", default="actor_01", help="Actor identifier")
    ext_p.add_argument(
        "--unlocked-clock",
        action="store_true",
        default=False,
        help="Simulate unlocked AudioSampleClock (exercises NEG-AV83-01 Exit 40 fail-closed)",
    )

    syn_p = ap_sub.add_parser(
        "synth",
        help="Invoke nonverbal_audio_synth serving adapter (SPDX clean-room + Exit 30 fail-closed)",
        parents=parents,
    )
    syn_p.add_argument(
        "--tags",
        required=True,
        help="Comma-separated paralinguistic tags (breath_in,breath_out,pant,gasp,sigh,groan,swallow)",
    )
    syn_p.add_argument("--serving-url", default="", help="Optional dervgen_serving HTTP endpoint")
    syn_p.add_argument(
        "--weight-license", default="Apache-2.0", help="Requested model SPDX license"
    )
    syn_p.add_argument("--commercial-only", action="store_true", default=True)
    syn_p.add_argument("--allow-non-commercial", action="store_true", default=False)
    return ap_parser  # type: ignore[no-any-return]


def _cmd_audio_physio_extract(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.audio_physio import (
        STANDARD_AUDIO_SAMPLE_RATE_HZ,
        AudioPhysioExtractionConfig,
        extract_audio_physio_track,
        load_wav_mono,
        verify_audio_physio_track,
    )

    audio_path = Path(str(args.audio))
    if not audio_path.is_file():
        raise AssetNotFoundError(
            f"Audio file not found: {audio_path}",
            agent_fix_hint="Provide an existing .wav or .npz audio input via --audio.",
        )

    if audio_path.suffix.lower() == ".npz":
        with np.load(audio_path, allow_pickle=False) as data:
            if "waveform" not in data:
                raise ContractValidationError(
                    f"NPZ audio input {audio_path} missing 'waveform' array.",
                    agent_fix_hint="Save waveform float32 array under key 'waveform' and optional 'sample_rate_hz'.",
                )
            wav = np.asarray(data["waveform"], dtype=np.float32)
            sr = (
                int(np.asarray(data["sample_rate_hz"]).item())
                if "sample_rate_hz" in data
                else STANDARD_AUDIO_SAMPLE_RATE_HZ
            )
    else:
        wav, sr = load_wav_mono(audio_path)

    cfg = AudioPhysioExtractionConfig(
        output_fps=float(args.fps),
        character_id=str(args.character_id),
        clock_locked=not bool(args.unlocked_clock),
        require_clock_lock=True,
    )
    track = extract_audio_physio_track(wav, sample_rate_hz=sr, config=cfg)
    ver = verify_audio_physio_track(track, raise_on_fail=True)

    out_dir = Path(str(args.out))
    json_path = track.save_json(out_dir / "autonomic_physio_track.json")
    npz_path = track.save_npz(out_dir / "autonomic_physio_track.npz")
    return {
        "status": "ok",
        "character_id": track.character_id,
        "num_frames": len(track.frames),
        "sample_rate_hz": track.clock.sample_rate_hz,
        "clock_locked": track.clock.clock_locked,
        "sync_drift_ms": round(track.clock.sync_drift_ms, 4),
        "mean_respiration_rate_hz": round(ver.mean_respiration_rate_hz, 4),
        "detected_zero_crossings": len(track.detected_zero_crossings_sec),
        "json_path": str(json_path),
        "npz_path": str(npz_path),
    }


def _cmd_audio_physio_synth(args: argparse.Namespace) -> dict[str, Any]:
    from synapse.audio_physio.contracts import PARALINGUISTIC_TAGS
    from synapse.models.spdx import is_commercial_spdx_license

    tags = [t.strip().strip("[]").lower() for t in str(args.tags).split(",") if t.strip()]
    valid_set = set(PARALINGUISTIC_TAGS)
    invalid = [t for t in tags if t not in valid_set]
    if not tags or invalid:
        raise ContractValidationError(
            f"Invalid paralinguistic tags: {invalid or 'empty'}.",
            agent_fix_hint=f"Use comma-separated tags from: {', '.join(PARALINGUISTIC_TAGS)}.",
        )

    commercial_only = not bool(getattr(args, "allow_non_commercial", False))
    weight_license = str(getattr(args, "weight_license", "Apache-2.0")).strip()
    if commercial_only and not is_commercial_spdx_license(weight_license):
        raise ContractValidationError(
            f"NEG-AV83-06: non-commercial audio license '{weight_license}' blocked under --commercial-only.",
            agent_fix_hint="Select an Apache-2.0 / MIT / BSD checkpoint or pass --allow-non-commercial.",
            details={"rule_id": "NEG-AV83-06", "weight_license": weight_license},
        )

    serving_url = str(getattr(args, "serving_url", "") or "").strip()
    if not serving_url:
        from synapse.video_legacy import is_strict_production_mode

        if (
            is_strict_production_mode()
            and os.environ.get("SYNAPSE_ALLOW_EXPERIMENTAL", "").strip() != "1"
        ):
            from synapse.errors import NotImplementedStageError

            raise NotImplementedStageError(
                "NEG-239-02: nonverbal_audio_synth is experimental_worker_only and blocked in "
                "strict production mode without a live worker endpoint (exit_code=50).",
                agent_fix_hint="Configure --serving-url with a live worker or unset SYNAPSE_STRICT_PRODUCTION.",
                details={
                    "service": "nonverbal_audio_synth",
                    "runtime_tier": "experimental_worker_only",
                },
            )
        raise BackendUnavailableError(
            "NEG-AV83-06: nonverbal_audio_synth serving backend/weights unavailable; "
            "synthetic sine-wave fallback is prohibited (fail-closed Exit 30).",
            agent_fix_hint=(
                "Start dervgen_serving with nonverbal_audio_synth weights and pass --serving-url."
            ),
            details={"rule_id": "NEG-AV83-06", "service": "nonverbal_audio_synth"},
        )

    from synapse.bridge.foundary_client import FoundaryClient, HttpFoundaryTransport

    client = FoundaryClient(HttpFoundaryTransport(serving_url=serving_url, allow_loopback=True))
    resp = client.infer(
        "nonverbal_audio_synth",
        inputs={"tags": tags},
        params={"commercial_only": commercial_only, "weight_license": weight_license},
    )
    if resp.status != "ok":
        raise BackendUnavailableError(
            f"nonverbal_audio_synth backend error: {resp.error_message}",
            agent_fix_hint="Verify dervgen_serving nonverbal_audio_synth weights and healthz.",
        )
    return {"status": "ok", "service": "nonverbal_audio_synth", "outputs": resp.outputs}


def dispatch_audio_physio(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    ap_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse audio-physio`` subcommands."""
    sub = getattr(parsed, "audio_physio_command", None)
    if sub == "extract":
        return _run_with_json_mode(_cmd_audio_physio_extract, parsed, json_mode, trace_ctx)
    if sub == "synth":
        return _run_with_json_mode(_cmd_audio_physio_synth, parsed, json_mode, trace_ctx)

    err = SynapseError(
        "Missing audio-physio subcommand (extract|synth).",
        ExitCode.CONTRACT_ERROR,
        "Use 'synapse audio-physio extract --help' or 'synapse audio-physio synth --help'.",
    )
    if json_mode:
        json.dump(err.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
        print()
    else:
        ap_parser.print_help()
    return int(err.exit_code)
