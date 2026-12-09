"""Tests for SYN-RFC-0076 / PR-EV06B: generative API eval probe builder (G01-G04)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from synapse.errors import ExitCode
from synapse.models.decontam import DecontamLock, DecontamLockEntry, save_decontam_lock

from scripts.generate_eval_probes import main as probes_main

REPO_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_YAML = REPO_ROOT / "benchmarks" / "motion_bench" / "google_flow_prompts.yaml"


def test_generate_eval_probes_dry_run_offline_exit_0(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR-EV06B Done Definition: --dry-run-offline --json builds compliant G01-G04 probe manifest."""
    out_manifest = tmp_path / "manifest_probes_v1.json"
    rc = probes_main(
        [
            "--prompts-yaml",
            str(PROMPTS_YAML),
            "--out-manifest",
            str(out_manifest),
            "--dry-run-offline",
            "--num-frames",
            "17",
            "--holdout-deg",
            "20.0",
            "--json",
        ]
    )
    assert rc == int(ExitCode.OK)
    summary = json.loads(capsys.readouterr().out)
    assert summary["status"] == "ok"
    assert summary["clip_count"] == 4
    assert summary["video_model"] == "wan4_open"
    assert summary["image_model"] == "flux"
    assert summary["is_synthetic_probe"] is True
    assert summary["training_allowed"] is False

    manifest = json.loads(out_manifest.read_text(encoding="utf-8"))
    assert len(manifest["clips"]) == 4
    slot_ids = [c["slot_id"] for c in manifest["clips"]]
    assert slot_ids == [
        "G01_flow_studio_walk",
        "G02_flow_tracking_run",
        "G03_flow_turn_gesture",
        "G04_flow_boxing_combo",
    ]
    for clip in manifest["clips"]:
        assert clip["is_synthetic_probe"] is True
        assert clip["source_provenance"] == "ai_generated_api"
        assert clip["holdout_separation_deg"] >= 15.0
        assert (clip["frame_count"] - 1) % 4 == 0
        assert len(clip["video_sha256"]) == 64


def test_generate_eval_probes_contract_and_backend_gates(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """PR-EV06B negative gates: non-4k+1 (10), holdout<15 (10), missing serving-url (30), SimHash collision (60)."""
    out_manifest = tmp_path / "bad.json"

    # 1. Non-4k+1 frame length -> ExitCode 10
    rc_frames = probes_main(
        [
            "--out-manifest",
            str(out_manifest),
            "--dry-run-offline",
            "--num-frames",
            "16",
            "--json",
        ]
    )
    assert rc_frames == int(ExitCode.CONTRACT_ERROR)
    assert json.loads(capsys.readouterr().out)["exit_code"] == int(ExitCode.CONTRACT_ERROR)

    # 2. Holdout < 15 deg -> ExitCode 10
    rc_holdout = probes_main(
        [
            "--out-manifest",
            str(out_manifest),
            "--dry-run-offline",
            "--holdout-deg",
            "10.0",
            "--json",
        ]
    )
    assert rc_holdout == int(ExitCode.CONTRACT_ERROR)
    capsys.readouterr()

    # 3. Missing --serving-url without --dry-run-offline -> ExitCode 30
    rc_backend = probes_main(
        [
            "--out-manifest",
            str(out_manifest),
            "--json",
        ]
    )
    assert rc_backend == int(ExitCode.BACKEND_UNAVAILABLE)
    err_30 = json.loads(capsys.readouterr().out)
    assert err_30["exit_code"] == int(ExitCode.BACKEND_UNAVAILABLE)
    assert "agent_fix_hint" in err_30

    # 4. SimHash64 collision in image_perceptual_2d lock -> ExitCode 60
    good_out = tmp_path / "good.json"
    assert (
        probes_main(
            [
                "--out-manifest",
                str(good_out),
                "--dry-run-offline",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()
    first_clip = json.loads(good_out.read_text(encoding="utf-8"))["clips"][0]

    lock_file = tmp_path / "collide.lock.json"
    save_decontam_lock(
        DecontamLock(
            hamming_threshold=6,
            locked_benchmarks=["web-nb3-v1"],
            entries=[
                DecontamLockEntry(
                    benchmark="web-nb3-v1",
                    task_id="EXISTING_CLIP",
                    sha256="f" * 64,
                    geometry_simhash64=first_clip["simhash64"],
                    hash_space="image_perceptual_2d",
                )
            ],
        ),
        lock_file,
    )
    rc_col = probes_main(
        [
            "--out-manifest",
            str(tmp_path / "col_out.json"),
            "--lock-path",
            str(lock_file),
            "--dry-run-offline",
            "--json",
        ]
    )
    assert rc_col == int(ExitCode.REWARD_HACKING)
    assert json.loads(capsys.readouterr().out)["exit_code"] == int(ExitCode.REWARD_HACKING)
