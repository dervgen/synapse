"""Tests for SYN-RFC-0075 hymotion_client, CLI text-to-motion, JobBundle stage & CAS verifier."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.schemas import encode_ndarray
from dervgen_serving.server import create_http_server
from dervgen_serving.studio_adapters import ReconModelRunnerRegistry
from synapse.cli import main as cli_main
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.mocap.hymotion_client import (
    HyMotionRunnerRegistry,
    TextToMotionConfig,
    generate_text_to_motion,
)
from synapse.mocap.hymotion_codec import O6DP_DIM, build_synthetic_o6dp_walk_fixture
from synapse.pipeline.bundle_worker import JobBundleWorker
from synapse.pipeline.manifest import BundleManifest
from synapse.recon.types import MocapKinematics


class TestHyMotionClientAndCli:
    """Verify hymotion_client HTTP/hook transport, exit codes, CLI --json & JobBundle stage."""

    def test_client_fail_closed_policy_and_backend_unavailable(self) -> None:
        # NEG-HM01: commercial_only=True -> ExitCode 10
        with pytest.raises(ContractValidationError) as exc_c:
            generate_text_to_motion(
                "walk forward",
                config=TextToMotionConfig(commercial_only=True, territory="US", allow_mock=True),
            )
        assert exc_c.value.exit_code == ExitCode.CONTRACT_ERROR

        # NEG-HM01: EU country code DE -> ExitCode 10
        with pytest.raises(ContractValidationError) as exc_eu:
            generate_text_to_motion(
                "walk forward",
                config=TextToMotionConfig(
                    commercial_only=False,
                    allow_restricted_community=True,
                    territory="DE",
                    allow_mock=True,
                ),
            )
        assert exc_eu.value.exit_code == ExitCode.CONTRACT_ERROR

        # NEG-HM02: no serving_url and allow_mock=False -> ExitCode 30
        with pytest.raises(BackendUnavailableError) as exc_b:
            generate_text_to_motion(
                "walk forward",
                config=TextToMotionConfig(
                    commercial_only=False,
                    allow_restricted_community=True,
                    territory="US",
                    allow_mock=False,
                ),
            )
        assert exc_b.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    def test_client_live_http_roundtrip_with_serving_engine(self, tmp_path: Path) -> None:
        def _fake_serving_runner(
            _model_dir: Path | None,
            inputs: dict[str, Any],
            _params: dict[str, Any],
        ) -> dict[str, Any]:
            n_frames = int(inputs["num_frames"])
            o6dp = build_synthetic_o6dp_walk_fixture(num_frames=n_frames)
            return {
                "o6dp": encode_ndarray(o6dp.astype(np.float32)),
                "inference_backend": "http_live_test_runner",
                "peak_vram_gb": 15.2,
            }

        ReconModelRunnerRegistry.register("hy_motion_1_0_lite", _fake_serving_runner)
        srv = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "cas", allow_mock=False)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            res = generate_text_to_motion(
                "a person walks forward steadily",
                config=TextToMotionConfig(
                    model_id="hy_motion_1_0_lite",
                    duration_sec=3.0,
                    serving_url=f"http://127.0.0.1:{port}",
                    output_dir=tmp_path / "out",
                    commercial_only=False,
                    allow_restricted_community=True,
                    territory="US",
                ),
            )
            assert res.is_mock is False
            assert res.kinematics.frame_count == 90
            assert res.kinematics.provenance == "hy_motion_1_0_lite"
            assert res.motion_npz_path is not None and res.motion_npz_path.is_file()
            loaded = MocapKinematics.from_npz(res.motion_npz_path)
            assert loaded.provenance == "hy_motion_1_0_lite"
            assert loaded.license_id == "Tencent-HY-Motion-1.0-Community"
        finally:
            srv.shutdown()
            srv.server_close()
            ReconModelRunnerRegistry.unregister("hy_motion_1_0_lite")

    def test_cli_text_to_motion_json_and_job_bundle_stage(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        out_cli = tmp_path / "cli_out"
        rc = cli_main(
            [
                "--json",
                "recon",
                "text-to-motion",
                "--prompt",
                "walk forward and wave",
                "--duration",
                "2.0",
                "--no-commercial-only",
                "--allow-restricted-community",
                "--territory",
                "US",
                "--allow-mock",
                "--output",
                str(out_cli),
            ]
        )
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "ok"
        assert payload["frame_count"] == 60
        assert payload["provenance"] == "hy_motion_1_0_lite"
        assert Path(payload["motion_npz"]).is_file()

        # EU territory via CLI -> ExitCode 10 + JSON error
        rc_eu = cli_main(
            [
                "--json",
                "recon",
                "text-to-motion",
                "--prompt",
                "walk",
                "--no-commercial-only",
                "--allow-restricted-community",
                "--territory",
                "FR",
                "--allow-mock",
            ]
        )
        assert rc_eu == int(ExitCode.CONTRACT_ERROR)
        err_json = json.loads(capsys.readouterr().out)
        assert err_json["agent_fix_hint"]

        # JobBundleWorker text_to_motion stage execution
        out_stage = tmp_path / "stage_out"
        manifest = BundleManifest(
            job_id="hm-stage-01",
            stage="text_to_motion",
            inputs={"prompt": "jog in place"},
            outputs={"motion_dir": str(out_stage)},
            params={
                "model_id": "hy_motion_1_0_lite",
                "duration_sec": 2.0,
                "commercial_only": False,
                "allow_restricted_community": True,
                "territory": "SG",
                "allow_mock": True,
            },
        )
        worker = JobBundleWorker()
        stage_res = worker.execute(manifest)
        assert stage_res.exit_code == 0
        assert stage_res.status == "success"
        motion_entry = stage_res.output_files["motion_npz"]
        motion_npz = Path(motion_entry.path)
        assert motion_npz.is_file()
        loaded_stage = MocapKinematics.from_npz(motion_npz)
        assert loaded_stage.frame_count == 60
        assert loaded_stage.provenance == "hy_motion_1_0_lite"

        # Clean up any leftover hook registry
        HyMotionRunnerRegistry.clear()

    def test_fetch_hymotion_assets_verify_modes(self, tmp_path: Path) -> None:
        script = Path(__file__).resolve().parents[1] / "scripts" / "fetch_hymotion_assets.py"
        # Empty CAS -> ExitCode 20
        proc_empty = subprocess.run(
            [
                sys.executable,
                str(script),
                "--cas-dir",
                str(tmp_path / "empty"),
                "--verify",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_empty.returncode == 20
        rep_empty = json.loads(proc_empty.stdout)
        assert rep_empty["ok"] is False
        assert rep_empty["missing"]

        # Populated verified CAS -> ExitCode 0
        cas = tmp_path / "valid_cas"
        stats_dir = cas / "hy_motion_1_0" / "stats"
        dit_dir = cas / "hy_motion_1_0" / "HY-Motion-1.0-Lite"
        qwen_dir = cas / "qwen3_8b"
        clip_dir = cas / "clip_vit_large_patch14"
        for d in (stats_dir, dit_dir, qwen_dir, clip_dir):
            d.mkdir(parents=True)
        np.save(stats_dir / "Mean.npy", np.zeros(O6DP_DIM))
        np.save(stats_dir / "Std.npy", np.ones(O6DP_DIM))
        (dit_dir / "model.safetensors").write_bytes(b"weights")
        (qwen_dir / "config.json").write_text("{}", encoding="utf-8")
        (clip_dir / "config.json").write_text("{}", encoding="utf-8")
        sha_map = {
            "Mean.npy": hashlib.sha256((stats_dir / "Mean.npy").read_bytes()).hexdigest(),
            "Std.npy": hashlib.sha256((stats_dir / "Std.npy").read_bytes()).hexdigest(),
        }
        (stats_dir / "sha256.json").write_text(json.dumps(sha_map), encoding="utf-8")

        proc_ok = subprocess.run(
            [sys.executable, str(script), "--cas-dir", str(cas), "--verify", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc_ok.returncode == 0
        rep_ok = json.loads(proc_ok.stdout)
        assert rep_ok["ok"] is True
        assert set(rep_ok["verified_hashes"].keys()) == {"Mean.npy", "Std.npy"}
