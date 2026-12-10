"""Tests for PR-M92-05: JobBundleWorker stages, video_to_asset, CLI exit codes & JSON schemas."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from synapse.cli._app import main_synapse
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ExitCode,
)
from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence
from synapse.pipeline.bundle_worker import BundleManifest, JobBundleWorker
from synapse.pipeline.stages.core import handle_fgpp_validate, handle_neural_video_generate
from synapse.pipeline.stages.inspect import handle_inspect_refine
from synapse.pipeline.stages.recon import handle_delight_albedo, handle_kinematic_distill
from synapse.pipeline.video_to_asset import (
    DonorVaultConnector,
    RenderFarmConnector,
    run_video_to_asset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _capture_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with patch("sys.stdout", out_buf), patch("sys.stderr", err_buf):
        rc = main_synapse(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


def test_inspect_refine_never_overwrites_mesh_path_with_json(tmp_path: Path) -> None:
    """outputs['refined_mesh'] with mesh extension receives valid mesh; JSON goes to refine_report.json."""
    mesh_in = tmp_path / "input.obj"
    mesh_in.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n",
        encoding="utf-8",
    )
    refined_obj = tmp_path / "out" / "refined.obj"
    manifest = BundleManifest(
        job_id="refine-obj-1",
        stage="inspect_refine",
        inputs={"mesh": str(mesh_in)},
        outputs={"refined_mesh": str(refined_obj)},
        params={"report": {"asset_id": "m1", "defects": []}},
    )
    res = handle_inspect_refine(manifest)
    assert refined_obj.is_file()
    raw_mesh_text = refined_obj.read_text(encoding="utf-8")
    assert not raw_mesh_text.lstrip().startswith("{")
    assert "v 0 0 0" in raw_mesh_text

    report_path = Path(res["output_paths"]["refine_report"])
    assert report_path.is_file()
    assert report_path.name == "refine_report.json"
    parsed_report = json.loads(report_path.read_text(encoding="utf-8"))
    assert parsed_report["status"] == "completed"
    assert parsed_report["gate_result"]["passed"] is True


def test_fgpp_validate_rejects_bad_rotation_matrix_and_nan_exr(tmp_path: Path) -> None:
    """fgpp_validate checks rotation determinant and full import_fgpp channel finiteness."""
    fgpp_dir = tmp_path / "bad_rot"
    fgpp_dir.mkdir()
    cam = CameraParams(width=16, height=16, fx=16.0, fy=16.0, cx=8.0, cy=8.0)
    cam.view_matrix = np.diag([-1.0, 1.0, 1.0, 1.0])  # det = -1 (left-handed!)
    seq = FGPPSequence(
        scene_id="bad_rot",
        fps=24.0,
        frames=[FGPPFrame(frame_index=0, camera=cam, depth=np.ones((16, 16), dtype=np.float32))],
    )
    seq.save_metadata(fgpp_dir)

    worker = JobBundleWorker()
    res = worker.execute(
        BundleManifest(job_id="fgpp-bad", stage="fgpp_validate", inputs={"fgpp_dir": str(fgpp_dir)})
    )
    assert res.exit_code == int(ExitCode.CONTRACT_ERROR)
    assert "determinant" in res.message.lower()

    # Valid metadata + mock NaN EXR frame fails closed with exit 10
    fgpp_nan = tmp_path / "nan_exr"
    fgpp_nan.mkdir()
    good_cam = CameraParams(width=4, height=4, fx=4.0, fy=4.0, cx=2.0, cy=2.0)
    good_seq = FGPPSequence(
        scene_id="nan_exr",
        fps=24.0,
        frames=[FGPPFrame(frame_index=0, camera=good_cam, depth=np.ones((4, 4), dtype=np.float32))],
    )
    good_seq.save_metadata(fgpp_nan)
    (fgpp_nan / "frame_0000.exr").write_bytes(b"placeholder")

    nan_frame = FGPPFrame(
        frame_index=0,
        camera=good_cam,
        depth=np.full((4, 4), np.nan, dtype=np.float32),
    )
    nan_seq = FGPPSequence(scene_id="nan_exr", fps=24.0, frames=[nan_frame])
    with (
        patch("synapse.fgpp.io.import_fgpp", return_value=nan_seq),
        pytest.raises(Exception) as exc_info,
    ):
        handle_fgpp_validate(
            BundleManifest(
                job_id="fgpp-nan",
                stage="fgpp_validate",
                inputs={"fgpp_dir": str(fgpp_nan)},
            )
        )
    assert "NaN/Inf" in str(exc_info.value)


def test_neural_video_generate_fails_closed_without_explicit_backend() -> None:
    """Unspecified adapter + no backend URL/weights must fail closed (Exit 30), never silent mock."""
    manifest = BundleManifest(
        job_id="nvg-fail-closed",
        stage="neural_video_generate",
        params={"num_frames": 5, "height": 64, "width": 64},
    )
    with pytest.raises(BackendUnavailableError) as exc_info:
        handle_neural_video_generate(manifest)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_kinematic_distill_missing_inputs_exits_20(tmp_path: Path) -> None:
    """kinematic_distill raises AssetNotFoundError (Exit 20) when skeleton or foot_contacts missing."""
    with pytest.raises(AssetNotFoundError) as exc1:
        handle_kinematic_distill(BundleManifest(job_id="ik-1", stage="kinematic_distill"))
    assert exc1.value.exit_code == ExitCode.RESOURCE_MISSING

    skel_path = tmp_path / "skel.json"
    skel_path.write_text(json.dumps({"joints": ["root", "l_foot", "r_foot"]}), encoding="utf-8")
    with pytest.raises(AssetNotFoundError) as exc2:
        handle_kinematic_distill(
            BundleManifest(
                job_id="ik-2",
                stage="kinematic_distill",
                inputs={"skeleton": str(skel_path)},
            )
        )
    assert exc2.value.exit_code == ExitCode.RESOURCE_MISSING


def test_delight_albedo_reuses_provided_mesh_without_running_recon_pipeline(tmp_path: Path) -> None:
    """When manifest.inputs['mesh'] (.npz) is provided, delight_albedo skips ReconPipeline."""
    frames_path = tmp_path / "frames.npy"
    np.save(frames_path, np.full((2, 16, 16, 3), 0.5, dtype=np.float32))
    mesh_path = tmp_path / "mesh.npz"
    np.savez(
        mesh_path,
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        faces=np.array([[0, 1, 2]], dtype=np.int64),
        normals=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    )
    out_albedo = tmp_path / "albedo.npy"
    with patch("synapse.recon.ReconPipeline") as spy_pipe:
        res = handle_delight_albedo(
            BundleManifest(
                job_id="delight-1",
                stage="delight_albedo",
                inputs={"video_frames": str(frames_path), "mesh": str(mesh_path)},
                outputs={"albedo": str(out_albedo)},
            )
        )
        spy_pipe.assert_not_called()
    assert Path(res["output_paths"]["albedo"]).is_file()


def test_video_to_asset_stage2_skips_stage1_and_uses_injectable_connectors(tmp_path: Path) -> None:
    """stage='stage2' skips Stage 1 and reuses checkpoint; connectors decouple vault & render-farm."""
    src_img = tmp_path / "input.npy"
    np.save(src_img, np.full((16, 16, 3), 0.4, dtype=np.float32))
    out_dir = tmp_path / "v2a_out"

    class _FakeVault:
        def __init__(self) -> None:
            self.calls = 0

        def query_donors(
            self,
            *,
            category: str,
            shape_vec: list[float],
            commercial_only: bool,
            top_k: int = 5,
        ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            self.calls += 1
            return (
                [
                    {
                        "asset_id": "donor_injected_01",
                        "spdx_license_id": "CC0-1.0",
                        "cosine_similarity": 0.91,
                        "category": category,
                    }
                ],
                {"connector": "fake_vault", "match_count": 1},
            )

    class _FakeFarm:
        def __init__(self) -> None:
            self.submitted: list[dict[str, Any]] = []

        def submit_job(self, *, job_payload: dict[str, Any]) -> dict[str, Any]:
            self.submitted.append(job_payload)
            return {
                "stage": "stage4_frame_match_and_parity",
                "executor": "injected_connector",
                "status": "submitted",
                "job_id": "job-fake-42",
            }

    vault = _FakeVault()
    farm = _FakeFarm()
    assert isinstance(vault, DonorVaultConnector)
    assert isinstance(farm, RenderFarmConnector)

    # Run Stage 1 first using injectable DonorVaultConnector
    res_s1 = run_video_to_asset(
        input_path=src_img,
        stage="stage1",
        models="trellis2",
        output_dir=out_dir,
        donor_vault_connector=vault,
    )
    assert vault.calls == 1
    assert res_s1["probe"]["selected_donor_id"] == "donor_injected_01"

    # Now run Stage 2 only — Stage 1 MUST NOT execute again!
    with patch("synapse.pipeline.video_to_asset._stage1_foundary_and_vault") as spy_s1:
        res_s2 = run_video_to_asset(
            input_path=src_img,
            stage="stage2",
            models="trellis2",
            output_dir=out_dir,
            allow_partial_skip=True,
        )
        spy_s1.assert_not_called()
    assert res_s2["stages"]["stage1"]["status"] == "reused_from_checkpoint"
    assert res_s2["probe"]["selected_donor_id"] == "donor_injected_01"

    # Run Stage 4 using injectable RenderFarmConnector — Stage 1 MUST NOT execute again!
    with patch("synapse.pipeline.video_to_asset._stage1_foundary_and_vault") as spy_s1:
        res_s4 = run_video_to_asset(
            input_path=src_img,
            stage="stage4",
            models="trellis2",
            output_dir=out_dir,
            render_farm_connector=farm,
        )
        spy_s1.assert_not_called()
    assert len(farm.submitted) == 1
    assert res_s4["stages"]["stage4"]["job_id"] == "job-fake-42"


def test_cli_exit_codes_couture_lora_morph_and_face_texture(tmp_path: Path) -> None:
    """Unified CLI exit codes: couture JSON wrap (10), lora track (50), morph uncaught (10), gate (40)."""
    # 1. couture-synth missing --category returns clean JSON with exit 10 (no uncaught exception)
    rc_c, out_c, _ = _capture_cli(
        ["--json", "couture-synth", "--ref", "x.png", "--out", str(tmp_path)]
    )
    assert rc_c == int(ExitCode.CONTRACT_ERROR)
    payload_c = json.loads(out_c)
    assert payload_c["exit_code"] == 10
    assert "agent_fix_hint" in payload_c

    # 2. lora train --track a1 returns explicit Exit 50 (NotImplementedStageError)
    rc_l, out_l, _ = _capture_cli(["--json", "lora", "train", "--track", "a1"])
    assert rc_l == int(ExitCode.NOT_IMPLEMENTED)
    payload_l = json.loads(out_l)
    assert payload_l["exit_code"] == 50

    # 3. morph uncaught CLI exception returns Exit 10 (not 50)
    with patch("synapse.cli._morph.run_slice0_pilots", side_effect=RuntimeError("boom")):
        rc_m, out_m, _ = _capture_cli(["--json", "morph", "--slice0"])
    assert rc_m == int(ExitCode.CONTRACT_ERROR)
    assert json.loads(out_m)["exit_code"] == 10

    # 4. morph --slice0 gate failure returns Exit 40 (CircuitBreaker / QualityGate)
    class _FailedSlice0:
        all_passed = False
        execution_mode = "simulated"

        def to_dict(self) -> dict[str, Any]:
            return {"passed_count": 0, "total_checks": 1, "all_passed": False}

    with patch("synapse.cli._morph.run_slice0_pilots", return_value=_FailedSlice0()):
        rc_s0, out_s0, _ = _capture_cli(["--json", "morph", "--slice0"])
    assert rc_s0 == int(ExitCode.CIRCUIT_BREAKER)
    assert json.loads(out_s0)["exit_code"] == 40


def test_fgpp_and_job_bundle_json_schemas_validate_real_outputs(tmp_path: Path) -> None:
    """FGPPSequence.save_metadata() and RFC 0039 JobBundles pass jsonschema validation."""
    jsonschema = pytest.importorskip("jsonschema")

    # 1. FGPP v1.0 schema validates real FGPPSequence.save_metadata() output
    fgpp_schema = json.loads(
        (REPO_ROOT / "schemas" / "fgpp.v1.0.schema.json").read_text(encoding="utf-8")
    )
    cam = CameraParams(width=64, height=64, fx=64.0, fy=64.0, cx=32.0, cy=32.0)
    seq = FGPPSequence(
        scene_id="schema_check",
        fps=24.0,
        frames=[FGPPFrame(frame_index=0, camera=cam, depth=np.ones((64, 64), dtype=np.float32))],
    )
    meta_path = seq.save_metadata(tmp_path / "fgpp_schema")
    meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
    jsonschema.validate(instance=meta_data, schema=fgpp_schema)

    # 2. job_bundle.v1.0.schema.json validates all new closure_types, object write_capability, inputs, traceboard
    jb_schema = json.loads(
        (REPO_ROOT / "schemas" / "job_bundle.v1.0.schema.json").read_text(encoding="utf-8")
    )
    for ctype in ("couture_synth", "morph_run", "video_to_asset"):
        sample = {
            "job_id": f"job-{ctype}",
            "closure_type": ctype,
            "inputs": {"ref": "/workspace/ref.png"},
            "traceboard": {"log_dir": "/workspace/tb"},
            "output_sink": {
                "format": "glb",
                "write_capability": {
                    "method": "PUT",
                    "url": "https://vault.internal/upload/123",
                    "expires_at": "2026-12-10T00:00:00Z",
                },
            },
        }
        jsonschema.validate(instance=sample, schema=jb_schema)
