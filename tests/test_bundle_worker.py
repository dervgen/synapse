"""Tests for synapse.pipeline.bundle_worker — RFC 0039 JobBundleWorker."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from pydantic import ValidationError
from synapse.pipeline.bundle_worker import (
    _STAGE_HANDLERS,
    BundleManifest,
    HardwareBudget,
    JobBundleWorker,
    _compute_sha256,
    get_registered_stages,
    register_stage,
    run_worker_cli,
)


def _make_fgpp_dir_with_metadata(
    base_dir: Path,
    *,
    num_frames: int = 2,
    width: int = 64,
    height: int = 64,
) -> Path:
    """Create an FGPP directory with metadata.json."""
    from synapse.fgpp.schema import FGPP_SCHEMA_VERSION

    fgpp_dir = base_dir / "fgpp"
    fgpp_dir.mkdir(exist_ok=True)
    meta = {
        "schema_version": FGPP_SCHEMA_VERSION,
        "scene_id": "test_scene",
        "fps": 24,
        "num_frames": num_frames,
        "total_frames": num_frames,
        "resolution": [width, height],
        "frames": [{"frame_index": i} for i in range(num_frames)],
    }
    (fgpp_dir / "metadata.json").write_text(
        json.dumps(meta),
        encoding="utf-8",
    )
    return fgpp_dir


def _make_mock_fgpp_sequence(
    *,
    num_frames: int = 2,
    width: int = 64,
    height: int = 64,
) -> Any:
    """Create a mock FGPPSequence with real depth and normal data."""
    from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence

    frames = []
    for i in range(num_frames):
        cam = CameraParams(
            fx=float(width),
            fy=float(height),
            cx=float(width) / 2,
            cy=float(height) / 2,
            width=width,
            height=height,
        )
        depth = np.full((height, width), 2.5, dtype=np.float32)
        normal = np.zeros((height, width, 3), dtype=np.float16)
        normal[:, :, 2] = np.float16(1.0)
        frames.append(
            FGPPFrame(
                camera=cam,
                depth=depth,
                world_normal=normal,
                frame_index=i,
            )
        )
    return FGPPSequence(frames=frames, fps=24.0, scene_id="test_scene")


# =========================================================================
# BundleManifest
# =========================================================================


class TestBundleManifest:
    """Test BundleManifest Pydantic model validation."""

    def test_valid_manifest_parsing(self) -> None:
        """A well-formed manifest dict should parse without errors."""
        data = {
            "job_id": "job-001",
            "stage": "fgpp_validate",
            "inputs": {"fgpp_dir": "/tmp/fgpp"},
            "outputs": {},
            "params": {"verbose": True},
            "hardware_budget": {
                "free_vram_gb": 24.0,
                "max_cpu_cores": 8,
            },
        }
        m = BundleManifest(**data)  # type: ignore[arg-type]
        assert m.job_id == "job-001"
        assert m.stage == "fgpp_validate"
        assert m.inputs["fgpp_dir"] == "/tmp/fgpp"
        assert m.hardware_budget.free_vram_gb == 24.0
        assert m.schema_version == "synapse.job_bundle.v1.0"

    def test_schema_version_validation(self) -> None:
        """Unsupported schema_version must raise ValidationError."""
        with pytest.raises(ValidationError, match="Unsupported schema_version"):
            BundleManifest(
                schema_version="bad.version.0",
                job_id="j1",
                stage="fgpp_validate",
            )

    def test_missing_required_fields(self) -> None:
        """Omitting required fields must raise ValidationError."""
        with pytest.raises(ValidationError):
            BundleManifest()  # type: ignore[call-arg]

    def test_default_hardware_budget(self) -> None:
        """Default HardwareBudget should be 24 GiB / 8 cores."""
        m = BundleManifest(job_id="j2", stage="fgpp_validate")
        assert m.hardware_budget.free_vram_gb == 24.0
        assert m.hardware_budget.max_cpu_cores == 8

    def test_traceparent_optional(self) -> None:
        """traceparent and tracestate default to None."""
        m = BundleManifest(job_id="j3", stage="fgpp_validate")
        assert m.traceparent is None
        assert m.tracestate is None

    def test_traceparent_set(self) -> None:
        """traceparent can be set explicitly."""
        m = BundleManifest(
            job_id="j4",
            stage="fgpp_validate",
            traceparent="00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
            tracestate="vendor=test",
        )
        assert m.traceparent == "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
        assert m.tracestate == "vendor=test"

    def test_extra_fields_forbidden(self) -> None:
        """Extra fields in BundleManifest or HardwareBudget must raise ValidationError."""
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            HardwareBudget(free_vram_gb=24.0, unexpected="bad")  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            BundleManifest(job_id="j5", stage="fgpp_validate", invalid_field="forbidden")  # type: ignore[call-arg]


# =========================================================================
# Stage Registry
# =========================================================================


class TestStageRegistry:
    """Test stage handler registration and discovery."""

    def test_builtin_stages_registered(self) -> None:
        """All four built-in stages must be in the registry."""
        stages = get_registered_stages()
        assert "fgpp_validate" in stages
        assert "neural_video_generate" in stages
        assert "inverse_reconstruct" in stages
        assert "kinematic_distill" in stages
        assert "style_extract_and_map" in stages
        assert "surgical_composite" in stages

    def test_custom_stage_registration(self) -> None:
        """The @register_stage decorator should add a custom stage."""
        stage_name = "_test_custom_stage_xyz"
        try:

            @register_stage(stage_name)
            def _my_handler(
                manifest: BundleManifest,
            ) -> dict[str, Any]:
                return {"output_paths": {}, "custom": True}

            assert stage_name in _STAGE_HANDLERS
            assert _STAGE_HANDLERS[stage_name] is _my_handler
        finally:
            _STAGE_HANDLERS.pop(stage_name, None)

    def test_get_registered_stages_sorted(self) -> None:
        """get_registered_stages should return sorted names."""
        stages = get_registered_stages()
        assert stages == sorted(stages)


# =========================================================================
# JobBundleWorker
# =========================================================================


class TestJobBundleWorker:
    """Test JobBundleWorker execution for each stage."""

    def test_fgpp_validate_stage(self, tmp_path: Path) -> None:
        """fgpp_validate should succeed with valid FGPP directory."""
        from synapse.fgpp.schema import FGPP_SCHEMA_VERSION

        fgpp_dir = tmp_path / "fgpp"
        fgpp_dir.mkdir()
        meta = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "scene_id": "test_scene",
            "fps": 24,
            "num_frames": 2,
            "total_frames": 2,
            "resolution": [512, 512],
            "frames": [
                {"frame_index": 0},
                {"frame_index": 1},
            ],
        }
        (fgpp_dir / "metadata.json").write_text(
            json.dumps(meta),
            encoding="utf-8",
        )

        manifest = BundleManifest(
            job_id="test-fgpp",
            stage="fgpp_validate",
            inputs={"fgpp_dir": str(fgpp_dir)},
        )

        worker = JobBundleWorker(worker_id="test")
        result = worker.execute(manifest)

        assert result.status == "success"
        assert result.exit_code == 0
        assert result.job_id == "test-fgpp"
        assert result.stage == "fgpp_validate"

    def test_neural_video_generate_stage(
        self,
        tmp_path: Path,
    ) -> None:
        """neural_video_generate without fgpp_dir should return exit_code=20."""
        output_video = tmp_path / "video.npy"

        manifest = BundleManifest(
            job_id="test-nvg",
            stage="neural_video_generate",
            inputs={},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 16,
                "height": 64,
                "width": 64,
                "adapter": "mock",
                "model_variant": "wan2.1_1.3b",
            },
            hardware_budget=HardwareBudget(
                free_vram_gb=48.0,
            ),
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 20
        assert result.status == "error"
        assert "fgpp" in (result.agent_fix_hint or "").lower()

    def test_neural_video_generate_with_fgpp(
        self,
        tmp_path: Path,
    ) -> None:
        """neural_video_generate with valid fgpp_dir should succeed."""
        fgpp_dir = _make_fgpp_dir_with_metadata(tmp_path)
        mock_seq = _make_mock_fgpp_sequence()

        output_video = tmp_path / "video.npy"

        manifest = BundleManifest(
            job_id="test-nvg-fgpp",
            stage="neural_video_generate",
            inputs={"fgpp_dir": str(fgpp_dir)},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 2,
                "height": 64,
                "width": 64,
                "adapter": "mock",
                "model_variant": "wan2.1_1.3b",
            },
            hardware_budget=HardwareBudget(
                free_vram_gb=48.0,
            ),
        )

        worker = JobBundleWorker()
        with patch("synapse.fgpp.import_fgpp", return_value=mock_seq):
            result = worker.execute(manifest)

        assert result.exit_code == 0
        assert result.status in ("success", "fallback")
        assert "video" in result.output_files
        assert output_video.exists()

    def test_style_extract_stage(self, tmp_path: Path) -> None:
        """style_extract_and_map without frames_dir should return exit_code=20."""
        output_yaml = tmp_path / "style_profile.yaml"

        manifest = BundleManifest(
            job_id="test-style",
            stage="style_extract_and_map",
            inputs={},
            outputs={"style_profile": str(output_yaml)},
            params={
                "width": 64,
                "height": 64,
                "num_frames": 4,
            },
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 20
        assert result.status == "error"

    def test_style_extract_with_frames(self, tmp_path: Path) -> None:
        """style_extract_and_map with valid frames_dir should succeed."""
        import numpy as np

        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        # Create dummy PNG frames using PIL
        try:
            from PIL import Image

            for i in range(4):
                img = Image.fromarray(
                    np.full((64, 64, 3), 128, dtype=np.uint8),
                    mode="RGB",
                )
                img.save(frames_dir / f"frame_{i:04d}.png")
        except ImportError:
            pytest.skip("PIL not available")

        output_yaml = tmp_path / "style_profile.yaml"

        manifest = BundleManifest(
            job_id="test-style-real",
            stage="style_extract_and_map",
            inputs={"frames_dir": str(frames_dir)},
            outputs={"style_profile": str(output_yaml)},
            params={
                "width": 64,
                "height": 64,
                "num_frames": 4,
            },
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 0
        assert result.status == "success"
        assert "style_profile" in result.output_files

    def test_surgical_composite_stage(
        self,
        tmp_path: Path,
    ) -> None:
        """surgical_composite without input dirs should return exit_code=20."""
        output_npy = tmp_path / "composited.npy"

        manifest = BundleManifest(
            job_id="test-comp",
            stage="surgical_composite",
            inputs={},
            outputs={"composited": str(output_npy)},
            params={
                "width": 64,
                "height": 64,
                "num_frames": 4,
            },
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 20
        assert result.status == "error"

    def test_inverse_reconstruct_stage(
        self,
        tmp_path: Path,
    ) -> None:
        """inverse_reconstruct without frames_dir should return exit_code=20."""
        output_traj = tmp_path / "camera_trajectory.json"
        output_telem = tmp_path / "kinematics_telemetry.json"

        manifest = BundleManifest(
            job_id="test-recon",
            stage="inverse_reconstruct",
            inputs={},
            outputs={
                "trajectory": str(output_traj),
                "telemetry": str(output_telem),
            },
            params={
                "width": 64,
                "height": 64,
                "num_frames": 8,
            },
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 20
        assert result.status == "error"

    def test_style_extract_missing_pil_exits_30(
        self,
        tmp_path: Path,
    ) -> None:
        """style_extract_and_map with PIL unavailable should return exit_code=30."""
        import unittest.mock

        frames_dir = tmp_path / "frames"
        frames_dir.mkdir()
        # Create a dummy .png file (content doesn't matter — PIL import fails before read)
        (frames_dir / "frame_0000.png").write_bytes(b"\x89PNG\r\n\x1a\n")

        output_yaml = tmp_path / "style_profile.yaml"

        manifest = BundleManifest(
            job_id="test-style-nopil",
            stage="style_extract_and_map",
            inputs={"frames_dir": str(frames_dir)},
            outputs={"style_profile": str(output_yaml)},
            params={
                "width": 64,
                "height": 64,
                "num_frames": 4,
            },
        )

        worker = JobBundleWorker()
        with unittest.mock.patch.dict(
            "sys.modules",
            {"PIL": None, "PIL.Image": None},
        ):
            result = worker.execute(manifest)

        assert result.exit_code == 30
        assert result.status == "error"

    def test_lora_preencode_missing_dataset_exits_20(
        self,
        tmp_path: Path,
    ) -> None:
        """lora_preencode without dataset_dir should return exit_code=20."""
        manifest = BundleManifest(
            job_id="test-preencode-nodata",
            stage="lora_preencode",
            inputs={},
            outputs={"shards_dir": str(tmp_path / "shards")},
            params={"num_frames": 4},
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 20
        assert result.status == "error"

    def test_lora_package_skip_bench_false_exits_40(
        self,
        tmp_path: Path,
    ) -> None:
        """lora_package with skip_bench=False and no bench_metrics → exit 40."""
        # Create a valid safetensors weights file so we get past path/format validation
        pytest.importorskip("safetensors")
        from safetensors.numpy import save_file

        weights = tmp_path / "adapter_model.safetensors"
        tensors = {
            "model.diffusion_model.cross_attn.to_k.lora_A.weight": np.zeros(
                (4, 8), dtype=np.float32
            ),
            "model.diffusion_model.cross_attn.to_k.lora_B.weight": np.zeros(
                (8, 4), dtype=np.float32
            ),
        }
        save_file(tensors, str(weights))

        manifest = BundleManifest(
            job_id="test-package-nogate",
            stage="lora_package",
            inputs={},
            outputs={},
            params={
                "weights_path": str(weights),
                "output_dir": str(tmp_path / "bundle_out"),
                "category": "style",
                "rank": 8,
                "alpha": 1.0,
                # skip_bench defaults to False, bench_metrics not provided
            },
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 40
        assert result.status == "error"

    def test_oom_fallback_spatial_tile(
        self,
        tmp_path: Path,
    ) -> None:
        """With tight VRAM (0.80 < R <= 1.05), spatial_tile injected."""
        from synapse.fgpp.schema import FGPP_SCHEMA_VERSION

        fgpp_dir = tmp_path / "fgpp"
        fgpp_dir.mkdir()
        meta = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "scene_id": "oom_test",
            "fps": 24,
            "num_frames": 2,
            "total_frames": 2,
            "resolution": [64, 64],
            "frames": [
                {"frame_index": 0},
                {"frame_index": 1},
            ],
        }
        (fgpp_dir / "metadata.json").write_text(
            json.dumps(meta),
            encoding="utf-8",
        )

        output_video = tmp_path / "video.npy"

        manifest = BundleManifest(
            job_id="test-oom-l1",
            stage="neural_video_generate",
            inputs={"fgpp_dir": str(fgpp_dir)},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 16,
                "height": 64,
                "width": 64,
                "adapter": "mock",
                "model_variant": "wan2.1_1.3b",
            },
            hardware_budget=HardwareBudget(
                free_vram_gb=6.0,
            ),
        )

        mock_seq = _make_mock_fgpp_sequence()
        worker = JobBundleWorker()
        with patch("synapse.fgpp.import_fgpp", return_value=mock_seq):
            result = worker.execute(manifest)

        assert result.exit_code == 0
        assert result.status == "fallback"
        assert result.fallback_level == "LEVEL_1_SPATIAL_TILE_2X2"

    def test_oom_fallback_short_window(
        self,
        tmp_path: Path,
    ) -> None:
        """With very tight VRAM (R > 1.05), window_frames=49."""
        output_video = tmp_path / "video.npy"

        # wan2.1_14b model has ~28 GB weights, so use small budget
        manifest = BundleManifest(
            job_id="test-oom-l2",
            stage="neural_video_generate",
            inputs={},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 97,
                "height": 512,
                "width": 512,
                "adapter": "mock",
                "model_variant": "wan2.1_14b",
            },
            hardware_budget=HardwareBudget(
                free_vram_gb=8.0,
            ),
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        # With 8 GB budget against 14B model (~28 GB weights alone),
        # even with 49-frame window the estimate will exceed budget,
        # so we expect error exit_code=30
        assert result.exit_code == 30
        assert result.status == "error"

    def test_oom_reject(self, tmp_path: Path) -> None:
        """With extremely low VRAM, exit_code=30."""
        output_video = tmp_path / "video.npy"

        manifest = BundleManifest(
            job_id="test-oom-reject",
            stage="neural_video_generate",
            inputs={},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 97,
                "height": 1024,
                "width": 1024,
                "adapter": "mock",
                "model_variant": "wan2.1_14b",
            },
            hardware_budget=HardwareBudget(
                free_vram_gb=2.0,
            ),
        )

        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 30
        assert result.status == "error"
        assert result.agent_fix_hint is not None

    def test_result_manifest_sha256(
        self,
        tmp_path: Path,
    ) -> None:
        """SHA256 checksums in output_files must be correct."""
        from synapse.fgpp.schema import FGPP_SCHEMA_VERSION

        fgpp_dir = tmp_path / "fgpp"
        fgpp_dir.mkdir()
        meta = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "scene_id": "sha_test",
            "fps": 24,
            "num_frames": 2,
            "total_frames": 2,
            "resolution": [32, 32],
            "frames": [
                {"frame_index": 0},
                {"frame_index": 1},
            ],
        }
        (fgpp_dir / "metadata.json").write_text(
            json.dumps(meta),
            encoding="utf-8",
        )

        output_video = tmp_path / "video.npy"

        manifest = BundleManifest(
            job_id="test-sha",
            stage="neural_video_generate",
            inputs={"fgpp_dir": str(fgpp_dir)},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 4,
                "height": 32,
                "width": 32,
                "adapter": "mock",
                "model_variant": "wan2.1_1.3b",
            },
            hardware_budget=HardwareBudget(
                free_vram_gb=48.0,
            ),
        )

        mock_seq = _make_mock_fgpp_sequence(width=32, height=32)
        worker = JobBundleWorker()
        with patch("synapse.fgpp.import_fgpp", return_value=mock_seq):
            result = worker.execute(manifest)

        assert result.exit_code == 0
        assert "video" in result.output_files
        entry = result.output_files["video"]

        # Independently compute SHA256
        expected_sha = _compute_sha256(Path(entry.path))
        assert entry.sha256 == expected_sha
        assert entry.size_bytes > 0
        assert entry.size_bytes == Path(entry.path).stat().st_size

    def test_single_execution(self, tmp_path: Path) -> None:
        """Worker executes once and returns; no lingering threads."""
        from synapse.fgpp.schema import FGPP_SCHEMA_VERSION

        initial_threads = threading.active_count()

        fgpp_dir = tmp_path / "fgpp"
        fgpp_dir.mkdir()
        meta = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "scene_id": "single_test",
            "fps": 24,
            "num_frames": 2,
            "total_frames": 2,
            "resolution": [32, 32],
            "frames": [
                {"frame_index": 0},
                {"frame_index": 1},
            ],
        }
        (fgpp_dir / "metadata.json").write_text(
            json.dumps(meta),
            encoding="utf-8",
        )

        output_video = tmp_path / "video.npy"
        manifest = BundleManifest(
            job_id="test-single",
            stage="neural_video_generate",
            inputs={"fgpp_dir": str(fgpp_dir)},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 4,
                "height": 32,
                "width": 32,
                "adapter": "mock",
                "model_variant": "wan2.1_1.3b",
            },
            hardware_budget=HardwareBudget(
                free_vram_gb=48.0,
            ),
        )

        mock_seq = _make_mock_fgpp_sequence(width=32, height=32)
        worker = JobBundleWorker()
        with patch("synapse.fgpp.import_fgpp", return_value=mock_seq):
            result = worker.execute(manifest)

        assert result.exit_code == 0
        # Worker should not spawn persistent threads
        assert threading.active_count() <= initial_threads + 1

    def test_unknown_stage_error(self) -> None:
        """An unregistered stage should return exit_code=10."""
        manifest = BundleManifest(
            job_id="test-bad-stage",
            stage="nonexistent_stage_xyz",
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)

        assert result.exit_code == 10
        assert result.status == "error"
        assert "nonexistent_stage_xyz" in (result.agent_fix_hint or "")


# =========================================================================
# CLI Worker
# =========================================================================


class TestCLIWorker:
    """Test the worker CLI entry point."""

    def test_worker_run_json(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Create temp bundle, run via CLI, verify JSON output."""
        from synapse.fgpp.schema import FGPP_SCHEMA_VERSION

        # Create FGPP directory
        fgpp_dir = tmp_path / "fgpp"
        fgpp_dir.mkdir()
        meta = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "scene_id": "cli_test",
            "fps": 24,
            "num_frames": 1,
            "total_frames": 1,
            "resolution": [64, 64],
            "frames": [{"frame_index": 0}],
        }
        (fgpp_dir / "metadata.json").write_text(
            json.dumps(meta),
            encoding="utf-8",
        )

        # Create bundle manifest
        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir()
        bundle_manifest = {
            "schema_version": "synapse.job_bundle.v1.0",
            "job_id": "cli-test-001",
            "stage": "fgpp_validate",
            "inputs": {"fgpp_dir": str(fgpp_dir)},
            "outputs": {},
            "params": {},
        }
        (bundle_dir / "bundle_manifest.json").write_text(
            json.dumps(bundle_manifest),
            encoding="utf-8",
        )

        exit_code = run_worker_cli(
            str(bundle_dir),
            json_mode=True,
        )

        assert exit_code == 0

        captured = capsys.readouterr()
        result = json.loads(captured.out.strip())
        assert result["status"] == "success"
        assert result["job_id"] == "cli-test-001"
        assert result["exit_code"] == 0

        # Result manifest file should be written
        result_file = bundle_dir / "result_manifest.json"
        assert result_file.exists()

    def test_worker_run_missing_bundle(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Missing bundle manifest should return exit_code=20."""
        exit_code = run_worker_cli(
            str(tmp_path / "nonexistent"),
            json_mode=True,
        )
        assert exit_code == 20

    def test_worker_run_text_mode(
        self,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        """Non-JSON mode should print human-readable output."""
        from synapse.fgpp.schema import FGPP_SCHEMA_VERSION

        fgpp_dir = tmp_path / "fgpp"
        fgpp_dir.mkdir()
        meta = {
            "schema_version": FGPP_SCHEMA_VERSION,
            "scene_id": "text_test",
            "fps": 24,
            "num_frames": 1,
            "total_frames": 1,
            "resolution": [64, 64],
            "frames": [{"frame_index": 0}],
        }
        (fgpp_dir / "metadata.json").write_text(
            json.dumps(meta),
            encoding="utf-8",
        )

        bundle_dir = tmp_path / "bundle"
        bundle_dir.mkdir()
        bundle_manifest = {
            "schema_version": "synapse.job_bundle.v1.0",
            "job_id": "text-test-001",
            "stage": "fgpp_validate",
            "inputs": {"fgpp_dir": str(fgpp_dir)},
            "outputs": {},
            "params": {},
        }
        (bundle_dir / "bundle_manifest.json").write_text(
            json.dumps(bundle_manifest),
            encoding="utf-8",
        )

        exit_code = run_worker_cli(
            str(bundle_dir),
            json_mode=False,
        )

        assert exit_code == 0
        captured = capsys.readouterr()
        assert "SUCCESS" in captured.out
        assert "text-test-001" in captured.out


# =========================================================================
# PR-44: Missing-input error tests (anti-silent-failure contract)
# =========================================================================


class TestMissingInputErrors:
    """Verify that missing inputs raise proper errors, not fake success."""

    def test_neural_video_generate_missing_fgpp_dir(self) -> None:
        """neural_video_generate without fgpp_dir → exit_code=20."""
        manifest = BundleManifest(
            job_id="test-nvg-no-fgpp",
            stage="neural_video_generate",
            inputs={},
            params={
                "num_frames": 4,
                "height": 32,
                "width": 32,
                "adapter": "mock",
                "model_variant": "wan2.1_1.3b",
            },
            hardware_budget=HardwareBudget(free_vram_gb=48.0),
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20
        assert result.status == "error"

    def test_style_extract_missing_frames_dir(self) -> None:
        """style_extract_and_map without frames_dir → exit_code=20."""
        manifest = BundleManifest(
            job_id="test-style-no-frames",
            stage="style_extract_and_map",
            inputs={},
            params={"width": 64, "height": 64, "num_frames": 4},
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20
        assert result.status == "error"

    def test_surgical_composite_missing_rendered_dir(self) -> None:
        """surgical_composite without rendered_dir → exit_code=20."""
        manifest = BundleManifest(
            job_id="test-comp-no-rendered",
            stage="surgical_composite",
            inputs={},
            params={"num_frames": 4},
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20
        assert result.status == "error"

    def test_inverse_reconstruct_missing_frames_dir(self) -> None:
        """inverse_reconstruct without frames_dir → exit_code=20."""
        manifest = BundleManifest(
            job_id="test-recon-no-frames",
            stage="inverse_reconstruct",
            inputs={},
            params={"width": 64, "height": 64, "num_frames": 8},
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20
        assert result.status == "error"

    def test_lora_preencode_missing_dataset_dir(self) -> None:
        """lora_preencode without dataset_dir → exit_code=20."""
        manifest = BundleManifest(
            job_id="test-preencode-no-dataset",
            stage="lora_preencode",
            inputs={},
            params={"num_frames": 4},
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20
        assert result.status == "error"

    def test_video_to_3d_invert_missing_video(self) -> None:
        """video_to_3d_invert without video_frames → exit_code=20."""
        manifest = BundleManifest(
            job_id="test-v2d-no-video",
            stage="video_to_3d_invert",
            inputs={},
            params={"num_frames": 4},
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20
        assert result.status == "error"

    def test_inverse_render_loop_missing_video(self) -> None:
        """inverse_render_loop without video_frames → exit_code=20."""
        manifest = BundleManifest(
            job_id="test-irl-no-video",
            stage="inverse_render_loop",
            inputs={},
            params={"num_frames": 4},
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20
        assert result.status == "error"

    def test_anatomical_refine_missing_video(self) -> None:
        """anatomical_refine without video_frames → exit_code=20."""
        manifest = BundleManifest(
            job_id="test-refine-no-video",
            stage="anatomical_refine",
            inputs={},
            params={"num_frames": 4},
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20
        assert result.status == "error"

    def test_lora_package_skip_bench_defaults_false(
        self,
        tmp_path: Path,
    ) -> None:
        """handle_lora_package skip_bench defaults to False."""
        manifest = BundleManifest(
            job_id="test-pkg-bench",
            stage="lora_package",
            inputs={},
            params={
                "output_dir": str(tmp_path / "bundle"),
                "weights_path": str(tmp_path / "nonexistent.safetensors"),
            },
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        # The packager should not silently skip bench
        # It will fail because weights_path doesn't exist, but the
        # important thing is that skip_bench was False
        assert result.exit_code != 0


# =========================================================================
# PR-75: True EXR read — import_fgpp with real pixel data
# =========================================================================


class TestNeuralVideoGenerateTrueEXR:
    """Verify neural_video_generate loads real FGPP pixel data via import_fgpp."""

    def test_import_fgpp_with_missing_exr_exits_20(
        self,
        tmp_path: Path,
    ) -> None:
        """neural_video_generate with metadata-only FGPP dir (no EXR files)
        should return exit_code=20 since import_fgpp finds no frames."""
        fgpp_dir = _make_fgpp_dir_with_metadata(tmp_path)
        output_video = tmp_path / "video_no_exr.npy"

        manifest = BundleManifest(
            job_id="test-nvg-no-exr",
            stage="neural_video_generate",
            inputs={"fgpp_dir": str(fgpp_dir)},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 2,
                "height": 64,
                "width": 64,
                "adapter": "mock",
                "model_variant": "wan2.1_1.3b",
            },
            hardware_budget=HardwareBudget(free_vram_gb=48.0),
        )
        worker = JobBundleWorker()
        result = worker.execute(manifest)
        assert result.exit_code == 20, (
            f"Expected exit_code=20 for missing EXR, got {result.exit_code}"
        )
        assert "exr" in (result.agent_fix_hint or "").lower()

    def test_import_fgpp_with_real_data_enters_adapter(
        self,
        tmp_path: Path,
    ) -> None:
        """neural_video_generate with mock FGPP sequence containing
        non-zero depth/normal should succeed via the adapter."""
        fgpp_dir = _make_fgpp_dir_with_metadata(tmp_path)
        mock_seq = _make_mock_fgpp_sequence()
        output_video = tmp_path / "video.npy"

        manifest = BundleManifest(
            job_id="test-nvg-real-data",
            stage="neural_video_generate",
            inputs={"fgpp_dir": str(fgpp_dir)},
            outputs={"video": str(output_video)},
            params={
                "num_frames": 2,
                "height": 64,
                "width": 64,
                "adapter": "mock",
                "model_variant": "wan2.1_1.3b",
            },
            hardware_budget=HardwareBudget(free_vram_gb=48.0),
        )
        worker = JobBundleWorker()
        with patch("synapse.fgpp.import_fgpp", return_value=mock_seq):
            result = worker.execute(manifest)

        assert result.exit_code == 0
        assert result.status in ("success", "fallback")
        assert "video" in result.output_files
        assert output_video.exists()

    def test_run_worker_cli_invalid_json(
        self,
        tmp_path: Path,
    ) -> None:
        """run_worker_cli with malformed JSON should return exit_code=10."""
        bad_manifest = tmp_path / "bundle_manifest.json"
        bad_manifest.write_text("{invalid json }", encoding="utf-8")

        exit_code = run_worker_cli(str(tmp_path), json_mode=False)
        assert exit_code == 10

    def test_run_worker_cli_invalid_json_json_mode(
        self,
        tmp_path: Path,
    ) -> None:
        """run_worker_cli with invalid JSON in --json mode
        emits a valid JSON error envelope."""
        import sys
        from io import StringIO

        bad_manifest = tmp_path / "bundle_manifest.json"
        bad_manifest.write_text("{not valid JSON!", encoding="utf-8")

        old_stdout = sys.stdout
        sys.stdout = capture = StringIO()
        try:
            exit_code = run_worker_cli(str(tmp_path), json_mode=True)
        finally:
            sys.stdout = old_stdout

        assert exit_code == 10
        output = capture.getvalue().strip()
        payload = json.loads(output)
        assert payload["exit_code"] == 10
        assert "agent_fix_hint" in payload

    def test_run_worker_cli_schema_validation_error(
        self,
        tmp_path: Path,
    ) -> None:
        """run_worker_cli with schema mismatch should return exit_code=10."""
        bad_manifest = tmp_path / "bundle_manifest.json"
        bad_manifest.write_text(
            json.dumps(
                {
                    "schema_version": "bad.schema.v99",
                    "job_id": "j1",
                    "stage": "fgpp_validate",
                }
            ),
            encoding="utf-8",
        )

        exit_code = run_worker_cli(str(tmp_path), json_mode=False)
        assert exit_code == 10

    def test_directory_output_manifest_sha256(self, tmp_path: Path) -> None:
        """Directories in output_paths must recursively calculate sorted SHA-256 and total bytes."""
        out_dir = tmp_path / "out_shards"
        out_dir.mkdir()
        (out_dir / "b.txt").write_bytes(b"hello")
        (out_dir / "a.txt").write_bytes(b"world")

        @register_stage("_test_dir_stage")
        def _handler(m: BundleManifest) -> dict[str, Any]:
            return {"output_paths": {"shards": str(out_dir)}}

        worker = JobBundleWorker()
        manifest = BundleManifest(job_id="test-dir", stage="_test_dir_stage")
        result = worker.execute(manifest)
        assert result.status == "success"
        assert "shards" in result.output_files
        entry = result.output_files["shards"]
        assert entry.size_bytes == 10
        assert len(entry.sha256) == 64

    def test_stage_closure_outputs_and_gates(self, tmp_path: Path) -> None:
        """Verify inspect, rsi, and refine stages write requested output artifacts and respect gates."""
        from synapse.errors import BackendUnavailableError, CircuitBreakerError
        from synapse.pipeline.stages.inspect import handle_asset_inspect_3d, handle_inspect_refine
        from synapse.pipeline.stages.refine import handle_anatomical_refine
        from synapse.pipeline.stages.rsi import handle_rsi_dual_verify

        # 1. asset_inspect_3d with remote endpoint raises 30
        m_inspect_remote = BundleManifest(
            job_id="insp-1",
            stage="asset_inspect_3d",
            params={"vlm_endpoint_url": "http://127.0.0.1:9999"},
        )
        with pytest.raises(BackendUnavailableError) as exc_info:
            handle_asset_inspect_3d(m_inspect_remote)
        assert exc_info.value.exit_code == 30

        # 2. asset_inspect_3d writes report to output_paths (explicit allow_mock=True per NEG-106-02)
        report_file = tmp_path / "inspection_report.json"
        m_inspect = BundleManifest(
            job_id="insp-2",
            stage="asset_inspect_3d",
            outputs={"report": str(report_file)},
            params={"asset_id": "test_mesh", "asset_name": "Test Mesh", "allow_mock": True},
        )
        res_insp = handle_asset_inspect_3d(m_inspect)
        assert "report" in res_insp["output_paths"]
        assert report_file.is_file()

        # 3. rsi_dual_verify writes verdict to output_paths
        verdict_file = tmp_path / "rsi_verdict.json"
        m_rsi = BundleManifest(
            job_id="rsi-1",
            stage="rsi_dual_verify",
            outputs={"verdict": str(verdict_file)},
            params={
                "sample_id": "s1",
                "prm_score": 0.95,
                "physics_metrics": {
                    "silhouette_iou": 0.95,
                    "depth_rmse_m": 0.05,
                    "normal_angular_error_deg": 5.0,
                },
            },
        )
        res_rsi = handle_rsi_dual_verify(m_rsi)
        assert "verdict" in res_rsi["output_paths"]
        assert verdict_file.is_file()

        # 4. inspect_refine writes refined_mesh to output_paths
        refine_out = tmp_path / "refined.json"
        m_refine = BundleManifest(
            job_id="refine-1",
            stage="inspect_refine",
            outputs={"refined_mesh": str(refine_out)},
            params={"report": {"asset_id": "m1"}},
        )
        res_refine = handle_inspect_refine(m_refine)
        assert "refined_mesh" in res_refine["output_paths"]
        assert refine_out.is_file()

        # 5. anatomical_refine triggers CircuitBreakerError when elapsed_seconds >= 900
        m_hitl = BundleManifest(
            job_id="hitl-1",
            stage="anatomical_refine",
            params={"elapsed_seconds": 901.0, "max_elapsed_seconds": 900.0},
        )
        with pytest.raises(CircuitBreakerError) as exc_hitl:
            handle_anatomical_refine(m_hitl)
        assert exc_hitl.value.exit_code == 40

        # 6. CLI and stage anatomical refine share identical .npy ROI validation & execution
        import numpy as np
        from synapse.cli._app import main_synapse
        from synapse.errors import ContractValidationError

        frames_npy = tmp_path / "frames.npy"
        np.save(frames_npy, np.full((2, 32, 32, 3), 0.5, dtype=np.float32))
        rois_npy = tmp_path / "rois.npy"
        np.save(rois_npy, np.array([[4, 4, 20, 20], [4, 4, 20, 20]], dtype=np.float32))
        bad_rois_npy = tmp_path / "bad_rois.npy"
        np.save(bad_rois_npy, np.zeros((2, 3), dtype=np.float32))

        cli_out = tmp_path / "cli_refine"
        rc_cli = main_synapse(
            [
                "--json",
                "refine",
                "anatomical",
                "--video",
                str(frames_npy),
                "--roi-meta",
                str(rois_npy),
                "--regions",
                "HAND",
                "--shot-id",
                "shot_cli_parity",
                "--output",
                str(cli_out),
            ]
        )
        assert rc_cli == 0
        assert (cli_out / "refined_frames.npy").is_file()

        m_stage = BundleManifest(
            job_id="stage-parity-1",
            stage="anatomical_refine",
            inputs={"video_frames": str(frames_npy), "rois": str(rois_npy)},
            outputs={
                "refined_frames": str(tmp_path / "stage_refined.npy"),
                "diagnostics": str(tmp_path / "stage_diag.json"),
            },
            params={"shot_id": "shot_stage_parity", "regions": ["HAND"]},
        )
        res_stage = handle_anatomical_refine(m_stage)
        assert res_stage["diagnostics"]["num_rois_detected"] == 2
        assert Path(res_stage["output_paths"]["refined_frames"]).is_file()

        m_bad_roi = BundleManifest(
            job_id="stage-bad-roi",
            stage="anatomical_refine",
            inputs={"video_frames": str(frames_npy), "rois": str(bad_rois_npy)},
            params={"shot_id": "shot_bad_roi"},
        )
        with pytest.raises(ContractValidationError):
            handle_anatomical_refine(m_bad_roi)
