"""Unit tests for scripts/colab_runner.py.

Tests:
1. GPU profile detection schema & defaults.
2. CLI --check-env argument execution and JSON output.
3. SSOT V2.0 workspace initialization and finalization.
4. Fail-closed behavior on --mode=real-gpu when CUDA is unavailable (exit code 30).
5. Fail-closed behavior on --mode=real-gpu when model weights are missing (exit code 30).
6. Atomicity and recovery of partial state checkpointing.
7. Mock mode execution on FGPP sequences.
8. E3 long-horizon frame count contract guard.
9. Contract resolution between --job-dir and --checkpoint-dir.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from synapse.errors import BackendUnavailableError
from synapse.fgpp import (
    CameraParams,
    FGPPFrame,
    FGPPSequence,
)

pytestmark = pytest.mark.slow

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "colab_runner.py"

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from scripts.colab_runner import (  # noqa: E402
    _persist_state,
    _verify_e4_real_gpu,
    detect_gpu_profile,
    finalize_job_workspace,
    init_job_workspace,
    run_colab_suite,
)


def _make_dummy_frame(idx: int, width: int = 64, height: int = 64) -> FGPPFrame:
    """Construct a minimal valid FGPPFrame with 15-channel AOV equivalents."""
    cam = CameraParams(
        fx=50.0,
        fy=50.0,
        cx=width / 2.0,
        cy=height / 2.0,
        width=width,
        height=height,
        fov_degrees=50.0,
        z_near=0.1,
        z_far=100.0,
        view_matrix=np.eye(4, dtype=np.float64),
        world_matrix=np.eye(4, dtype=np.float64),
    )
    return FGPPFrame(
        frame_index=idx,
        camera=cam,
        depth=np.full((height, width), 5.0, dtype=np.float32),
        world_normal=np.full((height, width, 3), 0.577, dtype=np.float32),
        direct_radiance=np.full((height, width, 3), 0.8, dtype=np.float32),
        cryptomatte_id=np.ones((height, width), dtype=np.uint32) * 42,
    )


def _make_dummy_sequence(num_frames: int = 17, scene_id: str = "test_scene") -> FGPPSequence:
    frames = [_make_dummy_frame(i) for i in range(num_frames)]
    return FGPPSequence(
        scene_id=scene_id,
        frames=frames,
        fps=24.0,
    )


@pytest.mark.slow
def test_detect_gpu_profile_schema() -> None:
    """Verify detect_gpu_profile returns all required contract fields."""
    profile = detect_gpu_profile()
    required_keys = {
        "cuda_available",
        "device_name",
        "vram_gb",
        "recommended_wan_model",
        "enable_model_cpu_offload",
        "dtype",
        "lora_rank",
    }
    assert required_keys.issubset(profile.keys())
    assert isinstance(profile["cuda_available"], bool)
    assert isinstance(profile["vram_gb"], (int, float))
    assert isinstance(profile["recommended_wan_model"], str)


def test_detect_gpu_profile_turing_t4_prefers_float16_over_emulated_bf16() -> None:
    """Turing T4 (major=7, minor=5) must select float16 even if is_bf16_supported() is True."""
    from types import SimpleNamespace

    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda _idx=0: SimpleNamespace(
            name="Tesla T4",
            total_memory=15 * (1024**3),
            major=7,
            minor=5,
        ),
        is_bf16_supported=lambda: True,
    )
    with mock.patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=fake_cuda)}):
        profile_t4 = detect_gpu_profile()
    assert profile_t4["dtype"] == "float16"

    fake_cuda_l4 = SimpleNamespace(
        is_available=lambda: True,
        get_device_properties=lambda _idx=0: SimpleNamespace(
            name="NVIDIA L4",
            total_memory=24 * (1024**3),
            major=8,
            minor=9,
        ),
        is_bf16_supported=lambda: True,
    )
    with mock.patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=fake_cuda_l4)}):
        profile_l4 = detect_gpu_profile()
    assert profile_l4["dtype"] == "bfloat16"


@pytest.mark.slow
def test_colab_runner_check_env_cli() -> None:
    """Verify colab_runner.py --check-env outputs valid JSON and exits with 0."""
    res = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--check-env"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Expected 0, got {res.returncode}: {res.stderr}"
    data = json.loads(res.stdout)
    assert "cuda_available" in data
    assert "recommended_wan_model" in data


def test_init_and_finalize_job_workspace(tmp_path: Path) -> None:
    """Verify SSOT V2.0 workspace creation and finalization."""
    job_dir = tmp_path / "work" / "user1" / "synapse" / "2026-11-16" / "job_01"
    init_job_workspace(job_dir, user="user1", job_id="job_01", date_str="2026-11-16")

    assert (job_dir / "input").is_dir()
    assert (job_dir / "output").is_dir()
    assert (job_dir / "checkpoints").is_dir()
    assert (job_dir / "logs").is_dir()
    assert (job_dir / "README.md").is_file()
    assert (job_dir / "job.json").is_file()

    job_data = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    assert job_data["status"] == "RUNNING"
    assert job_data["job_id"] == "job_01"

    # Finalize workspace
    sample_state: dict[str, Any] = {
        "completed": {
            "e1": {"status": "PASS", "elapsed_sec": 1.25},
            "e2": {"status": "PASS", "elapsed_sec": 0.85},
        }
    }
    finalize_job_workspace(job_dir, sample_state, duration=2.1, status="COMPLETED")

    summary_file = job_dir / "output" / "experiment_summary.json"
    assert summary_file.is_file()

    final_job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    assert final_job["status"] == "COMPLETED"
    assert final_job["exit_code"] == 0
    assert final_job["lifecycle"]["duration_seconds"] == 2.1
    assert "e1_elapsed_sec" in final_job["metrics"]


def test_colab_runner_real_gpu_no_cuda_raises_exit_30(tmp_path: Path) -> None:
    """Verify --mode=real-gpu raises BackendUnavailableError (30) when CUDA is absent."""
    fake_profile = {
        "cuda_available": False,
        "device_name": "cpu",
        "vram_gb": 0.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "float32",
        "lora_rank": 16,
    }
    with mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=fake_profile):
        with pytest.raises(BackendUnavailableError) as exc_info:
            run_colab_suite(
                dataset_dir=tmp_path / "datasets",
                checkpoint_dir=tmp_path / "checkpoints",
                experiments=["e1"],
                mode="real-gpu",
            )
        assert exc_info.value.exit_code == 30
        assert "CUDA GPU required" in str(exc_info.value) or "real-gpu mode requested" in str(
            exc_info.value
        )
        assert exc_info.value.agent_fix_hint != ""


def test_colab_runner_real_gpu_missing_weights_raises_exit_30(tmp_path: Path) -> None:
    """Verify --mode=real-gpu raises BackendUnavailableError when Wan weights are missing."""
    fake_profile = {
        "cuda_available": True,
        "device_name": "NVIDIA T4",
        "vram_gb": 15.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "float16",
        "lora_rank": 16,
    }
    dummy_seq_b = _make_dummy_sequence(17, "fulgur_export")
    dummy_seq_a = _make_dummy_sequence(17, "caelum_cornell_spheres_17f")

    with (
        mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=fake_profile),
        mock.patch(
            "scripts.colab_runner.import_fgpp", side_effect=[dummy_seq_b, dummy_seq_a, dummy_seq_b]
        ),
        mock.patch.dict(
            "sys.modules", {"accelerate": mock.MagicMock(), "diffusers": mock.MagicMock()}
        ),
        mock.patch("pathlib.Path.exists", return_value=False),
    ):
        with pytest.raises(BackendUnavailableError) as exc_info:
            run_colab_suite(
                dataset_dir=tmp_path / "datasets",
                checkpoint_dir=tmp_path / "checkpoints",
                experiments=["e1"],
                mode="real-gpu",
            )
        assert exc_info.value.exit_code == 30
        assert "Wan 2.1" in str(exc_info.value)
        assert "agent_fix_hint" in dir(exc_info.value)


def test_colab_runner_sigterm_and_partial_checkpoint(tmp_path: Path) -> None:
    """Verify _persist_state writes atomic JSON checkpoint readable by resume logic."""
    state_file = tmp_path / "colab_experiment_state.json"
    initial_state = {
        "gpu_profile": {"cuda_available": False},
        "mode": "mock",
        "completed": {
            "e1": {"status": "PASS", "elapsed_sec": 1.1},
        },
    }
    _persist_state(state_file, initial_state)
    assert state_file.is_file()

    loaded = json.loads(state_file.read_text(encoding="utf-8"))
    assert "e1" in loaded["completed"]
    assert loaded["completed"]["e1"]["status"] == "PASS"

    # Simulate subsequent stage update
    loaded["completed"]["e2"] = {"status": "PASS", "elapsed_sec": 0.9}
    _persist_state(state_file, loaded)

    reloaded = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(reloaded["completed"]) == 2
    assert "e2" in reloaded["completed"]


def test_colab_runner_e3_frame_floor_contract(tmp_path: Path) -> None:
    """Verify E3 raises ContractValidationError (exit 10) when input sequence has < 97 frames."""
    from synapse.errors import ContractValidationError

    short_seq = _make_dummy_sequence(17, "short_sequence")
    dummy_seq_a = _make_dummy_sequence(17, "caelum_17f")

    with mock.patch(
        "scripts.colab_runner.import_fgpp", side_effect=[short_seq, dummy_seq_a, short_seq]
    ):
        with pytest.raises(ContractValidationError, match="at least 97 frames") as exc_info:
            run_colab_suite(
                dataset_dir=tmp_path / "datasets",
                checkpoint_dir=tmp_path / "checkpoints",
                experiments=["e3"],
                mode="mock",
            )
        assert exc_info.value.exit_code == 10


@pytest.mark.slow
def test_colab_runner_e4_real_gpu_fails_closed_without_cuda_or_weights(tmp_path: Path) -> None:
    """Verify _verify_e4_real_gpu fails closed (exit 30) without CUDA or real Wan weights."""
    dummy_seq_a = _make_dummy_sequence(17, "caelum_17f")
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    fake_cpu_profile = {
        "cuda_available": False,
        "device_name": "cpu",
        "vram_gb": 0.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "float32",
        "lora_rank": 16,
    }
    with (
        mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=fake_cpu_profile),
        pytest.raises(BackendUnavailableError) as exc_info,
    ):
        _verify_e4_real_gpu(dummy_seq_a, checkpoint_dir)
    assert exc_info.value.exit_code == 30


def test_colab_runner_error_preserves_completed_metrics(tmp_path: Path) -> None:
    """Verify SynapseError handler preserves completed metrics in job.json."""
    from synapse.errors import ExitCode, SynapseError

    job_dir = tmp_path / "job"
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Pre-seed a checkpoint with e1 completed
    state = {
        "gpu_profile": {"cuda_available": False},
        "mode": "mock",
        "completed": {
            "e1": {"status": "PASS", "elapsed_sec": 1.5},
        },
    }
    state_path = checkpoint_dir / "colab_experiment_state.json"
    state_path.write_text(json.dumps(state), encoding="utf-8")

    # Initialize job workspace
    init_job_workspace(job_dir, "test_user", "test_job", "2026-11-18")

    # Simulate a SynapseError during e2 that should preserve e1 metrics
    err = SynapseError("GPU OOM during e2", ExitCode.BACKEND_UNAVAILABLE)

    from scripts.colab_runner import finalize_job_workspace

    finalize_job_workspace(
        job_dir,
        {"completed": state["completed"], "error": err.to_json_dict()},
        duration=5.0,
        status="FAILED",
    )

    job_json = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
    assert job_json["status"] == "FAILED"
    # Key assertion: completed metrics must be preserved via flattening, NOT wiped to {}
    assert job_json["metrics"]["e1_status"] == "PASS"
    assert job_json["metrics"]["e1_elapsed_sec"] == 1.5


def test_colab_notebook_cells_valid_python_ast() -> None:
    """Every code cell in workenv/google-colab/*.ipynb must parse cleanly via ast.parse."""
    import ast

    repo_root = Path(__file__).resolve().parent.parent
    notebooks = list((repo_root / "workenv" / "google-colab").glob("*.ipynb"))
    assert notebooks, "Expected at least one Colab notebook under workenv/google-colab/"

    for nb_path in notebooks:
        nb_data = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb_data.get("cells", [])):
            if cell.get("cell_type") != "code":
                continue
            raw_src = "".join(cell.get("source", []))
            # Strip Jupyter line magics (%cd, !bash) and shell continuation lines
            cleaned_lines: list[str] = []
            in_shell_cont = False
            for line in raw_src.splitlines():
                stripped = line.lstrip()
                if in_shell_cont:
                    in_shell_cont = line.rstrip().endswith("\\")
                    cleaned_lines.append("")
                    continue
                if stripped.startswith(("!", "%")):
                    in_shell_cont = line.rstrip().endswith("\\")
                    cleaned_lines.append("")
                    continue
                cleaned_lines.append(line)
            cleaned_src = "\n".join(cleaned_lines)
            try:
                ast.parse(cleaned_src, filename=f"{nb_path.name}#cell-{idx}")
            except SyntaxError as exc:
                pytest.fail(f"SyntaxError in {nb_path.name} cell #{idx}: {exc}")


def test_colab_scripts_no_insecure_curl() -> None:
    """No shell script under workenv/ or scripts/ may disable TLS verification (curl -k)."""
    import re

    repo_root = Path(__file__).resolve().parent.parent
    insecure_re = re.compile(r"\bcurl\b[^\n]*(\s-[a-zA-Z]*k\b|--insecure\b)")
    for folder in ("workenv", "scripts"):
        root = repo_root / folder
        if not root.is_dir():
            continue
        for script_path in root.rglob("*.sh"):
            text = script_path.read_text(encoding="utf-8")
            match = insecure_re.search(text)
            assert match is None, (
                f"Insecure TLS bypass (curl -k / --insecure) found in {script_path}: {match.group(0)}"
            )


def test_init_job_workspace_rejects_drive_root_without_dervgen() -> None:
    """Google Drive paths outside /dervgen/ must still be rejected."""
    with pytest.raises(ValueError, match="/dervgen/"):
        init_job_workspace(
            Path("/content/drive/MyDrive/polluted_job"),
            user="user1",
            job_id="job_bad",
            date_str="2026-11-21",
        )


def test_colab_runner_auto_mode_falls_back_to_mock_when_weights_absent(tmp_path: Path) -> None:
    """--mode=auto falls back cleanly to mock when CUDA exists but Wan weights are uncached."""
    fake_profile = {
        "cuda_available": True,
        "device_name": "NVIDIA L4",
        "vram_gb": 24.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "bfloat16",
        "lora_rank": 32,
    }
    dummy_seq_b = _make_dummy_sequence(17, "fulgur_export")
    dummy_seq_a = _make_dummy_sequence(17, "caelum_17f")
    # Provide non-degenerate spatial FGPP scene (foreground disc + base_color + depth gradient)
    # required by E1 Clean vs Defect quantitative verification.
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    fg_mask = ((xx - 32.0) ** 2 + (yy - 32.0) ** 2) <= 14.0**2
    grad = np.linspace(1.5, 10.0, 64, dtype=np.float32)[None, :].repeat(64, axis=0)
    grad[fg_mask] = 3.2
    base_color = np.zeros((64, 64, 3), dtype=np.float32)
    base_color[fg_mask] = np.array([0.75, 0.42, 0.30], dtype=np.float32)
    crypto = np.zeros((64, 64), dtype=np.uint32)
    crypto[fg_mask] = np.uint32(42)
    for seq in (dummy_seq_b, dummy_seq_a):
        for frame in seq.frames:
            frame.depth = grad.copy()
            frame.base_color = base_color.copy()
            frame.cryptomatte_id = crypto.copy()

    with (
        mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=fake_profile),
        mock.patch("scripts.colab_runner._has_wan_weights", return_value=False),
        mock.patch(
            "scripts.colab_runner.import_fgpp", side_effect=[dummy_seq_b, dummy_seq_a, dummy_seq_b]
        ),
        mock.patch.dict(
            "sys.modules", {"accelerate": mock.MagicMock(), "diffusers": mock.MagicMock()}
        ),
    ):
        state = run_colab_suite(
            dataset_dir=tmp_path / "datasets",
            checkpoint_dir=tmp_path / "checkpoints",
            experiments=["e1"],
            mode="auto",
        )
        assert "e1" in state["completed"]
        assert state["completed"]["e1"]["status"] == "PASS"
