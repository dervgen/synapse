"""Contract and AST-audit tests for PR-M91-02 (colab_runner & run_gpu_smoke).

CPU-runnable on ubuntu24 (no GPU required). Validates:
1. ``EXPERIMENTS == ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]`` and ``--exp all``.
2. AST audit: ZERO calls/references to ``build_mock_dit_backbone`` inside any
   ``real-gpu`` runner function in ``scripts/colab_runner.py`` or anywhere in
   ``scripts/_colab_real_gpu.py`` (plus zero other mock generators/encoders).
3. Unknown experiment/stage raises ``NotImplementedStageError`` and CLI exits 50.
4. ``real-gpu`` mode on CPU-only host fails closed with Exit Code 30.
5. Non-empty ``mock_fallbacks_used`` in ``real-gpu`` report finalizer exits 40.
6. ``scripts/run_gpu_smoke.py`` supports ``--fgpp-dir`` and ``--strict-real``,
   emitting ``execution_tier`` + ``mock_fallbacks_used`` and failing closed
   with Exit Code 30 when ``--strict-real`` lacks CUDA or real Wan weights.
"""

from __future__ import annotations

import ast
import json
import sys
import types
from pathlib import Path
from typing import Any
from unittest import mock

import numpy as np
import pytest
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ExitCode,
    NotImplementedStageError,
    QualityGateError,
)
from synapse.fgpp import CameraParams, FGPPFrame, FGPPSequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from scripts import colab_runner, run_gpu_smoke  # noqa: E402

COLAB_RUNNER_PATH = REPO_ROOT / "scripts" / "colab_runner.py"
COLAB_REAL_GPU_PATH = REPO_ROOT / "scripts" / "_colab_real_gpu.py"


def _collect_identifiers_in_node(node: ast.AST) -> set[str]:
    """Collect every Name, Attribute, imported name, and Call target inside *node*."""
    found: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            found.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            found.add(sub.attr)
        elif isinstance(sub, (ast.ImportFrom, ast.Import)):
            for alias in sub.names:
                found.add(alias.name)
                if alias.asname:
                    found.add(alias.asname)
    return found


def _make_fgpp_sequence(num_frames: int = 5, width: int = 64, height: int = 64) -> FGPPSequence:
    cam = CameraParams(
        fx=float(width),
        fy=float(height),
        cx=width / 2.0,
        cy=height / 2.0,
        width=width,
        height=height,
    )
    depth = np.linspace(1.0, 5.0, width, dtype=np.float32)[None, :].repeat(height, axis=0)
    normal = np.zeros((height, width, 3), dtype=np.float16)
    normal[:, :, 2] = np.float16(1.0)
    radiance = np.full((height, width, 3), 0.5, dtype=np.float16)
    crypto = np.ones((height, width), dtype=np.uint32) * 7
    return FGPPSequence(
        scene_id="golden_smoke_test",
        fps=24.0,
        frames=[
            FGPPFrame(
                frame_index=i,
                camera=cam,
                depth=depth.copy(),
                world_normal=normal.copy(),
                direct_radiance=radiance.copy(),
                cryptomatte_id=crypto.copy(),
            )
            for i in range(num_frames)
        ],
    )


# ---------------------------------------------------------------------------
# 1. Experiment registry & CLI choices
# ---------------------------------------------------------------------------


def test_experiments_registry_covers_all_seven_stages() -> None:
    """EXPERIMENTS and EXP_CLI_CHOICES must cover all 7 stages e1..e7."""
    assert colab_runner.EXPERIMENTS == ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]
    assert list(colab_runner.EXP_CLI_CHOICES) == [
        "all",
        "e1",
        "e2",
        "e3",
        "e4",
        "e5",
        "e6",
        "e7",
    ]


# ---------------------------------------------------------------------------
# 2. AST / Static isolation audits
# ---------------------------------------------------------------------------


def test_ast_zero_build_mock_dit_backbone_in_real_gpu_paths() -> None:
    """AST audit: ZERO build_mock_dit_backbone calls in real-gpu runner functions."""
    # Check every real-gpu function in scripts/colab_runner.py
    runner_tree = ast.parse(COLAB_RUNNER_PATH.read_text(encoding="utf-8"))
    real_gpu_fns = [
        node
        for node in ast.walk(runner_tree)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and "real_gpu" in node.name
    ]
    assert len(real_gpu_fns) >= 7, (
        f"Expected >= 7 real_gpu runner functions in colab_runner.py, found {len(real_gpu_fns)}"
    )
    for fn in real_gpu_fns:
        idents = _collect_identifiers_in_node(fn)
        assert "build_mock_dit_backbone" not in idents, (
            f"Forbidden build_mock_dit_backbone reference in colab_runner.{fn.name}"
        )

    # Also audit the entire scripts/_colab_real_gpu.py module
    assert COLAB_REAL_GPU_PATH.is_file(), "Expected scripts/_colab_real_gpu.py helper module"
    real_gpu_src = COLAB_REAL_GPU_PATH.read_text(encoding="utf-8")
    real_gpu_tree = ast.parse(real_gpu_src)
    all_real_idents = _collect_identifiers_in_node(real_gpu_tree)

    forbidden_mocks = {
        "build_mock_dit_backbone",
        "MockVideoAdapter",
        "MockSAM2Backend",
        "MockDiffusionRendererBackend",
        "LinearProjectionEncoder",
        "LinearProjectionTextEncoder",
        "generate_procedural_mesh",
    }
    leaked = forbidden_mocks & all_real_idents
    assert not leaked, f"Forbidden mock symbols found in _colab_real_gpu.py: {sorted(leaked)}"


def test_ast_no_silent_unknown_stage_pass_in_colab_runner() -> None:
    """colab_runner.py must never return a silent PASS string for unknown stages."""
    src = COLAB_RUNNER_PATH.read_text(encoding="utf-8")
    assert "Stage {exp} completed" not in src
    assert "NotImplementedStageError" in src


# ---------------------------------------------------------------------------
# 3. Unknown stage -> NotImplementedStageError (Exit Code 50)
# ---------------------------------------------------------------------------


def test_unknown_stage_raises_not_implemented_exit_50(tmp_path: Path) -> None:
    """run_colab_suite raises NotImplementedStageError(50) on unknown stage in both modes."""
    with pytest.raises(NotImplementedStageError) as exc_mock:
        colab_runner.run_colab_suite(
            dataset_dir=tmp_path / "ds",
            checkpoint_dir=tmp_path / "ckpt",
            experiments=["e99"],
            mode="mock",
        )
    assert exc_mock.value.exit_code == ExitCode.NOT_IMPLEMENTED
    assert int(exc_mock.value.exit_code) == 50

    fake_cuda = {
        "cuda_available": True,
        "device_name": "NVIDIA L4",
        "vram_gb": 24.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "bfloat16",
        "lora_rank": 32,
    }
    with (
        mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=fake_cuda),
        pytest.raises(NotImplementedStageError) as exc_real,
    ):
        colab_runner.run_colab_suite(
            dataset_dir=tmp_path / "ds",
            checkpoint_dir=tmp_path / "ckpt",
            experiments=["unknown_stage"],
            mode="real-gpu",
        )
    assert exc_real.value.exit_code == ExitCode.NOT_IMPLEMENTED
    assert int(exc_real.value.exit_code) == 50


def test_cli_unknown_stage_returns_exit_50_json(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI --exp e99 exits with code 50 and structured JSON error."""
    rc = colab_runner.main(
        [
            "--bundle",
            str(tmp_path / "absent.tar.gz"),
            "--dataset-dir",
            str(tmp_path / "ds"),
            "--job-dir",
            str(tmp_path / "job_unknown"),
            "--mode",
            "mock",
            "--exp",
            "e99",
        ]
    )
    assert rc == 50
    err_out = capsys.readouterr().err
    payload = json.loads(err_out)
    assert payload["exit_code"] == 50
    assert payload["error_type"] == "NotImplementedStageError"
    assert payload["agent_fix_hint"]


# ---------------------------------------------------------------------------
# 4. real-gpu on CPU-only host -> Exit Code 30
# ---------------------------------------------------------------------------


def test_cli_real_gpu_on_cpu_host_fails_closed_exit_30(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--mode real-gpu on CPU-only host must fail closed with Exit Code 30."""
    cpu_profile = {
        "cuda_available": False,
        "device_name": "cpu",
        "vram_gb": 0.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "float32",
        "lora_rank": 16,
    }
    with mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=cpu_profile):
        rc = colab_runner.main(
            [
                "--bundle",
                str(tmp_path / "absent.tar.gz"),
                "--dataset-dir",
                str(tmp_path / "ds"),
                "--job-dir",
                str(tmp_path / "job_cpu_fail"),
                "--mode",
                "real-gpu",
                "--exp",
                "all",
            ]
        )
    assert rc == 30
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["exit_code"] == 30
    assert err_payload["error_type"] == "BackendUnavailableError"


# ---------------------------------------------------------------------------
# 5. real-gpu mock_fallbacks_used report audit -> Exit Code 40
# ---------------------------------------------------------------------------


def test_real_gpu_report_audit_rejects_non_empty_mock_fallbacks_exit_40(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Non-empty mock_fallbacks_used in real-gpu report must trigger Exit Code 40."""
    clean_state: dict[str, Any] = {
        "mode": "real-gpu",
        "mock_fallbacks_used": [],
        "completed": {
            "e1": {
                "status": "PASS",
                "mode": "real-gpu",
                "execution_tier": "real_weights",
                "mock_fallbacks_used": [],
            }
        },
    }
    colab_runner.audit_real_gpu_report(clean_state)

    tainted_top: dict[str, Any] = {
        "mode": "real-gpu",
        "mock_fallbacks_used": ["mock_dit_backbone"],
        "completed": {},
    }
    with pytest.raises(QualityGateError) as exc_top:
        colab_runner.audit_real_gpu_report(tainted_top)
    assert exc_top.value.exit_code == 40

    tainted_stage: dict[str, Any] = {
        "mode": "real-gpu",
        "mock_fallbacks_used": [],
        "completed": {
            "e4": {
                "status": "PASS",
                "mode": "real-gpu",
                "mock_fallbacks_used": ["linear_projection_encoder"],
            }
        },
    }
    with pytest.raises(QualityGateError) as exc_stage:
        colab_runner.audit_real_gpu_report(tainted_stage)
    assert exc_stage.value.exit_code == 40

    # End-to-end CLI exit code 40 when finalizer audits a tainted real-gpu suite result
    cuda_profile = {
        "cuda_available": True,
        "device_name": "NVIDIA L4",
        "vram_gb": 24.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "bfloat16",
        "lora_rank": 32,
    }
    with (
        mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=cuda_profile),
        mock.patch("scripts.colab_runner.run_colab_suite", return_value=tainted_top),
    ):
        rc = colab_runner.main(
            [
                "--bundle",
                str(tmp_path / "absent.tar.gz"),
                "--dataset-dir",
                str(tmp_path / "ds"),
                "--job-dir",
                str(tmp_path / "job_tainted"),
                "--mode",
                "real-gpu",
                "--exp",
                "e1",
            ]
        )
    assert rc == 40
    err_payload = json.loads(capsys.readouterr().err)
    assert err_payload["exit_code"] == 40
    assert err_payload["error_type"] == "QualityGateError"


# ---------------------------------------------------------------------------
# 6. E6 real-gpu strict video & native @aether//geo contracts
# ---------------------------------------------------------------------------


def test_e6_real_gpu_forbids_missing_video_and_requires_native_aether_geo(tmp_path: Path) -> None:
    """E6 real-gpu must require native @aether//geo (exit 30) and real video input (exit 20)."""
    cuda_profile = {
        "cuda_available": True,
        "device_name": "NVIDIA L4",
        "vram_gb": 24.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "bfloat16",
        "lora_rank": 32,
    }
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: True))
    with (
        mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=cuda_profile),
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("synapse.bridge.aether_bridge.has_aether_geo", return_value=False),
        pytest.raises(BackendUnavailableError) as exc_geo,
    ):
        colab_runner._verify_e6_real_gpu(tmp_path / "ckpt", video_path=None)
    assert exc_geo.value.exit_code == 30

    with (
        mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=cuda_profile),
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch("synapse.bridge.aether_bridge.has_aether_geo", return_value=True),
        pytest.raises(AssetNotFoundError) as exc_vid,
    ):
        colab_runner._verify_e6_real_gpu(tmp_path / "ckpt", video_path=None)
    assert exc_vid.value.exit_code == 20


# ---------------------------------------------------------------------------
# 7. run_gpu_smoke.py --fgpp-dir & --strict-real contracts
# ---------------------------------------------------------------------------


def test_run_gpu_smoke_cli_parses_fgpp_dir_and_strict_real_fails_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_gpu_smoke parses --fgpp-dir and --strict-real and fails closed (30) without CUDA/weights."""
    monkeypatch.delenv("WAN_MODEL_PATH", raising=False)
    fgpp_dir = tmp_path / "golden_fgpp"
    fgpp_dir.mkdir()

    # Dry-run accepts --fgpp-dir and --strict-real
    with mock.patch(
        "scripts.run_gpu_smoke._probe_gpu",
        return_value={"cuda_available": False, "device_name": "cpu", "vram_gb": 0.0},
    ):
        rc_dry = run_gpu_smoke.main(
            [
                "--dry-run",
                "--strict-real",
                "--fgpp-dir",
                str(fgpp_dir),
                "--json",
            ]
        )
    assert rc_dry == 0
    dry_payload = json.loads(capsys.readouterr().out)
    assert dry_payload["strict_real"] is True
    assert dry_payload["execution_tier"] == "real_weights"
    assert dry_payload["fgpp_dir"] == str(fgpp_dir)

    # --strict-real without CUDA -> Exit Code 30
    with mock.patch(
        "scripts.run_gpu_smoke._probe_gpu",
        return_value={"cuda_available": False, "device_name": "cpu", "vram_gb": 0.0},
    ):
        rc_no_cuda = run_gpu_smoke.main(["--strict-real", "--json"])
    assert rc_no_cuda == 30
    no_cuda_payload = json.loads(capsys.readouterr().out)
    assert no_cuda_payload["exit_code"] == 30

    # --strict-real with mocked CUDA but missing WAN weights -> Exit Code 30 (no mock fallback)
    with mock.patch(
        "scripts.run_gpu_smoke._probe_gpu",
        return_value={"cuda_available": True, "device_name": "MockCUDA-L4", "vram_gb": 24.0},
    ):
        rc_no_weights = run_gpu_smoke.main(["--strict-real", "--json"])
    assert rc_no_weights == 30
    no_weights_payload = json.loads(capsys.readouterr().out)
    assert no_weights_payload["exit_code"] == 30


def test_run_gpu_smoke_fgpp_dir_loads_golden_fgpp_without_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_wan_single_window_stage loads real FGPP via import_fgpp when --fgpp-dir is set."""
    fgpp_dir = tmp_path / "golden_fgpp"
    fgpp_dir.mkdir()
    golden_seq = _make_fgpp_sequence(num_frames=7, width=64, height=64)

    model_dir = tmp_path / "wan_real_ckpt"
    model_dir.mkdir()

    class _FakeWanBackend:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def submit(self, _payload: Any, config: Any) -> np.ndarray:
            rng = np.random.default_rng(11)
            return np.asarray(
                rng.integers(
                    30,
                    220,
                    size=(config.num_frames, config.height, config.width, 3),
                    dtype=np.uint8,
                ),
                dtype=np.uint8,
            )

    monkeypatch.setattr("synapse.adapters.wan_diffusers.DiffusersWanBackend", _FakeWanBackend)

    with mock.patch("synapse.fgpp.import_fgpp", return_value=golden_seq) as mock_import:
        stage_res = run_gpu_smoke._run_wan_single_window_stage(
            model_dir,
            device="cuda:0",
            fgpp_dir=fgpp_dir,
            strict_real=True,
        )

    mock_import.assert_called_once_with(fgpp_dir, lazy=False)
    assert stage_res["status"] == "passed"
    assert stage_res["fgpp_source"] == "golden_fgpp"
    assert stage_res["fgpp_scene_id"] == "golden_smoke_test"
    assert stage_res["fgpp_num_frames"] == 5
    assert stage_res["frames_shape"] == [5, 64, 64, 3]


def test_run_gpu_smoke_distinguishes_real_weights_vs_mock_execution_tier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_gpu_smoke reports execution_tier='real_weights' vs 'mock' and mock_fallbacks_used."""
    fgpp_dir = tmp_path / "golden_fgpp"
    fgpp_dir.mkdir()
    model_dir = tmp_path / "wan_real_ckpt"
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "transformer" / "config.json").write_text(
        '{"_class_name": "WanTransformer3DModel", "in_channels": 4, "text_dim": 32}',
        encoding="utf-8",
    )

    class _FakeTensor:
        shape = (1, 16, 2, 2, 2)

    class _FakeStem:
        def to(self, _dev: Any) -> _FakeStem:
            return self

        def __call__(self, _cond: Any) -> _FakeTensor:
            return _FakeTensor()

    class _NullCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_torch = types.SimpleNamespace(
        device=lambda name: name,
        randn=lambda *args, **kwargs: _FakeTensor(),
        no_grad=lambda: _NullCtx(),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            max_memory_allocated=lambda _idx=0: 2 * 1024**3,
        ),
    )

    monkeypatch.delenv("WAN_MODEL_PATH", raising=False)

    # Case 1: Real weights + golden FGPP -> execution_tier == "real_weights", mock_fallbacks_used == []
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch(
            "scripts.run_gpu_smoke._probe_gpu",
            return_value={"cuda_available": True, "device_name": "MockCUDA-L4", "vram_gb": 24.0},
        ),
        mock.patch(
            "synapse.adapters.wan_diffusers._build_controlnext_patchify_stem",
            return_value=_FakeStem(),
        ),
        mock.patch(
            "scripts.run_gpu_smoke._run_wan_single_window_stage",
            return_value={
                "status": "passed",
                "fgpp_source": "golden_fgpp",
                "frames_shape": [5, 64, 64, 3],
            },
        ),
        mock.patch(
            "scripts.run_gpu_smoke._run_lora_smoke_stage",
            return_value=(
                {"status": "passed", "backbone_kind": "real", "injected_layers": 4, "loss": 0.25},
                {"status": "passed", "num_tensors": 8, "file_bytes": 4096},
                0.25,
            ),
        ),
    ):
        real_summary = run_gpu_smoke.run_gpu_smoke(
            wan_model_path=model_dir,
            fgpp_dir=fgpp_dir,
            strict_real=True,
        )

    assert real_summary["status"] == "PASS"
    assert real_summary["execution_tier"] == "real_weights"
    assert real_summary["mock_fallbacks_used"] == []

    # Case 2: No weights, non-strict -> execution_tier == "mock", mock_fallbacks_used populated
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch(
            "scripts.run_gpu_smoke._probe_gpu",
            return_value={"cuda_available": True, "device_name": "MockCUDA-T4", "vram_gb": 16.0},
        ),
        mock.patch(
            "synapse.adapters.wan_diffusers._build_controlnext_patchify_stem",
            return_value=_FakeStem(),
        ),
        mock.patch(
            "scripts.run_gpu_smoke._run_wan_single_window_stage",
            return_value={"status": "skipped_no_weights", "reason": "no weights"},
        ),
        mock.patch(
            "scripts.run_gpu_smoke._run_lora_smoke_stage",
            return_value=(
                {"status": "passed", "backbone_kind": "mock", "injected_layers": 2, "loss": 0.5},
                {"status": "passed", "num_tensors": 4, "file_bytes": 1024},
                0.5,
            ),
        ),
    ):
        mock_summary = run_gpu_smoke.run_gpu_smoke(strict_real=False)

    assert mock_summary["status"] == "PASS"
    assert mock_summary["execution_tier"] == "mock"
    assert "mock_dit_backbone" in mock_summary["mock_fallbacks_used"]
    assert "wan_inference_skipped_no_weights" in mock_summary["mock_fallbacks_used"]


# ---------------------------------------------------------------------------
# 8. M91 hardening regressions: cpu-verify E6 dispatch & strict-real --fgpp-dir
# ---------------------------------------------------------------------------


def test_cpu_verify_e6_dispatches_to_verify_e6_inverse_digital_twin(
    tmp_path: Path,
) -> None:
    """--mode cpu-verify --exp e6 must invoke _verify_e6_inverse_digital_twin (no mock twin fallback)."""
    sentinel_res: dict[str, Any] = {
        "status": "PASS",
        "aether_geo_native": False,
        "geometry_backend": "python",
        "clean_manifold_verified": True,
        "clean_chamfer_mm": 4.2,
        "corrupt_chamfer_mm": 21.0,
        "chamfer_differential_ratio": 5.0,
    }
    cpu_profile = {
        "cuda_available": False,
        "device_name": "cpu",
        "vram_gb": 0.0,
        "recommended_wan_model": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "enable_model_cpu_offload": True,
        "dtype": "float32",
        "lora_rank": 16,
    }
    job_dir = tmp_path / "job_e6_cpu_verify"
    with (
        mock.patch("scripts.colab_runner.detect_gpu_profile", return_value=cpu_profile),
        mock.patch(
            "scripts.run_cpu_verification._verify_e6_inverse_digital_twin",
            return_value=sentinel_res,
        ) as mock_e6_cpu,
        mock.patch(
            "scripts.colab_runner._verify_e6_mock_twin",
            side_effect=AssertionError("Must not fall back to _verify_e6_mock_twin in cpu-verify"),
        ),
    ):
        rc = colab_runner.main(
            [
                "--bundle",
                str(tmp_path / "absent.tar.gz"),
                "--dataset-dir",
                str(tmp_path / "ds"),
                "--job-dir",
                str(job_dir),
                "--mode",
                "cpu-verify",
                "--exp",
                "e6",
            ]
        )

    assert rc == 0
    mock_e6_cpu.assert_called_once_with()
    state = json.loads(
        (job_dir / "checkpoints" / "colab_experiment_state.json").read_text(encoding="utf-8")
    )
    e6_out = state["completed"]["e6"]
    assert e6_out["status"] == "PASS"
    assert e6_out["chamfer_differential_ratio"] == 5.0
    assert e6_out["mode"] == "cpu-verify"
    assert e6_out["mock_fallbacks_used"] == ["e6_cpu_verify"]


def test_run_gpu_smoke_strict_real_without_fgpp_dir_fails_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """--strict-real without --fgpp-dir must fail closed with Exit Code 20 + agent_fix_hint."""
    model_dir = tmp_path / "wan_real_ckpt"
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "transformer" / "config.json").write_text(
        '{"_class_name": "WanTransformer3DModel", "in_channels": 4, "text_dim": 32}',
        encoding="utf-8",
    )
    monkeypatch.delenv("WAN_MODEL_PATH", raising=False)

    with mock.patch(
        "scripts.run_gpu_smoke._probe_gpu",
        return_value={"cuda_available": True, "device_name": "MockCUDA-L4", "vram_gb": 24.0},
    ):
        rc = run_gpu_smoke.main(
            [
                "--strict-real",
                "--wan-model-path",
                str(model_dir),
                "--json",
            ]
        )

    assert rc == int(ExitCode.RESOURCE_MISSING) == 20
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 20
    assert payload["error_type"] == "AssetNotFoundError"
    assert "--fgpp-dir" in payload["agent_fix_hint"]

    # Direct stage call with strict_real=True and fgpp_dir=None also fails closed.
    with pytest.raises(AssetNotFoundError) as exc_stage:
        run_gpu_smoke._run_wan_single_window_stage(
            model_dir,
            device="cuda:0",
            fgpp_dir=None,
            strict_real=True,
        )
    assert exc_stage.value.exit_code == 20
    assert "--fgpp-dir" in exc_stage.value.agent_fix_hint

    # Even in non-strict mode, synthetic_64x64_fgpp fallback must NOT claim execution_tier='real_weights'.
    class _FakeTensor:
        shape = (1, 16, 2, 2, 2)

    class _FakeStem:
        def to(self, _dev: Any) -> _FakeStem:
            return self

        def __call__(self, _cond: Any) -> _FakeTensor:
            return _FakeTensor()

    class _NullCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *_args: Any) -> None:
            return None

    fake_torch = types.SimpleNamespace(
        device=lambda name: name,
        randn=lambda *args, **kwargs: _FakeTensor(),
        no_grad=lambda: _NullCtx(),
        cuda=types.SimpleNamespace(
            is_available=lambda: True,
            max_memory_allocated=lambda _idx=0: 2 * 1024**3,
        ),
    )
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch(
            "scripts.run_gpu_smoke._probe_gpu",
            return_value={"cuda_available": True, "device_name": "MockCUDA-L4", "vram_gb": 24.0},
        ),
        mock.patch(
            "synapse.adapters.wan_diffusers._build_controlnext_patchify_stem",
            return_value=_FakeStem(),
        ),
        mock.patch(
            "scripts.run_gpu_smoke._run_wan_single_window_stage",
            return_value={
                "status": "passed",
                "fgpp_source": "synthetic_64x64",
                "frames_shape": [5, 64, 64, 3],
            },
        ),
        mock.patch(
            "scripts.run_gpu_smoke._run_lora_smoke_stage",
            return_value=(
                {"status": "passed", "backbone_kind": "real", "injected_layers": 4, "loss": 0.25},
                {"status": "passed", "num_tensors": 8, "file_bytes": 4096},
                0.25,
            ),
        ),
    ):
        synth_summary = run_gpu_smoke.run_gpu_smoke(
            wan_model_path=model_dir,
            fgpp_dir=None,
            strict_real=False,
        )

    assert "synthetic_64x64_fgpp" in synth_summary["mock_fallbacks_used"]
    assert synth_summary["execution_tier"] == "mock"
