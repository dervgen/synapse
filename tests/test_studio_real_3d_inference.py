"""Tests for PLAN-0141 PR-141-04a: real-3D runner registry, strict_real_3d fail-closed, sm_80+ bf16."""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import get_adapter
from dervgen_serving.schemas import decode_ndarray, encode_ndarray
from dervgen_serving.server import ServingEngine
from dervgen_serving.studio_adapters import (
    Base3DModelAdapter,
    Real3DRuntimeUnavailableError,
    ReconModelRunnerRegistry,
    _select_cuda_device_and_dtype,
    validate_finite_mesh,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tetrahedron_payload() -> dict[str, Any]:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.3, 1.0],
        ],
        dtype=np.float32,
    )
    faces = np.array(
        [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]],
        dtype=np.int32,
    )
    return {
        "vertices": encode_ndarray(verts),
        "faces": encode_ndarray(faces),
    }


def test_select_cuda_device_and_dtype_t4_fp16_vs_ampere_bf16() -> None:
    """T4 (sm_75) uses float16, Ampere+ (sm_80+) uses bfloat16, CPU uses float32."""

    def _fake_torch(cuda_avail: bool, cap: tuple[int, int] = (7, 5)) -> Any:
        return SimpleNamespace(
            float16="torch.float16",
            bfloat16="torch.bfloat16",
            float32="torch.float32",
            device=lambda name: f"device:{name}",
            cuda=SimpleNamespace(
                is_available=lambda: cuda_avail,
                get_device_capability=lambda _idx: cap,
            ),
        )

    dev_t4, dtype_t4 = _select_cuda_device_and_dtype(_fake_torch(True, (7, 5)))
    assert dev_t4 == "device:cuda"
    assert dtype_t4 == "torch.float16"

    dev_a100, dtype_a100 = _select_cuda_device_and_dtype(_fake_torch(True, (8, 0)))
    assert dev_a100 == "device:cuda"
    assert dtype_a100 == "torch.bfloat16"

    dev_l4, dtype_l4 = _select_cuda_device_and_dtype(_fake_torch(True, (8, 9)))
    assert dev_l4 == "device:cuda"
    assert dtype_l4 == "torch.bfloat16"

    dev_cpu, dtype_cpu = _select_cuda_device_and_dtype(_fake_torch(False))
    assert dev_cpu == "device:cpu"
    assert dtype_cpu == "torch.float32"


def test_neg141_01_strict_real_3d_rejects_projection_fallback(tmp_path: Path) -> None:
    """NEG-141-01: strict_real_3d=True forbids verified_checkpoint_projection / 2.5D relief fallback."""
    ReconModelRunnerRegistry.clear_custom_runners()
    model_dir = tmp_path / "trellis2"
    model_dir.mkdir(parents=True)
    rng = np.random.default_rng(11)
    weights_payload: dict[str, Any] = {
        "slat_flow.blocks.0.attn.qkv.weight": rng.standard_normal((16, 16)).astype(np.float32),
        "pbr_decoder.head.weight": rng.standard_normal((8, 8)).astype(np.float32),
    }
    np.savez(model_dir / "weights.npz", **weights_payload)

    adp_nonstrict = get_adapter(
        "trellis2", cas_dir=tmp_path, allow_mock=False, strict_real_3d=False
    )
    assert isinstance(adp_nonstrict, Base3DModelAdapter)
    # Explicit server-side non-strict opt-in preserves backward compatibility
    non_strict = adp_nonstrict._infer_torch(
        {"prompt": "helmet"},
        {"seed": 7},
        model_dir / "weights.npz",
    )
    assert non_strict["inference_backend"] == "verified_checkpoint_projection"

    adp = get_adapter("trellis2", cas_dir=tmp_path, allow_mock=False)
    assert isinstance(adp, Base3DModelAdapter)

    # Strict real-3D mode MUST fail closed with ERR_REAL_3D_RUNTIME_UNAVAILABLE (HTTP 503)
    with pytest.raises(Real3DRuntimeUnavailableError) as exc_info:
        adp._infer_torch(
            {"prompt": "helmet"},
            {"seed": 7, "strict_real_3d": True},
            model_dir / "weights.npz",
        )
    assert exc_info.value.http_status == 503
    assert exc_info.value.error_code == "ERR_REAL_3D_RUNTIME_UNAVAILABLE"

    # Also verify end-to-end via ServingEngine
    engine = ServingEngine(cas_dir=tmp_path, allow_mock=False)
    try:
        code, resp = engine.infer(
            "trellis2",
            {
                "service": "trellis2",
                "inputs": {"prompt": "helmet"},
                "params": {"strict_real_3d": True},
            },
        )
        assert code == 503
        assert resp["error_code"] == "ERR_REAL_3D_RUNTIME_UNAVAILABLE"
    finally:
        engine.close()


def test_recon_runner_registry_native_dispatch(tmp_path: Path) -> None:
    """Registered native 3D runners satisfy strict_real_3d=True and return validated finite meshes."""
    ReconModelRunnerRegistry.clear_custom_runners()
    try:
        ReconModelRunnerRegistry.register(
            "hunyuan3d",
            lambda _dir, _inp, _params: _make_tetrahedron_payload(),
        )
        adp = get_adapter("hunyuan3d", cas_dir=tmp_path, allow_mock=False)
        assert adp.weights_ready()
        out = adp._infer_with_weights({"prompt": "knight"}, {"strict_real_3d": True})
        assert out["real_3d_model"] is True
        assert out["inference_backend"] == "native_3d_hunyuan3d"
        assert out["model_id"] == "hunyuan3d"
        verts = decode_ndarray(out["vertices"])
        faces = decode_ndarray(out["faces"])
        validate_finite_mesh(verts, faces)
        assert verts.shape == (4, 3)
        assert faces.shape == (4, 3)
    finally:
        ReconModelRunnerRegistry.clear_custom_runners()


def test_recon_runner_registry_isolated_subprocess_worker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolated worker subprocess configured via server-side env executes JSON+ndarray IPC."""
    ReconModelRunnerRegistry.clear_custom_runners()
    worker_script = tmp_path / "mock_trellis2_worker.py"
    worker_script.write_text(
        "\n".join(
            [
                "import json, sys",
                f"sys.path.insert(0, {str(_REPO_ROOT / 'python')!r})",
                "import numpy as np",
                "from dervgen_serving.schemas import encode_ndarray",
                "req = json.loads(sys.stdin.read())",
                "verts = np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]], dtype=np.float32)",
                "faces = np.array([[0,2,1],[0,1,3],[1,2,3],[2,0,3]], dtype=np.int32)",
                "out = {'vertices': encode_ndarray(verts), 'faces': encode_ndarray(faces), 'worker_model': req['model_id']}",
                "print(json.dumps(out))",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("DERVGEN_RECON_WORKER_TRELLIS2", f"{sys.executable} {worker_script}")

    adp = get_adapter("trellis2", cas_dir=tmp_path, allow_mock=False)
    out = adp._infer_with_weights(
        {"prompt": "robot"},
        {"strict_real_3d": True},
    )
    assert out["real_3d_model"] is True
    assert out["inference_backend"] == "isolated_worker_3d"
    assert out["worker_model"] == "trellis2"
    verts = decode_ndarray(out["vertices"])
    faces = decode_ndarray(out["faces"])
    validate_finite_mesh(verts, faces)


def test_studio_adapters_zero_python_loops_ast() -> None:
    """R-PY-01 / NEG-0100-07: studio_adapters.py must contain zero imperative Python loops."""
    src = (_REPO_ROOT / "python" / "dervgen_serving" / "studio_adapters.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    loops = [
        (node.lineno, type(node).__name__)
        for node in ast.walk(tree)
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While))
    ]
    assert not loops, f"Imperative Python loops found in studio_adapters.py: {loops}"
