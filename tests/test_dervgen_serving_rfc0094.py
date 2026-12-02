"""Tests for RFC 0094 PR-131-03: 12 dervgen_serving adapters, real PyTorch CAS, and Exit 30."""

from __future__ import annotations

import importlib
import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving import (
    ARKIT52_NAMES,
    SERVING_SERVICES,
    ServiceWeightsUnavailableError,
    create_http_server,
    decode_ndarray,
    get_adapter,
)
from dervgen_serving.server import main as serving_main

EXPECTED_TWELVE_SERVICES: tuple[str, ...] = (
    "sam2",
    "human_parsing",
    "trellis",
    "wham",
    "unirig",
    "gvhmr",
    "hamer",
    "smirk",
    "multi_hmr",
    "buddi",
    "mv_adapter",
    "decloth",
)


def _http_post(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


def test_all_twelve_adapters_mock_http_contracts(tmp_path: Path) -> None:
    """Verify all 12 adapters (5 original + 7 RFC 0094) are registered and schema-valid."""
    for svc in EXPECTED_TWELVE_SERVICES:
        assert svc in SERVING_SERVICES
    assert len(ARKIT52_NAMES) == 52

    server = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "cas", allow_mock=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        for svc in EXPECTED_TWELVE_SERVICES:
            code, resp = _http_post(
                f"{base}/v1/{svc}",
                {"inputs": {"frame_shape": [2, 24, 24, 3]}, "params": {}},
            )
            assert code == 200, f"{svc} failed: {resp}"
            assert resp["status"] == "ok"
            assert resp["service"] == svc
            assert isinstance(resp["outputs"], dict)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_real_pytorch_cas_inference_never_hits_synthetic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR-131-03: All 12 adapters load real PyTorch CAS weights and bypass _infer_synthetic."""
    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        pytest.skip("torch is required to test real PyTorch CAS weight inference")

    cas_dir = tmp_path / "cas"
    for svc in EXPECTED_TWELVE_SERVICES:
        svc_dir = cas_dir / svc
        svc_dir.mkdir(parents=True)
        torch.save(
            {
                "mask_threshold": torch.tensor([0.45]),
                "head_weight": torch.tensor([0.25]),
                "slat_scale": torch.tensor([1.0]),
                "traj_scale": torch.tensor([0.5]),
                "skin_temp": torch.tensor([2.0]),
                "gravity_gain": torch.tensor([1.0]),
                "mano_beta": torch.tensor([0.5]),
                "expr_proj": torch.tensor([0.4]),
                "depth_bias": torch.tensor([0.5]),
                "contact_prior": torch.tensor([0.2]),
                "albedo_bias": torch.tensor([0.1]),
                "inpaint_gain": torch.tensor([1.0]),
            },
            svc_dir / "model.pt",
        )

    for svc in EXPECTED_TWELVE_SERVICES:
        adapter = get_adapter(svc, cas_dir=cas_dir, allow_mock=False)

        def _forbid_mock(*_args: Any, _svc: str = svc, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError(f"{_svc} fell back to _infer_synthetic despite materialized weights")

        monkeypatch.setattr(adapter, "_infer_synthetic", _forbid_mock)
        out = adapter.infer({"frame_shape": [3, 24, 24, 3]}, {"return_probs": True})
        assert out["weights_loaded"] is True
        assert out["device"].startswith(("cuda", "cpu"))

    # Spot-check key tensor outputs for RFC 0094 adapters
    gvhmr_out = get_adapter("gvhmr", cas_dir=cas_dir, allow_mock=False).infer(
        {"frame_shape": [3, 16, 16, 3]}, {}
    )
    assert decode_ndarray(gvhmr_out["joint_positions"]).shape == (3, 65, 3)

    hamer_out = get_adapter("hamer", cas_dir=cas_dir, allow_mock=False).infer(
        {"frame_shape": [3, 16, 16, 3]}, {}
    )
    assert decode_ndarray(hamer_out["left_hand_joints"]).shape == (3, 15, 3)

    smirk_out = get_adapter("smirk", cas_dir=cas_dir, allow_mock=False).infer(
        {"frame_shape": [3, 16, 16, 3]}, {}
    )
    assert decode_ndarray(smirk_out["arkit52_weights"]).shape == (3, 52)
    assert len(smirk_out["blendshape_names"]) == 52

    buddi_out = get_adapter("buddi", cas_dir=cas_dir, allow_mock=False).infer({}, {})
    assert float(buddi_out["interpenetration_ratio"]) < 0.005

    unirig_out = get_adapter("unirig", cas_dir=cas_dir, allow_mock=False).infer({}, {})
    assert int(unirig_out["num_joints"]) == 65
    weights = decode_ndarray(unirig_out["bone_weights"])
    assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-4)


def test_neg_131_02_fail_closed_exit_30_on_missing_or_corrupt_cas(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-131-02: Missing or corrupt CAS weights fail closed with Exit 30."""
    empty_cas = tmp_path / "empty_cas"
    rc = serving_main(["--cas-dir", str(empty_cas), "--check-weights"])
    assert rc == 30
    captured = json.loads(capsys.readouterr().out.strip())
    assert captured["exit_code"] == 30
    assert "gvhmr" in captured["missing_services"]

    # Corrupt checkpoint must also raise ServiceWeightsUnavailableError (exit_code=30)
    corrupt_cas = tmp_path / "corrupt_cas"
    (corrupt_cas / "gvhmr").mkdir(parents=True)
    (corrupt_cas / "gvhmr" / "model.pt").write_bytes(b"not-a-valid-pytorch-archive")
    adp = get_adapter("gvhmr", cas_dir=corrupt_cas, allow_mock=False)
    try:
        importlib.import_module("torch")
    except ImportError:
        with pytest.raises(ServiceWeightsUnavailableError) as exc_info:
            adp.infer({}, {})
        assert exc_info.value.exit_code == 30
    else:
        with pytest.raises(ServiceWeightsUnavailableError) as exc_info:
            adp.infer({}, {})
        assert exc_info.value.exit_code == 30
