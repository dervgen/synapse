"""Tests for RFC 0094 PR-131-03 & PLAN-0136 PR-136-07:
12 dervgen_serving real PyTorch nn.Module adapters, strict=True CAS loading,
input-dependent inference (G136-07), and fail-closed scalar-stub rejection (NEG-136-01).
"""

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
    encode_ndarray,
    get_adapter,
)
from dervgen_serving.adapters import export_reference_checkpoint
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

    server = create_http_server(
        "127.0.0.1", 0, cas_dir=tmp_path / "cas", allow_mock=True, allow_non_commercial=True
    )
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
    """G136-07: All 12 adapters load real nn.Module state_dict checkpoints (strict=True)
    and produce genuinely input-dependent neural outputs without hitting _infer_synthetic.
    """
    try:
        importlib.import_module("torch")
    except ImportError:
        pytest.skip("torch is required to test real PyTorch CAS weight inference")

    cas_dir = tmp_path / "cas"
    for idx, svc in enumerate(EXPECTED_TWELVE_SERVICES):
        export_reference_checkpoint(svc, cas_dir / svc / "model.pt", seed=100 + idx)

    rng = np.random.default_rng(7)
    frames_a = rng.integers(0, 120, size=(3, 24, 24, 3), dtype=np.uint8)
    frames_b = rng.integers(140, 255, size=(3, 24, 24, 3), dtype=np.uint8)

    for svc in EXPECTED_TWELVE_SERVICES:
        # NEG-M88-03: Default production mode (allow_mock=False, allow_synthetic_reference=False)
        # MUST fail closed with ServiceWeightsUnavailableError even if synthetic reference .pt exists.
        strict_adapter = get_adapter(svc, cas_dir=cas_dir, allow_mock=False)
        with pytest.raises(ServiceWeightsUnavailableError):
            strict_adapter.infer(
                {"frames": encode_ndarray(frames_a)},
                {"return_probs": True, "allow_non_commercial": True},
            )

        # Explicit synthetic reference opt-in exercises strict=True checkpoint loading in test harness
        adapter = get_adapter(
            svc, cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
        )

        def _forbid_mock(*_args: Any, _svc: str = svc, **_kwargs: Any) -> dict[str, Any]:
            raise AssertionError(
                f"{_svc} fell back to _infer_synthetic despite materialized weights"
            )

        monkeypatch.setattr(adapter, "_infer_synthetic", _forbid_mock)
        out = adapter.infer(
            {"frames": encode_ndarray(frames_a)},
            {"return_probs": True, "allow_non_commercial": True},
        )
        assert out["weights_loaded"] is True
        assert out["is_mock"] is True
        assert out["synthetic_reference"] is True
        assert out["device"].startswith(("cuda", "cpu"))

    # Verify input-dependent outputs across the 5 core RFC 0093 adapters (G136-07)
    sam_a = get_adapter(
        "sam2", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_a)}, {})
    sam_b = get_adapter(
        "sam2", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_b)}, {})
    assert sam_a["scores"] != sam_b["scores"]

    hp_a = get_adapter(
        "human_parsing", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_a)}, {"return_probs": True})
    hp_b = get_adapter(
        "human_parsing", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_b)}, {"return_probs": True})
    probs_a = decode_ndarray(hp_a["class_probabilities"])
    probs_b = decode_ndarray(hp_b["class_probabilities"])
    assert probs_a.shape == (3, 15, 24, 24)
    assert float(np.max(np.abs(probs_a - probs_b))) > 1e-4

    tr_a = get_adapter(
        "trellis", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_a)}, {})
    tr_b = get_adapter(
        "trellis", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_b)}, {})
    assert (
        float(np.max(np.abs(decode_ndarray(tr_a["vertices"]) - decode_ndarray(tr_b["vertices"]))))
        > 1e-5
    )

    wh_a = get_adapter(
        "wham", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_a)}, {"allow_non_commercial": True})
    wh_b = get_adapter(
        "wham", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_b)}, {"allow_non_commercial": True})
    assert (
        float(
            np.max(
                np.abs(
                    decode_ndarray(wh_a["joint_positions"])
                    - decode_ndarray(wh_b["joint_positions"])
                )
            )
        )
        > 1e-5
    )

    verts_a = rng.uniform(-0.5, 0.5, size=(32, 3)).astype(np.float32)
    verts_b = rng.uniform(0.2, 1.8, size=(32, 3)).astype(np.float32)
    ur_a = get_adapter(
        "unirig", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"vertices": encode_ndarray(verts_a)}, {})
    ur_b = get_adapter(
        "unirig", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"vertices": encode_ndarray(verts_b)}, {})
    assert int(ur_a["num_joints"]) == 65
    weights_a = decode_ndarray(ur_a["bone_weights"])
    weights_b = decode_ndarray(ur_b["bone_weights"])
    assert np.allclose(weights_a.sum(axis=1), 1.0, atol=1e-4)
    assert float(np.max(np.abs(weights_a - weights_b))) > 1e-5

    # Spot-check RFC 0094 tensor shapes
    gvhmr_out = get_adapter(
        "gvhmr", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_a)}, {"allow_non_commercial": True})
    assert decode_ndarray(gvhmr_out["joint_positions"]).shape == (3, 65, 3)

    hamer_out = get_adapter(
        "hamer", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_a)}, {"allow_non_commercial": True})
    assert decode_ndarray(hamer_out["left_hand_joints"]).shape == (3, 15, 3)

    smirk_out = get_adapter(
        "smirk", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({"frames": encode_ndarray(frames_a)}, {"allow_non_commercial": True})
    assert decode_ndarray(smirk_out["arkit52_weights"]).shape == (3, 52)
    assert len(smirk_out["blendshape_names"]) == 52

    buddi_out = get_adapter(
        "buddi", cas_dir=cas_dir, allow_mock=False, allow_synthetic_reference=True
    ).infer({}, {"allow_non_commercial": True})
    assert float(buddi_out["interpenetration_ratio"]) < 0.005


def test_neg_136_01_scalar_stub_checkpoint_rejected_with_exit_30_and_http_503(
    tmp_path: Path,
) -> None:
    """NEG-136-01: Legacy scalar-stub checkpoints must fail closed (Exit 30 / HTTP 503)."""
    try:
        torch: Any = importlib.import_module("torch")
    except ImportError:
        pytest.skip("torch is required to test scalar-stub checkpoint rejection")

    cas_dir = tmp_path / "scalar_stub_cas"
    for svc in ("sam2", "human_parsing", "trellis", "wham", "unirig"):
        svc_dir = cas_dir / svc
        svc_dir.mkdir(parents=True)
        torch.save(
            {
                "mask_threshold": torch.tensor([0.45]),
                "head_weight": torch.tensor([0.25]),
                "slat_scale": torch.tensor([1.0]),
                "traj_scale": torch.tensor([0.5]),
                "skin_temp": torch.tensor([2.0]),
            },
            svc_dir / "model.pt",
        )

    for svc in ("sam2", "human_parsing", "trellis", "wham", "unirig"):
        adp = get_adapter(svc, cas_dir=cas_dir, allow_mock=False)
        with pytest.raises(ServiceWeightsUnavailableError) as exc_info:
            adp.infer({"frame_shape": [2, 16, 16, 3]}, {"allow_non_commercial": True})
        assert exc_info.value.exit_code == 30
        assert "ERR_MODEL_WEIGHTS_INVALID" in str(exc_info.value)

    # Also verify HTTP 503 via live server
    server = create_http_server("127.0.0.1", 0, cas_dir=cas_dir, allow_mock=False)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        code, resp = _http_post(
            f"{base}/v1/sam2",
            {"inputs": {"frame_shape": [2, 16, 16, 3]}, "params": {}},
        )
        assert code == 503
        assert resp["status"] == "error"
        assert resp["error_code"] == "ERR_MODEL_WEIGHTS_INVALID"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    # Verify zero _extract_weight_scalar remnants in adapters.py
    adapters_src = (
        Path(__file__).resolve().parent.parent / "python" / "dervgen_serving" / "adapters.py"
    ).read_text(encoding="utf-8")
    assert "_extract_weight_scalar" not in adapters_src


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

    corrupt_cas = tmp_path / "corrupt_cas"
    (corrupt_cas / "gvhmr").mkdir(parents=True)
    (corrupt_cas / "gvhmr" / "model.pt").write_bytes(b"not-a-valid-pytorch-archive")
    adp = get_adapter("gvhmr", cas_dir=corrupt_cas, allow_mock=False)
    with pytest.raises(ServiceWeightsUnavailableError) as exc_info:
        adp.infer({}, {"allow_non_commercial": True})
    assert exc_info.value.exit_code == 30
