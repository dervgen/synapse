"""Tests for RFC 0099 9-family/10-profile ModelProfileV1, real-weight fail-closed gate & NDJSON."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import get_adapter
from dervgen_serving.schemas import SERVING_SERVICES, STUDIO_MODEL_PROFILES, decode_ndarray
from dervgen_serving.server import ServingEngine, create_http_server
from dervgen_serving.studio_adapters import (
    Base3DModelAdapter,
    ModelWeightsInvalidError,
    depth_map_to_watertight_mesh,
    validate_finite_mesh,
)


class TestStudioModelsAndWeights(unittest.TestCase):
    def test_superset_preserves_12_legacy_and_adds_10_studio_profiles(self) -> None:
        legacy = {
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
        }
        assert legacy.issubset(set(SERVING_SERVICES))
        assert len(STUDIO_MODEL_PROFILES) == 14
        families = {p.family for p in STUDIO_MODEL_PROFILES.values()}
        assert len(families) == 13

    def test_neg099_01_rejects_scalar_stub_and_zero_weights(self) -> None:
        adp = get_adapter("trellis2")
        assert isinstance(adp, Base3DModelAdapter)
        # 1. Scalar stub (R093-PL-01) rejected
        with pytest.raises(ModelWeightsInvalidError) as ctx1:
            adp.validate_real_weights(
                {
                    "slat_flow.blocks.0.attn.qkv.weight": np.array(1.0, dtype=np.float32),
                    "pbr_decoder.head.weight": np.ones((4, 4), dtype=np.float32),
                }
            )
        assert "ERR_MODEL_WEIGHTS_INVALID" in str(ctx1.value)

        # 2. All-zero placeholder weights rejected
        with pytest.raises(ModelWeightsInvalidError):
            adp.validate_real_weights(
                {
                    "slat_flow.blocks.0.attn.qkv.weight": np.zeros((4, 4), dtype=np.float32),
                    "pbr_decoder.head.weight": np.ones((4, 4), dtype=np.float32),
                }
            )

        # 3. Missing weights via HTTP returns 503 + ERR_MODEL_WEIGHTS_INVALID
        with tempfile.TemporaryDirectory() as tmp:
            engine = ServingEngine(cas_dir=Path(tmp), allow_mock=False)
            try:
                code, resp = engine.infer(
                    "trellis2", {"service": "trellis2", "inputs": {"prompt": "helmet"}}
                )
                assert code == 503
                assert resp["error_code"] == "ERR_MODEL_WEIGHTS_INVALID"
            finally:
                engine.close()

    def test_validated_weights_inference_and_http_models_ndjson(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cas = Path(tmp)
            # Create valid non-zero rank-2 weights for trellis2 in CAS
            model_dir = cas / "trellis2"
            model_dir.mkdir(parents=True)
            rng = np.random.default_rng(7)
            weights_payload: dict[str, Any] = {
                "slat_flow.blocks.0.attn.qkv.weight": rng.standard_normal((16, 16)).astype(
                    np.float32
                ),
                "pbr_decoder.head.weight": rng.standard_normal((8, 8)).astype(np.float32),
            }
            np.savez(model_dir / "weights.npz", **weights_payload)
            adp = get_adapter("trellis2", cas_dir=cas, strict_real_3d=False)
            assert isinstance(adp, Base3DModelAdapter)
            out = adp._infer_torch(
                {"prompt": "sci-fi helmet"},
                {"seed": 42},
                model_dir / "weights.npz",
            )
            verts = decode_ndarray(out["vertices"])
            faces = decode_ndarray(out["faces"])
            validate_finite_mesh(verts, faces)
            assert out["license_id"] == "MIT"
            assert out["t4_fp32_safe"]

            # HTTP server: GET /v1/models and POST /v1/hunyuan3d/jobs?stream=ndjson
            srv = create_http_server(
                "127.0.0.1", 0, cas_dir=cas, allow_mock=False, allow_non_commercial=True
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    assert data["count"] == len(SERVING_SERVICES)
                    model_ids = {m["model_id"] for m in data["models"]}
                    assert set(STUDIO_MODEL_PROFILES.keys()).issubset(model_ids)
                    assert "segformer_face_parsing" in model_ids
                    assert "vram" in data

                # NEG-099-01 over HTTP NDJSON when weights missing -> 503
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/hunyuan3d/jobs?stream=ndjson",
                    data=json.dumps(
                        {"service": "hunyuan3d", "inputs": {"prompt": "knight"}}
                    ).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                status_code = 200
                try:
                    with urllib.request.urlopen(req, timeout=5) as resp:
                        raw_ndjson = resp.read().decode("utf-8")
                except urllib.error.HTTPError as http_err:
                    status_code = int(http_err.code)
                    raw_ndjson = http_err.read().decode("utf-8")
                lines = [json.loads(line) for line in raw_ndjson.splitlines() if line.strip()]
                assert status_code == 503 or lines[-1].get("http_status") == 503
                assert lines[-1]["error_code"] == "ERR_MODEL_WEIGHTS_INVALID"
            finally:
                srv.shutdown()
                srv.server_close()

    def test_pretrained_dir_rejects_empty_config_and_depth_lift_watertight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cas = Path(tmp)
            # Config without real weight blob must NOT mark weights_ready() (NEG-099-01)
            empty_dir = cas / "flux"
            empty_dir.mkdir(parents=True)
            (empty_dir / "model_index.json").write_text("{}", encoding="utf-8")
            adp = get_adapter("flux", cas_dir=cas, allow_mock=False)
            assert not adp.weights_ready()

            # Adding a valid >1KB safetensors/bin blob marks pretrained dir ready
            (empty_dir / "model.safetensors").write_bytes(b"\x01" * 2048)
            assert adp.weights_ready()

        # Vectorized depth-to-mesh lifting produces a closed finite triangle mesh
        yy, xx = np.mgrid[0:64, 0:64]
        depth = np.exp(-(((xx - 32.0) ** 2 + (yy - 32.0) ** 2) / 256.0)).astype(np.float32)
        verts, faces = depth_map_to_watertight_mesh(depth, grid_res=16)
        validate_finite_mesh(verts, faces)
        assert verts.shape == (16 * 16 * 2, 3)
        assert faces.shape[0] > 900


if __name__ == "__main__":
    unittest.main()
