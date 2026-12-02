"""Tests for RFC 0099 9-family/10-profile ModelProfileV1, real-weight fail-closed gate & NDJSON."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from dervgen_serving.adapters import get_adapter
from dervgen_serving.schemas import SERVING_SERVICES, STUDIO_MODEL_PROFILES, decode_ndarray
from dervgen_serving.server import ServingEngine, create_http_server
from dervgen_serving.studio_adapters import ModelWeightsInvalidError, validate_finite_mesh


class TestStudioModelsAndWeights(unittest.TestCase):
    def test_superset_preserves_12_legacy_and_adds_10_studio_profiles(self) -> None:
        legacy = {
            "sam2", "human_parsing", "trellis", "wham", "unirig", "gvhmr",
            "hamer", "smirk", "multi_hmr", "buddi", "mv_adapter", "decloth",
        }
        self.assertTrue(legacy.issubset(set(SERVING_SERVICES)))
        self.assertEqual(len(STUDIO_MODEL_PROFILES), 10)
        families = {p.family for p in STUDIO_MODEL_PROFILES.values()}
        self.assertEqual(len(families), 9)

    def test_neg099_01_rejects_scalar_stub_and_zero_weights(self) -> None:
        adp = get_adapter("trellis2")
        # 1. Scalar stub (R093-PL-01) rejected
        with self.assertRaises(ModelWeightsInvalidError) as ctx1:
            adp.validate_real_weights({
                "slat_flow.blocks.0.attn.qkv.weight": np.array(1.0, dtype=np.float32),
                "pbr_decoder.head.weight": np.ones((4, 4), dtype=np.float32),
            })
        self.assertIn("ERR_MODEL_WEIGHTS_INVALID", str(ctx1.exception))

        # 2. All-zero placeholder weights rejected
        with self.assertRaises(ModelWeightsInvalidError):
            adp.validate_real_weights({
                "slat_flow.blocks.0.attn.qkv.weight": np.zeros((4, 4), dtype=np.float32),
                "pbr_decoder.head.weight": np.ones((4, 4), dtype=np.float32),
            })

        # 3. Missing weights via HTTP returns 503 + ERR_MODEL_WEIGHTS_INVALID
        with tempfile.TemporaryDirectory() as tmp:
            engine = ServingEngine(cas_dir=Path(tmp), allow_mock=False)
            try:
                code, resp = engine.infer("trellis2", {"service": "trellis2", "inputs": {"prompt": "helmet"}})
                self.assertEqual(code, 503)
                self.assertEqual(resp["error_code"], "ERR_MODEL_WEIGHTS_INVALID")
            finally:
                engine.close()

    def test_validated_weights_inference_and_http_models_ndjson(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cas = Path(tmp)
            # Create valid non-zero rank-2 weights for trellis2 in CAS
            model_dir = cas / "trellis2"
            model_dir.mkdir(parents=True)
            rng = np.random.default_rng(7)
            np.savez(
                model_dir / "weights.npz",
                **{
                    "slat_flow.blocks.0.attn.qkv.weight": rng.standard_normal((16, 16)).astype(np.float32),
                    "pbr_decoder.head.weight": rng.standard_normal((8, 8)).astype(np.float32),
                },
            )
            adp = get_adapter("trellis2", cas_dir=cas)
            out = adp._infer_torch(
                {"prompt": "sci-fi helmet"},
                {"seed": 42},
                model_dir / "weights.npz",
            )
            verts = decode_ndarray(out["vertices"])
            faces = decode_ndarray(out["faces"])
            validate_finite_mesh(verts, faces)
            self.assertEqual(out["license_id"], "MIT")
            self.assertTrue(out["t4_fp32_safe"])

            # HTTP server: GET /v1/models and POST /v1/trellis2/jobs?stream=ndjson
            srv = create_http_server("127.0.0.1", 0, cas_dir=cas, allow_mock=False)
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(data["count"], 10)
                    self.assertIn("vram", data)

                # NEG-099-01 over HTTP NDJSON when weights missing -> 503
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/hunyuan3d/jobs?stream=ndjson",
                    data=json.dumps({"service": "hunyuan3d", "inputs": {"prompt": "knight"}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as http_err:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(http_err.exception.code, 503)
                lines = [
                    json.loads(line)
                    for line in http_err.exception.read().decode("utf-8").splitlines()
                    if line.strip()
                ]
                self.assertEqual(lines[-1]["error_code"], "ERR_MODEL_WEIGHTS_INVALID")
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
