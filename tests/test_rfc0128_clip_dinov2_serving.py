"""RFC 0128 / PLAN-0203 PR-203-11 tests: CLIP ViT-B/32 512d & DINOv2 768d serving endpoints."""

from __future__ import annotations

import base64
import io
import json
import math
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from dervgen_serving.cas import compute_sha256
from dervgen_serving.clip_embedding import (
    CLIP_EMBEDDING_DIM,
    DINOV2_EMBEDDING_DIM,
    sign_vault_callback,
)
from dervgen_serving.server import create_http_server


def _stage_npz_weights(cas_dir: Path, subdir: str, key: str, out_dim: int) -> Path:
    model_dir = cas_dir / subdir
    model_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(203)
    ckpt = model_dir / "weights.npz"
    np.savez(ckpt, **{key: rng.standard_normal((64, out_dim)).astype(np.float32)})
    digest = compute_sha256(ckpt)
    (model_dir / "SHA256SUMS").write_text(f"{digest}  {ckpt.name}\n", encoding="utf-8")
    return ckpt


def _http_post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def _make_png_bytes(seed: int) -> bytes:
    try:
        from PIL import Image

        arr = np.full((16, 16, 3), (seed * 37) % 255, dtype=np.uint8)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
        return buf.getvalue()
    except Exception:
        return f"synthetic-view-{seed}".encode()


def test_neg_203_07_clip_and_dinov2_fail_closed_when_weights_missing(tmp_path: Path) -> None:
    """NEG-203-07: missing CAS weights return HTTP 503 Fail-Closed with zero dummy vectors."""
    srv = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "empty_cas")
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        code, body = _http_post_json(f"http://127.0.0.1:{port}/encode-text", {"text": "red brick"})
        assert code == 503
        assert body["error_code"] == "ERR_CLIP_WEIGHTS_UNAVAILABLE"
        assert "embedding" not in body

        img_b64 = base64.b64encode(_make_png_bytes(1)).decode("ascii")
        code2, body2 = _http_post_json(
            f"http://127.0.0.1:{port}/encode-image", {"image_base64": img_b64}
        )
        assert code2 == 503
        assert body2["error_code"] == "ERR_CLIP_WEIGHTS_UNAVAILABLE"

        code3, body3 = _http_post_json(
            f"http://127.0.0.1:{port}/encode-shape-768", {"image_base64s": [img_b64]}
        )
        assert code3 == 503
        assert body3["error_code"] == "ERR_DINOV2_WEIGHTS_UNAVAILABLE"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_g203_09_clip_512d_dinov2_768d_and_hmac_callback(tmp_path: Path) -> None:
    """G203-09: verified CAS weights serve 512d CLIP + 768d DINOv2 and sign HMAC callback."""
    cas_dir = tmp_path / "cas"
    _stage_npz_weights(cas_dir, "clip_vit_b32", "text_proj", CLIP_EMBEDDING_DIM)
    _stage_npz_weights(cas_dir, "dinov2_vitb14", "shape_proj", DINOV2_EMBEDDING_DIM)

    received: list[tuple[str, bytes]] = []

    class _VaultCallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received.append((self.headers.get("X-Vault-Signature", ""), raw))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"ok"}')

    cb_srv = ThreadingHTTPServer(("127.0.0.1", 0), _VaultCallbackHandler)
    cb_port = cb_srv.server_address[1]
    cb_thread = threading.Thread(target=cb_srv.serve_forever, daemon=True)
    cb_thread.start()

    srv = create_http_server("127.0.0.1", 0, cas_dir=cas_dir)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. /encode-text (512d L2-normalized, MIT commercial_allowed)
        code, resp = _http_post_json(
            f"http://127.0.0.1:{port}/encode-text", {"text": "weathered red clay brick"}
        )
        assert code == 200
        assert resp["dim"] == CLIP_EMBEDDING_DIM
        assert resp["commercial_allowed"] is True
        assert resp["license"] == "MIT"
        assert len(resp["embedding"]) == CLIP_EMBEDDING_DIM
        norm = math.sqrt(sum(v * v for v in resp["embedding"]))
        assert abs(norm - 1.0) < 1e-4

        # 2. /encode-image over 6 multiview PNGs
        views = []
        for idx in range(6):
            p = tmp_path / f"multiview_{idx}.png"
            p.write_bytes(_make_png_bytes(idx + 1))
            views.append(str(p))
        code_img, resp_img = _http_post_json(
            f"http://127.0.0.1:{port}/encode-image", {"image_paths": views}
        )
        assert code_img == 200
        assert resp_img["views_used"] == 6
        assert len(resp_img["embedding"]) == CLIP_EMBEDDING_DIM

        # 3. /encode-shape-768 with signed HMAC callback to Asset Vault
        secret = "vault-hmac-secret-203"
        code_dino, resp_dino = _http_post_json(
            f"http://127.0.0.1:{port}/encode-shape-768",
            {
                "image_paths": views,
                "asset_id": "00000000-0000-0000-0000-000000000203",
                "callback_url": f"http://127.0.0.1:{cb_port}/api/v1/internal/embeddings/callback",
                "callback_secret": secret,
            },
        )
        assert code_dino == 200
        assert resp_dino["dim"] == DINOV2_EMBEDDING_DIM
        assert resp_dino["license"] == "Apache-2.0"
        assert resp_dino["callback_status"] == 200
        assert len(received) == 1
        sig, raw_body = received[0]
        assert sig == sign_vault_callback(raw_body, secret)

        # 4. Tampered SHA-256 fails closed
        (cas_dir / "clip_vit_b32" / "SHA256SUMS").write_text(
            "0" * 64 + "  weights.npz\n", encoding="utf-8"
        )
        code_tamper, body_tamper = _http_post_json(
            f"http://127.0.0.1:{port}/encode-text", {"text": "tamper test"}
        )
        assert code_tamper == 503
        assert body_tamper["error_code"] == "ERR_CLIP_WEIGHTS_UNAVAILABLE"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)
        cb_srv.shutdown()
        cb_srv.server_close()
        cb_thread.join(timeout=2.0)
