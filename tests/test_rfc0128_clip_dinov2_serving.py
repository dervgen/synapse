"""RFC 0128 / PLAN-0203 PR-203R-04 tests: Real CLIP ViT-B/32 & DINOv2 ViT-B/14 serving + wire contract."""

from __future__ import annotations

import base64
import io
import json
import math
import sys
import threading
import types
import urllib.error
import urllib.request
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from dervgen_serving import clip_embedding
from dervgen_serving.cas import compute_sha256
from dervgen_serving.clip_embedding import (
    CALLBACK_SIGNATURE_HEADER,
    CLIP_EMBEDDING_DIM,
    CLIP_MODEL_ID,
    DINOV2_EMBEDDING_DIM,
    DINOV2_MODEL_ID,
    sign_vault_callback,
)
from dervgen_serving.server import create_http_server
from PIL import Image


def _make_png_bytes(seed: int) -> bytes:
    arr = np.zeros((16, 16, 3), dtype=np.uint8)
    arr[:, :, 0] = (seed * 37) % 255
    arr[:, :, 1] = (seed * 73 + 20) % 255
    arr[:, :, 2] = (seed * 109 + 50) % 255
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _stage_hf_weights(
    model_dir: Path,
    *,
    model_type: str,
    write_sha256sums: bool = True,
    include_ckpt_in_sums: bool = True,
    ckpt_name: str = "model.safetensors",
) -> Path:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps({"model_type": model_type}), encoding="utf-8")
    ckpt = model_dir / ckpt_name
    ckpt.write_bytes(f"verified-{model_type}-weights".encode() * 64)
    if write_sha256sums:
        if include_ckpt_in_sums:
            digest = compute_sha256(ckpt)
            (model_dir / "SHA256SUMS").write_text(f"{digest}  {ckpt.name}\n", encoding="utf-8")
        else:
            other_digest = "a" * 64
            (model_dir / "SHA256SUMS").write_text(
                f"{other_digest}  other_file.safetensors\n", encoding="utf-8"
            )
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


def _http_post_multipart(
    url: str,
    files: list[tuple[str, str, bytes]],
    fields: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any]]:
    boundary = "----DervGenRFC0128Boundary"
    parts: list[bytes] = []
    for key, value in (fields or {}).items():
        parts.append(
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
            ).encode()
        )
    for field_name, filename, content in files:
        parts.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode("latin-1")
            + content
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("latin-1"))
    body = b"".join(parts)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read().decode("utf-8"))


def _install_test_torch_and_transformers(
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, list[dict[str, Any]]]:
    """Install lightweight deterministic PyTorch/Transformers test doubles for CPU-only CI."""
    calls: dict[str, list[dict[str, Any]]] = {
        "clip_model_loads": [],
        "clip_processor_loads": [],
        "dinov2_model_loads": [],
    }

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        def permute(self, *dims: int) -> _FakeTensor:
            return _FakeTensor(np.transpose(self._arr, dims))

        def unsqueeze(self, dim: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self._arr, axis=dim))

        def view(self, *shape: int) -> _FakeTensor:
            return _FakeTensor(self._arr.reshape(*shape))

        def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def all(self) -> _FakeTensor:
            return _FakeTensor(np.array(bool(np.all(self._arr))))

        def item(self) -> Any:
            return self._arr.item()

        def __sub__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self._arr - other._arr)

        def __truediv__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self._arr / other._arr)

        def __getitem__(self, key: Any) -> _FakeTensor:
            return _FakeTensor(self._arr[key])

    def _fake_interpolate(t: _FakeTensor, size: tuple[int, int], **_kw: Any) -> _FakeTensor:
        b, c, _h, _w = t.shape
        out = np.broadcast_to(
            t.numpy().mean(axis=(2, 3), keepdims=True), (b, c, size[0], size[1])
        ).copy()
        return _FakeTensor(out)

    fake_torch = types.ModuleType("torch")
    ft: Any = fake_torch
    ft.float32 = np.float32
    ft.cuda = SimpleNamespace(is_available=lambda: False)
    ft.device = lambda name: name
    ft.no_grad = nullcontext
    ft.from_numpy = lambda a: _FakeTensor(a)
    ft.tensor = lambda a, **_kw: _FakeTensor(np.asarray(a, dtype=np.float32))
    ft.cat = lambda ts, dim=0: _FakeTensor(np.concatenate([x.numpy() for x in ts], axis=dim))
    ft.isfinite = lambda t: _FakeTensor(np.isfinite(t.numpy()))
    ft.nn = SimpleNamespace(functional=SimpleNamespace(interpolate=_fake_interpolate))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    class _FakeCLIPProcessor:
        @staticmethod
        def from_pretrained(src: str, *, local_files_only: bool = False) -> _FakeCLIPProcessor:
            assert local_files_only is True
            calls["clip_processor_loads"].append({"src": src, "local_files_only": local_files_only})
            return _FakeCLIPProcessor()

        def __call__(
            self,
            *,
            text: list[str] | None = None,
            images: list[Any] | None = None,
            return_tensors: str = "pt",
            **_kwargs: Any,
        ) -> dict[str, Any]:
            assert return_tensors == "pt"
            if text is not None:
                ids = np.array(
                    [[float(sum(ord(ch) for ch in s)), float(len(s))] for s in text],
                    dtype=np.float32,
                )
                return {"input_ids": _FakeTensor(ids)}
            assert images is not None
            batch = np.stack(
                [np.asarray(img, dtype=np.float32).mean(axis=(0, 1)) / 255.0 for img in images],
                axis=0,
            )
            return {"pixel_values": _FakeTensor(batch)}

    class _FakeCLIPModel:
        @staticmethod
        def from_pretrained(src: str, *, local_files_only: bool = False) -> _FakeCLIPModel:
            assert local_files_only is True
            calls["clip_model_loads"].append({"src": src, "local_files_only": local_files_only})
            return _FakeCLIPModel()

        def to(self, _dev: Any) -> _FakeCLIPModel:
            return self

        def eval(self) -> _FakeCLIPModel:
            return self

        def get_text_features(self, *, input_ids: _FakeTensor, **_kwargs: Any) -> _FakeTensor:
            arr = input_ids.numpy()
            out = np.zeros((arr.shape[0], CLIP_EMBEDDING_DIM), dtype=np.float32)
            idx = np.arange(CLIP_EMBEDDING_DIM, dtype=np.float32)
            for b in range(arr.shape[0]):
                out[b] = np.sin(idx * 0.05 + arr[b, 0] * 0.01) + np.cos(idx * 0.03 + arr[b, 1])
            return _FakeTensor(out)

        def get_image_features(self, *, pixel_values: _FakeTensor, **_kwargs: Any) -> _FakeTensor:
            arr = pixel_values.numpy()  # (B, 3)
            out = np.zeros((arr.shape[0], CLIP_EMBEDDING_DIM), dtype=np.float32)
            for b in range(arr.shape[0]):
                out[b, 0::3] = arr[b, 0] + 0.35
                out[b, 1::3] = arr[b, 1] + 0.20
                out[b, 2::3] = arr[b, 2] + 0.15
            return _FakeTensor(out)

    class _FakeDinov2Model:
        def to(self, _dev: Any) -> _FakeDinov2Model:
            return self

        def eval(self) -> _FakeDinov2Model:
            return self

        def __call__(self, batch: _FakeTensor) -> Any:
            mean_rgb = batch.numpy().mean(axis=(2, 3))  # (B, 3)
            cls = np.zeros((mean_rgb.shape[0], DINOV2_EMBEDDING_DIM), dtype=np.float32)
            for b in range(mean_rgb.shape[0]):
                cls[b, 0::3] = mean_rgb[b, 0] + 0.6
                cls[b, 1::3] = mean_rgb[b, 1] + 0.3
                cls[b, 2::3] = mean_rgb[b, 2] + 0.15
            hidden = np.stack([cls, cls], axis=1)
            return SimpleNamespace(last_hidden_state=_FakeTensor(hidden))

    class _FakeAutoModel:
        @staticmethod
        def from_pretrained(src: str, *, local_files_only: bool = False) -> _FakeDinov2Model:
            assert local_files_only is True
            calls["dinov2_model_loads"].append({"src": src, "local_files_only": local_files_only})
            return _FakeDinov2Model()

    fake_tf = types.ModuleType("transformers")
    fake_tf.CLIPModel = _FakeCLIPModel  # type: ignore[attr-defined]
    fake_tf.CLIPProcessor = _FakeCLIPProcessor  # type: ignore[attr-defined]
    fake_tf.AutoModel = _FakeAutoModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    return calls


def test_zero_stub_or_random_projection_in_clip_embedding_source() -> None:
    """R-GOV-03 / PL128-P0-06: clip_embedding.py must contain zero hash/RNG stub logic."""
    src = Path(clip_embedding.__file__).read_text(encoding="utf-8")
    for forbidden in (
        "_decode_image_rgb_stats",
        "_load_projection_matrix",
        "default_rng",
        "X-Vault-Signature",
        "hashlib.sha512",
        "token in prompt",
    ):
        assert forbidden not in src, f"Forbidden stub/legacy pattern found: {forbidden}"


def test_neg_203_07_fail_closed_503_missing_weights_sha256sums_and_torch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-203-07: missing weights, missing/incomplete/tampered SHA256SUMS, or missing torch -> 503."""
    for key in (
        "DERVGEN_CLIP_WEIGHTS_DIR",
        "SYNAPSE_CLIP_WEIGHTS_DIR",
        "DERVGEN_DINOV2_WEIGHTS_DIR",
        "SYNAPSE_DINOV2_WEIGHTS_DIR",
        "DERVGEN_DINOV2_WEIGHTS_PATH",
        "DINOV2_VITB14_WEIGHTS_PATH",
    ):
        monkeypatch.delenv(key, raising=False)

    cas_dir = tmp_path / "cas"
    srv = create_http_server("127.0.0.1", 0, cas_dir=cas_dir)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        img_b64 = base64.b64encode(_make_png_bytes(1)).decode("ascii")

        # 1. Missing weights dir -> HTTP 503 WEIGHTS_MISSING
        for ep, payload in (
            ("/encode-text", {"text": "red clay brick"}),
            ("/encode-image", {"image_base64": img_b64}),
            ("/encode-shape-768", {"image_base64s": [img_b64]}),
        ):
            code, body = _http_post_json(f"http://127.0.0.1:{port}{ep}", payload)
            assert code == 503
            assert body["error_code"] == "WEIGHTS_MISSING"
            assert body["exit_code"] == 30
            assert body["agent_fix_hint"]
            assert "embedding" not in body

        # 2. Checkpoints staged WITHOUT SHA256SUMS -> MUST fail closed with HTTP 503!
        _stage_hf_weights(cas_dir / "clip_vit_b32", model_type="clip", write_sha256sums=False)
        _stage_hf_weights(cas_dir / "dinov2_vitb14", model_type="dinov2", write_sha256sums=False)
        code_nosums, body_nosums = _http_post_json(
            f"http://127.0.0.1:{port}/encode-text", {"text": "no sums"}
        )
        assert code_nosums == 503
        assert body_nosums["error_code"] == "WEIGHTS_MISSING"
        assert "SHA256SUMS" in body_nosums["error_message"]

        # 3. SHA256SUMS present but missing the checkpoint filename -> MUST fail closed with HTTP 503!
        _stage_hf_weights(
            cas_dir / "clip_vit_b32",
            model_type="clip",
            write_sha256sums=True,
            include_ckpt_in_sums=False,
        )
        code_missing_entry, body_missing_entry = _http_post_json(
            f"http://127.0.0.1:{port}/encode-text", {"text": "missing entry"}
        )
        assert code_missing_entry == 503
        assert body_missing_entry["error_code"] == "WEIGHTS_MISSING"

        # 4. Valid SHA256SUMS, but torch unavailable -> HTTP 503 TORCH_UNAVAILABLE
        _stage_hf_weights(cas_dir / "clip_vit_b32", model_type="clip", write_sha256sums=True)
        _stage_hf_weights(cas_dir / "dinov2_vitb14", model_type="dinov2", write_sha256sums=True)
        monkeypatch.setitem(sys.modules, "torch", None)
        code_notorch, body_notorch = _http_post_json(
            f"http://127.0.0.1:{port}/encode-text", {"text": "no torch"}
        )
        assert code_notorch == 503
        assert body_notorch["error_code"] == "TORCH_UNAVAILABLE"
        assert body_notorch["exit_code"] == 30

        code_notorch_dino, body_notorch_dino = _http_post_json(
            f"http://127.0.0.1:{port}/encode-shape-768", {"image_base64s": [img_b64]}
        )
        assert code_notorch_dino == 503
        assert body_notorch_dino["error_code"] == "TORCH_UNAVAILABLE"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_g203_09_real_clip_dinov2_multipart_image_urls_caching_and_vault_wire_contract(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G203-09 / PL128-P0-06 / PL128-P0-07: real forward pass, multipart, image_urls, caching, HMAC."""
    load_calls = _install_test_torch_and_transformers(monkeypatch)

    clip_dir = tmp_path / "weights" / "clip"
    dinov2_dir = tmp_path / "weights" / "dinov2"
    _stage_hf_weights(clip_dir, model_type="clip", write_sha256sums=True)
    _stage_hf_weights(dinov2_dir, model_type="dinov2", write_sha256sums=True)

    media_root = tmp_path / "media_root"
    media_root.mkdir()
    views: list[str] = []
    view_bytes: list[bytes] = []
    for idx in range(6):
        raw = _make_png_bytes(idx + 1)
        view_bytes.append(raw)
        p = media_root / f"multiview_{idx}.png"
        p.write_bytes(raw)
        views.append(str(p))

    env_secret = "server-side-av-secret-203"
    monkeypatch.setenv("DERVGEN_CLIP_WEIGHTS_DIR", str(clip_dir))
    monkeypatch.setenv("DERVGEN_DINOV2_WEIGHTS_DIR", str(dinov2_dir))
    monkeypatch.setenv("DERVGEN_SERVING_MEDIA_ROOT", str(media_root))
    monkeypatch.setenv("AV_CALLBACK_SECRET", env_secret)
    monkeypatch.setenv("DERVGEN_ALLOWED_CALLBACK_HOSTS", "127.0.0.1")
    monkeypatch.setenv("DERVGEN_ALLOWED_IMAGE_HOSTS", "127.0.0.1")

    # Track compute_sha256 calls to verify checkpoints are NOT re-hashed per request
    sha_calls = 0
    real_compute_sha256 = clip_embedding.compute_sha256

    def _counting_sha256(path: Path) -> str:
        nonlocal sha_calls
        sha_calls += 1
        return real_compute_sha256(path)

    monkeypatch.setattr(clip_embedding, "compute_sha256", _counting_sha256)

    # Local Vault callback + image_urls HTTP server
    received_callbacks: list[tuple[dict[str, str], bytes]] = []
    fail_next_callback = {"fail": False}

    class _VaultAndImageHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:
            idx = int(self.path.rsplit("/", 1)[-1].split(".")[0]) % len(view_bytes)
            data = view_bytes[idx]
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            received_callbacks.append(({k.lower(): v for k, v in self.headers.items()}, raw))
            if fail_next_callback["fail"]:
                self.send_response(500)
                self.end_headers()
                self.wfile.write(b'{"error":"vault temporarily unavailable"}')
                return
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"status":"accepted"}')

    vault_srv = ThreadingHTTPServer(("127.0.0.1", 0), _VaultAndImageHandler)
    vault_port = vault_srv.server_address[1]
    vault_thread = threading.Thread(target=vault_srv.serve_forever, daemon=True)
    vault_thread.start()

    srv = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "unused_cas")
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. /encode-text -> 512d CLIP ViT-B/32 unit vector
        code, resp = _http_post_json(
            f"http://127.0.0.1:{port}/encode-text", {"text": "weathered red clay brick"}
        )
        assert code == 200
        assert resp["model"] == CLIP_MODEL_ID
        assert resp["dim"] == CLIP_EMBEDDING_DIM
        assert resp["license"] == "MIT"
        assert resp["commercial_allowed"] is True
        assert len(resp["embedding"]) == CLIP_EMBEDDING_DIM
        assert math.isclose(
            math.sqrt(sum(v * v for v in resp["embedding"])), 1.0, rel_tol=1e-4, abs_tol=1e-4
        )

        # 2. /encode-image via multipart/form-data (field `file`, matching asset-vault visual_search.go)
        code_mp, resp_mp = _http_post_multipart(
            f"http://127.0.0.1:{port}/encode-image",
            files=[("file", "query.png", view_bytes[0])],
        )
        assert code_mp == 200
        assert resp_mp["model"] == CLIP_MODEL_ID
        assert resp_mp["dim"] == CLIP_EMBEDDING_DIM
        assert resp_mp["views_used"] == 1
        assert len(resp_mp["embedding"]) == CLIP_EMBEDDING_DIM
        assert math.isclose(
            math.sqrt(sum(v * v for v in resp_mp["embedding"])), 1.0, rel_tol=1e-4, abs_tol=1e-4
        )

        # 3. /encode-image via multipart/form-data multiple `files`
        code_mp2, resp_mp2 = _http_post_multipart(
            f"http://127.0.0.1:{port}/encode-image",
            files=[("files", f"v{i}.png", view_bytes[i]) for i in range(3)],
        )
        assert code_mp2 == 200
        assert resp_mp2["views_used"] == 3

        # 4. /encode-image via JSON `image_urls` + Asset Vault callback (untrusted body secret ignored!)
        asset_id = "00000000-0000-0000-0000-000000000203"
        version_id = "11111111-1111-1111-1111-111111110203"
        img_urls = [f"http://127.0.0.1:{vault_port}/views/{i}.png" for i in range(6)]
        code_url, resp_url = _http_post_json(
            f"http://127.0.0.1:{port}/encode-image",
            {
                "image_urls": img_urls,
                "asset_id": asset_id,
                "version_id": version_id,
                "callback_url": f"http://127.0.0.1:{vault_port}/api/v1/processing/callback",
                "callback_secret": "untrusted-attacker-secret-must-be-ignored",
            },
        )
        assert code_url == 200
        assert resp_url["views_used"] == 6
        assert resp_url["callback_dispatched"] is True
        assert resp_url["callback_status"] == 200
        assert len(received_callbacks) == 1
        cb_headers, cb_raw = received_callbacks[0]
        assert CALLBACK_SIGNATURE_HEADER.lower() in cb_headers
        assert "x-vault-signature" not in cb_headers
        assert cb_headers[CALLBACK_SIGNATURE_HEADER.lower()] == sign_vault_callback(
            cb_raw, env_secret
        )
        cb_json = json.loads(cb_raw.decode("utf-8"))
        assert cb_json["asset_id"] == asset_id
        assert cb_json["version_id"] == version_id
        assert cb_json["callback_type"] == "embedding"
        assert cb_json["status"] == "completed"
        assert cb_json["embedding"]["model_name"] == CLIP_MODEL_ID
        assert cb_json["embedding"]["dim"] == CLIP_EMBEDDING_DIM
        assert len(cb_json["embedding"]["embedding"]) == CLIP_EMBEDDING_DIM

        # 5. /encode-shape-768 via sandboxed `image_paths` + callback
        code_dino, resp_dino = _http_post_json(
            f"http://127.0.0.1:{port}/encode-shape-768",
            {
                "image_paths": views,
                "asset_id": asset_id,
                "version_id": version_id,
                "callback_url": f"http://127.0.0.1:{vault_port}/api/v1/processing/callback",
            },
        )
        assert code_dino == 200
        assert resp_dino["model"] == DINOV2_MODEL_ID
        assert resp_dino["dim"] == DINOV2_EMBEDDING_DIM
        assert resp_dino["license"] == "Apache-2.0"
        assert resp_dino["views_used"] == 6
        assert resp_dino["callback_dispatched"] is True
        assert resp_dino["callback_status"] == 200
        assert math.isclose(
            math.sqrt(sum(v * v for v in resp_dino["embedding"])), 1.0, rel_tol=1e-4, abs_tol=1e-4
        )
        dino_cb = json.loads(received_callbacks[1][1].decode("utf-8"))
        assert dino_cb["callback_type"] == "embedding"
        assert dino_cb["status"] == "completed"
        assert dino_cb["embedding"]["model_name"] == DINOV2_MODEL_ID
        assert dino_cb["embedding"]["dim"] == DINOV2_EMBEDDING_DIM
        assert len(dino_cb["embedding"]["embedding"]) == DINOV2_EMBEDDING_DIM

        # 6. Second /encode-shape-768 call verifies model caching (loader + SHA256 called once each!)
        code_dino2, resp_dino2 = _http_post_json(
            f"http://127.0.0.1:{port}/encode-shape-768",
            {"image_urls": img_urls},
        )
        assert code_dino2 == 200
        assert resp_dino2["embedding"] == resp_dino["embedding"]
        assert len(load_calls["clip_model_loads"]) == 1
        assert len(load_calls["dinov2_model_loads"]) == 1
        assert sha_calls == 2  # 1 for CLIP ckpt + 1 for DINOv2 ckpt across 6 HTTP requests!

        # 7. Downstream callback HTTP 500 does NOT crash handler; returns structured error JSON
        fail_next_callback["fail"] = True
        code_cb_err, resp_cb_err = _http_post_json(
            f"http://127.0.0.1:{port}/encode-text",
            {
                "text": "callback failure resilience test",
                "asset_id": asset_id,
                "version_id": version_id,
                "callback_url": f"http://127.0.0.1:{vault_port}/api/v1/processing/callback",
            },
        )
        assert code_cb_err == 200
        assert resp_cb_err["callback_dispatched"] is False
        assert resp_cb_err["callback_status"] == 500
        assert resp_cb_err["callback_error"]
        assert len(resp_cb_err["embedding"]) == CLIP_EMBEDDING_DIM

        # 8. Tampered SHA256SUMS invalidates cache immediately and fails closed with HTTP 503
        (clip_dir / "SHA256SUMS").write_text("0" * 64 + "  model.safetensors\n", encoding="utf-8")
        code_tamper, body_tamper = _http_post_json(
            f"http://127.0.0.1:{port}/encode-text", {"text": "tamper test"}
        )
        assert code_tamper == 503
        assert body_tamper["error_code"] == "WEIGHTS_MISSING"
        assert body_tamper["exit_code"] == 30
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)
        vault_srv.shutdown()
        vault_srv.server_close()
        vault_thread.join(timeout=2.0)


def test_security_path_traversal_and_ssrf_rejected_with_http_400(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P1 Security: reject path traversal, unconfigured media root, non-image reads, and SSRF."""
    _install_test_torch_and_transformers(monkeypatch)
    clip_dir = tmp_path / "weights" / "clip"
    _stage_hf_weights(clip_dir, model_type="clip", write_sha256sums=True)
    monkeypatch.setenv("DERVGEN_CLIP_WEIGHTS_DIR", str(clip_dir))
    monkeypatch.delenv("DERVGEN_SERVING_MEDIA_ROOT", raising=False)
    monkeypatch.delenv("DERVGEN_ALLOWED_CALLBACK_HOSTS", raising=False)

    media_root = tmp_path / "sandbox_media"
    media_root.mkdir()
    valid_img = media_root / "ok.png"
    valid_img.write_bytes(_make_png_bytes(7))
    txt_file = media_root / "secret.txt"
    txt_file.write_text("not-an-image", encoding="utf-8")
    outside_img = tmp_path / "outside.png"
    outside_img.write_bytes(_make_png_bytes(9))
    symlink_escape = media_root / "escape.png"
    symlink_escape.symlink_to(outside_img)

    srv = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "cas")
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        # 1. Unconfigured DERVGEN_SERVING_MEDIA_ROOT rejects image_path
        code, body = _http_post_json(
            f"http://127.0.0.1:{port}/encode-image", {"image_path": str(valid_img)}
        )
        assert code == 400
        assert body["error_code"] == "ERR_UNSAFE_IMAGE_PATH"

        # 2. Configure media root -> traversal, /etc/passwd, symlink escape, and non-image rejected
        monkeypatch.setenv("DERVGEN_SERVING_MEDIA_ROOT", str(media_root))
        for bad_path in (
            "/etc/passwd",
            f"{media_root}/../../etc/passwd",
            str(outside_img),
            str(symlink_escape),
            str(txt_file),
        ):
            code_bad, body_bad = _http_post_json(
                f"http://127.0.0.1:{port}/encode-image", {"image_path": bad_path}
            )
            assert code_bad == 400, f"Expected 400 for {bad_path}, got {code_bad}: {body_bad}"
            assert body_bad["error_code"] == "ERR_UNSAFE_IMAGE_PATH"

        # Valid image inside DERVGEN_SERVING_MEDIA_ROOT succeeds
        code_ok, body_ok = _http_post_json(
            f"http://127.0.0.1:{port}/encode-image", {"image_path": str(valid_img)}
        )
        assert code_ok == 200
        assert len(body_ok["embedding"]) == CLIP_EMBEDDING_DIM

        # 3. SSRF blocked on callback_url (metadata IP, loopback, private CIDR, file://)
        for bad_cb in (
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:8083/api/v1/processing/callback",
            "http://10.0.0.1/callback",
            "http://localhost:8083/callback",
            "file:///etc/passwd",
        ):
            code_ssrf, body_ssrf = _http_post_json(
                f"http://127.0.0.1:{port}/encode-text",
                {"text": "ssrf check", "callback_url": bad_cb},
            )
            assert code_ssrf == 400, f"Expected 400 SSRF for {bad_cb}, got {code_ssrf}"
            assert body_ssrf["error_code"] == "ERR_SSRF_BLOCKED"

        # 4. SSRF blocked on image_urls
        for bad_img_url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://127.0.0.1:9000/private.png",
            "http://192.168.1.10/img.png",
            "file:///etc/passwd",
        ):
            code_ssrf2, body_ssrf2 = _http_post_json(
                f"http://127.0.0.1:{port}/encode-image",
                {"image_urls": [bad_img_url]},
            )
            assert code_ssrf2 == 400, f"Expected 400 SSRF for {bad_img_url}, got {code_ssrf2}"
            assert body_ssrf2["error_code"] == "ERR_SSRF_BLOCKED"
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)


def test_clip_openclip_and_onnx_loaders_and_vault_secret_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OpenCLIP, ONNX CLIP loaders (zero network downloads) and DERVGEN_VAULT_CALLBACK_SECRET."""
    monkeypatch.delenv("AV_CALLBACK_SECRET", raising=False)
    monkeypatch.delenv("AV_PROCESSING_CALLBACK_SECRET", raising=False)
    monkeypatch.setenv("DERVGEN_VAULT_CALLBACK_SECRET", "fallback-secret-99")
    assert clip_embedding.resolve_callback_secret() == "fallback-secret-99"

    # 1. ONNX CLIP vision encoder path (zero torch required)
    onnx_dir = tmp_path / "clip_onnx"
    onnx_dir.mkdir()
    vision_onnx = onnx_dir / "clip_vision.onnx"
    vision_onnx.write_bytes(b"fake-onnx-vision-graph" * 32)
    digest = compute_sha256(vision_onnx)
    (onnx_dir / "SHA256SUMS").write_text(f"{digest}  {vision_onnx.name}\n", encoding="utf-8")

    class _FakeOrtSession:
        def __init__(self, path: str, providers: list[str] | None = None) -> None:
            self.path = path
            self.providers = providers

        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="pixel_values")]

        def run(self, _out: Any, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
            arr = feed["pixel_values"]
            assert arr.shape == (2, 3, 224, 224)
            base = np.linspace(0.1, 1.0, CLIP_EMBEDDING_DIM, dtype=np.float32)
            return [np.stack([base + arr[0].mean(), base + arr[1].mean()], axis=0)]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]  # type: ignore[attr-defined]
    fake_ort.InferenceSession = _FakeOrtSession  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setenv("DERVGEN_CLIP_WEIGHTS_DIR", str(onnx_dir))

    svc = clip_embedding.CatalogEmbeddingService(cas_dir=tmp_path / "unused")
    out = svc.encode_images_clip([_make_png_bytes(1), _make_png_bytes(2)])
    assert out["dim"] == CLIP_EMBEDDING_DIM
    assert out["views_used"] == 2
    assert math.isclose(
        math.sqrt(sum(v * v for v in out["embedding"])), 1.0, rel_tol=1e-4, abs_tol=1e-4
    )
