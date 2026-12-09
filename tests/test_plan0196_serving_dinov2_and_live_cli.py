"""PLAN-0196 PR-196-10 (GAP-196-10 / G196-08 / NEG-196-08) unit & negative-mutation tests.

Covers:
1. Real ``dervgen_serving`` adapters for ``wan4_open``, ``vdm_upscaler_8k``, ``delight_open``,
   ``wham_comm``, ``diffusion_renderer``, and ``gvhmr_motion`` with strict CAS SHA-256
   verification and fail-closed ExitCode 30 when weights are missing/corrupt.
2. Commercial licensing firewall rejecting ``diffusion_renderer`` & ``gvhmr_motion`` unless
   ``allow_non_commercial=True`` / ``--no-commercial-only`` is explicitly provided.
3. NEG-196-08: ``donor_probe_router.py`` ``dinov2_torch`` real ViT-B/14 backbone loading and
   fail-closed ``MissingWeightsError`` (ExitCode 30) when weights are missing (zero pixel
   subsampling fallback).
4. Live ``synapse video-to-asset run`` full Stage 1->4 HTTP orchestration across local test
   servers for ``foundary``, ``asset-vault``, ``forgekit-gateway``, and ``render-farm``, plus
   fail-closed ExitCode 30 on unreachable endpoints and ExitCode 40 on real Stage 2 timeout.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import get_adapter
from dervgen_serving.cas import compute_sha256
from dervgen_serving.schemas import SERVING_SERVICES, decode_ndarray, encode_ndarray
from dervgen_serving.server import ServingEngine, create_http_server
from dervgen_serving.studio_adapters import (
    RFC0116_ADAPTER_CLASSES,
    CommercialLicenseViolationError,
    ModelWeightsInvalidError,
    Real3DRuntimeUnavailableError,
)
from synapse.cli import main_synapse
from synapse.errors import ExitCode
from synapse.orchestration.provider_router import ProviderRouter
from synapse.recon.donor_probe_router import (
    EMBEDDING_DIM,
    MissingWeightsError,
    _build_dinov2_vitb14_backbone,
    extract_8view_clay_probe,
)


def _write_npz_weights(
    cas_dir: Path,
    service_name: str,
    keys: tuple[str, ...],
    *,
    write_sha256sums: bool = False,
) -> tuple[Path, str]:
    svc_dir = cas_dir / service_name
    svc_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(196)
    payload: dict[str, Any] = {k: rng.standard_normal((16, 16)).astype(np.float32) for k in keys}
    ckpt = svc_dir / "weights.npz"
    np.savez(ckpt, **payload)
    digest = compute_sha256(ckpt)
    if write_sha256sums:
        (svc_dir / "SHA256SUMS").write_text(f"{digest}  {ckpt.name}\n", encoding="utf-8")
    return ckpt, digest


def _reserve_closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _RecordingHTTPServer:
    """Lightweight local HTTP server recording requests for live CLI orchestration tests."""

    def __init__(self, handler_fn: Any) -> None:
        self.requests: list[dict[str, Any]] = []
        recorded = self.requests

        class _Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b""
                body = json.loads(raw.decode("utf-8")) if raw else None
                recorded.append({"method": method, "path": self.path, "body": body})
                status, resp = handler_fn(method, self.path, body)
                out = json.dumps(resp).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}"

    def __enter__(self) -> _RecordingHTTPServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 1. Real dervgen_serving adapters & CAS SHA-256 verification
# ---------------------------------------------------------------------------


def test_rfc0116_adapters_registered_and_fail_closed_when_weights_missing(
    tmp_path: Path,
) -> None:
    """All RFC 0116 adapters exist and fail closed with ExitCode 30 when CAS weights are missing."""
    expected = {
        "wan4_open",
        "vdm_upscaler_8k",
        "diffusion_renderer",
        "gvhmr_motion",
        "delight_open",
        "wham_comm",
    }
    assert expected.issubset(set(SERVING_SERVICES))
    assert expected.issubset(set(RFC0116_ADAPTER_CLASSES.keys()))

    for svc in ("wan4_open", "vdm_upscaler_8k", "delight_open", "wham_comm"):
        # Even with allow_mock=True, Studio/RFC 0116 adapters MUST NOT return silent dummy outputs.
        adp = get_adapter(svc, cas_dir=tmp_path / "empty_cas", allow_mock=True)
        assert adp.weights_ready() is False
        with pytest.raises(ModelWeightsInvalidError) as exc:
            adp.infer({}, {})
        assert exc.value.exit_code == 30
        assert exc.value.error_code == "ERR_MODEL_WEIGHTS_INVALID"


def test_wan4_and_vdm_upscaler_real_cas_weights_and_sha256_integrity(tmp_path: Path) -> None:
    """wan4_open and vdm_upscaler_8k fail closed under strict_real_3d=True and verify CAS SHA-256 in explicit mock mode."""
    cas_dir = tmp_path / "cas"

    # wan4_open
    wan_adp = get_adapter("wan4_open", cas_dir=cas_dir, allow_mock=False)
    wan_ckpt, wan_sha = _write_npz_weights(
        cas_dir,
        "wan4_open",
        tuple(wan_adp.required_state_dict_keys),  # type: ignore[attr-defined]
        write_sha256sums=True,
    )
    assert wan_adp.weights_ready() is True

    # NEG-M88-04: default strict_real_3d=True MUST fail closed (HTTP 503) without real runtime/worker
    with pytest.raises(Real3DRuntimeUnavailableError) as exc_strict_wan:
        wan_adp.infer(
            {"prompt": "hero_bust_turnaround"},
            {"num_views": 8, "height": 16, "width": 16, "expected_sha256": wan_sha},
        )
    assert exc_strict_wan.value.http_status == 503
    assert exc_strict_wan.value.exit_code == 30

    # Explicit server-side strict_real_3d=False exercises CAS SHA-256 verification and emits is_mock=True outputs
    wan_adp_nonstrict = get_adapter(
        "wan4_open", cas_dir=cas_dir, allow_mock=False, strict_real_3d=False
    )
    out_wan = wan_adp_nonstrict.infer(
        {"prompt": "hero_bust_turnaround"},
        {
            "num_views": 8,
            "height": 16,
            "width": 16,
            "expected_sha256": wan_sha,
        },
    )
    frames = decode_ndarray(out_wan["multiview_video_frames"])
    cams = decode_ndarray(out_wan["camera_trajectory"])
    assert frames.shape == (8, 16, 16, 3)
    assert cams.shape == (8, 4, 4)
    assert out_wan["weights_sha256"] == wan_sha
    assert out_wan["commercial_allowed"] is True
    assert out_wan["is_mock"] is True

    # Corrupted SHA-256 -> fail closed ExitCode 30
    with pytest.raises(ModelWeightsInvalidError) as exc_bad_sha:
        wan_adp_nonstrict.infer({"prompt": "x"}, {"expected_sha256": "0" * 64})
    assert exc_bad_sha.value.exit_code == 30
    assert "SHA-256 mismatch" in str(exc_bad_sha.value)

    # Tampering file while SHA256SUMS holds original digest -> fail closed ExitCode 30
    wan_ckpt.write_bytes(b"corrupted-bytes")
    with pytest.raises(ModelWeightsInvalidError) as exc_tamper:
        wan_adp_nonstrict.infer({"prompt": "x"}, {})
    assert exc_tamper.value.exit_code == 30

    # vdm_upscaler_8k (verifies strict_real_3d fail-closed + signed displacement outside [0, 1] preserved)
    vdm_adp = get_adapter("vdm_upscaler_8k", cas_dir=cas_dir, allow_mock=False)
    _, vdm_sha = _write_npz_weights(
        cas_dir,
        "vdm_upscaler_8k",
        tuple(vdm_adp.required_state_dict_keys),  # type: ignore[attr-defined]
        write_sha256sums=True,
    )
    signed_disp = np.linspace(-2.0, 2.0, 16 * 16, dtype=np.float32).reshape(16, 16, 1)
    with pytest.raises(Real3DRuntimeUnavailableError) as exc_strict_vdm:
        vdm_adp.infer({"displacement_map": signed_disp}, {"scale_factor": 2})
    assert exc_strict_vdm.value.http_status == 503

    vdm_adp_nonstrict = get_adapter(
        "vdm_upscaler_8k", cas_dir=cas_dir, allow_mock=False, strict_real_3d=False
    )
    out_vdm = vdm_adp_nonstrict.infer(
        {"displacement_map": signed_disp},
        {"scale_factor": 2},
    )
    vdm_arr = decode_ndarray(out_vdm["vdm_8k_exr"])
    disp_arr = decode_ndarray(out_vdm["displacement_8k_exr"])
    assert vdm_arr.shape == (32, 32, 3)
    assert disp_arr.shape == (32, 32, 1)
    assert float(disp_arr.min()) < 0.0 and float(disp_arr.max()) > 1.0
    assert out_vdm["weights_sha256"] == vdm_sha
    assert out_vdm["commercial_allowed"] is True
    assert out_vdm["is_mock"] is True


# ---------------------------------------------------------------------------
# 2. Commercial licensing firewall & commercial-safe alternatives
# ---------------------------------------------------------------------------


def test_commercial_licensing_firewall_blocks_nc_models_unless_explicitly_allowed(
    tmp_path: Path,
) -> None:
    """diffusion_renderer and gvhmr_motion are blocked unless allow_non_commercial=True."""
    cas_dir = tmp_path / "cas"
    sample_frames = encode_ndarray(np.full((3, 16, 16, 3), 128, dtype=np.uint8))

    for nc_svc in ("diffusion_renderer", "gvhmr_motion"):
        adp = get_adapter(nc_svc, cas_dir=cas_dir, allow_mock=False)
        _write_npz_weights(
            cas_dir,
            nc_svc,
            tuple(adp.required_state_dict_keys),  # type: ignore[attr-defined]
            write_sha256sums=True,
        )

        # Default call MUST fail closed with CommercialLicenseViolationError (ExitCode 10)
        with pytest.raises(CommercialLicenseViolationError) as exc_nc:
            adp.infer({}, {})
        assert exc_nc.value.exit_code == ExitCode.CONTRACT_ERROR
        assert exc_nc.value.error_code == "ERR_COMMERCIAL_LICENSE_VIOLATION"
        assert exc_nc.value.details.get("commercial_allowed") is False

        # Even with allow_non_commercial=True, default strict_real_3d=True MUST fail closed (503)
        with pytest.raises(Real3DRuntimeUnavailableError) as exc_strict:
            adp.infer({"frames": sample_frames}, {"allow_non_commercial": True})
        assert exc_strict.value.http_status == 503

        # Explicit server-side strict_real_3d=False + allow_non_commercial=True succeeds with valid inputs
        adp_nonstrict = get_adapter(nc_svc, cas_dir=cas_dir, allow_mock=False, strict_real_3d=False)
        out_ok = adp_nonstrict.infer(
            {"frames": sample_frames},
            {"allow_non_commercial": True},
        )
        assert out_ok["commercial_allowed"] is False
        assert out_ok["weights_loaded"] is True
        assert out_ok["is_mock"] is True

    # ServingEngine HTTP firewall check (commercial_only=True is non-overridable by client params)
    engine = ServingEngine(cas_dir=cas_dir, allow_mock=False, commercial_only=True)
    try:
        for nc_svc in ("diffusion_renderer", "gvhmr_motion", "hunyuan3d"):
            for req_params in ({}, {"allow_non_commercial": True, "commercial_only": False}):
                code, resp = engine.infer(nc_svc, {"inputs": {}, "params": req_params})
                assert code == 403
                assert resp["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
                assert resp["commercial_allowed"] is False
                assert resp["agent_fix_hint"]
    finally:
        engine.close()

    # Research-mode ServingEngine (commercial_only=False) enforces server-authoritative strict_real_3d
    engine_research = ServingEngine(cas_dir=cas_dir, allow_mock=False, commercial_only=False)
    try:
        # Under default strict_real_3d=True, allow_non_commercial=True without real runtime -> 503
        code_503, resp_503 = engine_research.infer(
            "diffusion_renderer",
            {"inputs": {"frames": sample_frames}, "params": {"allow_non_commercial": True}},
        )
        assert code_503 == 503
        assert resp_503["error_code"] == "ERR_REAL_3D_RUNTIME_UNAVAILABLE"
    finally:
        engine_research.close()

    # Explicit server-side non-strict research engine validates inputs and returns is_mock=True
    engine_nonstrict = ServingEngine(
        cas_dir=cas_dir, allow_mock=False, strict_real_3d=False, commercial_only=False
    )
    try:
        # Empty inputs even with strict_real_3d=False -> HTTP 400
        code_400, _ = engine_nonstrict.infer(
            "diffusion_renderer",
            {
                "inputs": {},
                "params": {"allow_non_commercial": True},
            },
        )
        assert code_400 == 400

        # Explicit server-side strict_real_3d=False + per-request allow_non_commercial=True -> 200
        code_ok, resp_ok = engine_nonstrict.infer(
            "diffusion_renderer",
            {
                "inputs": {"frames": sample_frames},
                "params": {"allow_non_commercial": True},
            },
        )
        assert code_ok == 200
        assert resp_ok["outputs"]["commercial_allowed"] is False
        assert resp_ok["outputs"]["is_mock"] is True
    finally:
        engine_nonstrict.close()

    # Commercial-safe alternatives (delight_open, wham_comm) pass in commercial_only=True mode
    router = ProviderRouter()
    decisions, commercial_ok = router.plan_pipeline(
        ["gemini-4-hydrogen", "wan4_open", "delight_open", "wham_comm", "vdm_upscaler_8k"],
        commercial_only=True,
    )
    assert commercial_ok is True
    assert all(d.commercial_allowed for d in decisions)

    for comm_svc in ("delight_open", "wham_comm"):
        adp = get_adapter(comm_svc, cas_dir=cas_dir, allow_mock=False)
        _write_npz_weights(
            cas_dir,
            comm_svc,
            tuple(adp.required_state_dict_keys),  # type: ignore[attr-defined]
        )
        # Default strict_real_3d=True MUST fail closed (503)
        with pytest.raises(Real3DRuntimeUnavailableError):
            adp.infer({"frames": sample_frames}, {"commercial_only": True})

        adp_comm_nonstrict = get_adapter(
            comm_svc, cas_dir=cas_dir, allow_mock=False, strict_real_3d=False
        )
        res = adp_comm_nonstrict.infer(
            {"frames": sample_frames},
            {"commercial_only": True},
        )
        assert res["commercial_allowed"] is True
        assert res["weights_loaded"] is True
        assert res["is_mock"] is True
        assert res["replaces_non_commercial"] in ("diffusion_renderer", "gvhmr_motion")


# ---------------------------------------------------------------------------
# 3. NEG-196-08: dinov2_torch fail-closed MissingWeightsError (ExitCode 30)
# ---------------------------------------------------------------------------


def test_neg196_08_dinov2_torch_fails_closed_without_weights_and_never_pixel_subsamples(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-196-08: missing DINOv2 ViT-B/14 weights MUST raise ExitCode 30, never pixel-subsample."""
    src_text = Path("python/synapse/recon/donor_probe_router.py").read_text(encoding="utf-8")
    # Static mutation guard: pixel-subsampling fallback MUST be completely gone
    assert "tensor[::step]" not in src_text
    # AST guard: zero top-level torch/transformers imports
    tree = ast.parse(src_text)
    for node in tree.body:
        if isinstance(node, ast.Import):
            assert all(a.name.split(".")[0] not in {"torch", "transformers"} for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in {"torch", "transformers"}

    monkeypatch.delenv("DERVGEN_DINOV2_WEIGHTS_PATH", raising=False)
    monkeypatch.delenv("DINOV2_VITB14_WEIGHTS_PATH", raising=False)
    monkeypatch.setenv("FOUNDRY_CAS_DIR", str(tmp_path / "empty_cas"))

    views = [np.full((32, 32, 3), fill_value=0.1 * (i + 1), dtype=np.float32) for i in range(8)]

    # Missing CAS weights -> MUST raise MissingWeightsError (ExitCode 30)
    with pytest.raises(MissingWeightsError) as exc_missing:
        extract_8view_clay_probe(views, backend="dinov2_torch", cas_dir=tmp_path / "empty_cas")
    assert exc_missing.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
    assert int(exc_missing.value.exit_code) == 30

    # Non-existent explicit weights_path -> MUST raise MissingWeightsError (ExitCode 30)
    with pytest.raises(MissingWeightsError) as exc_path:
        extract_8view_clay_probe(
            views, backend="dinov2_torch", weights_path=tmp_path / "missing_vitb14.pt"
        )
    assert int(exc_path.value.exit_code) == 30

    # CLI probe with --probe-backend dinov2_torch and no weights -> ExitCode 30
    rc30 = main_synapse(["video-to-asset", "probe", "--probe-backend", "dinov2_torch", "--json"])
    assert rc30 == int(ExitCode.BACKEND_UNAVAILABLE)
    payload30 = json.loads(capsys.readouterr().out)
    assert payload30["exit_code"] == 30
    assert payload30["agent_fix_hint"]

    # Explicit non-ViT offline test backend works cleanly under 'deterministic_hash'
    vec_hash = extract_8view_clay_probe(views, backend="deterministic_hash")
    assert vec_hash.shape == (EMBEDDING_DIM,)
    assert abs(float(np.linalg.norm(vec_hash)) - 1.0) < 1e-4


def test_neg196_08_dinov2_torch_with_torch_module_missing_weights_vs_vit_forward(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify dinov2_torch weight-check & CLS extraction even on CPU CI boxes without torch."""
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        @property
        def shape(self) -> tuple[int, ...]:
            return tuple(int(d) for d in self._arr.shape)

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        def unsqueeze(self, axis: int) -> _FakeTensor:
            return _FakeTensor(np.expand_dims(self._arr, axis=axis))

        def view(self, *shape: int) -> _FakeTensor:
            return _FakeTensor(self._arr.reshape(*shape))

        def to(self, *_args: Any, **_kwargs: Any) -> _FakeTensor:
            return self

        def float(self) -> _FakeTensor:
            return self

        def detach(self) -> _FakeTensor:
            return self

        def cpu(self) -> _FakeTensor:
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def mean(self, dim: int = 0) -> _FakeTensor:
            return _FakeTensor(self._arr.mean(axis=dim))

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

    def _interpolate(t: _FakeTensor, size: tuple[int, int], **_kw: Any) -> _FakeTensor:
        _b, _c, h, w = t.shape
        ys = np.linspace(0, h - 1, size[0]).astype(np.int64)
        xs = np.linspace(0, w - 1, size[1]).astype(np.int64)
        return _FakeTensor(t._arr[:, :, ys, :][:, :, :, xs])

    fake_torch = SimpleNamespace(
        float32="float32",
        from_numpy=lambda a: _FakeTensor(a),
        tensor=lambda a, dtype=None: _FakeTensor(np.asarray(a, dtype=np.float32)),
        cat=lambda seq, dim=0: _FakeTensor(np.concatenate([x._arr for x in seq], axis=dim)),
        isfinite=lambda t: _FakeTensor(np.isfinite(t._arr)),
        device=lambda name: name,
        inference_mode=lambda: nullcontext(),
        cuda=SimpleNamespace(is_available=lambda: False),
        nn=SimpleNamespace(functional=SimpleNamespace(interpolate=_interpolate)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.delenv("DERVGEN_DINOV2_WEIGHTS_PATH", raising=False)
    monkeypatch.delenv("DINOV2_VITB14_WEIGHTS_PATH", raising=False)
    monkeypatch.setenv("FOUNDRY_CAS_DIR", str(tmp_path / "empty_cas"))

    rng = np.random.default_rng(196)
    views = [rng.random((32, 32, 3), dtype=np.float32) for _ in range(8)]

    # Even with torch installed, missing ViT-B/14 weights MUST fail closed with ExitCode 30!
    with pytest.raises(MissingWeightsError) as exc_no_w:
        extract_8view_clay_probe(views, backend="dinov2_torch", cas_dir=tmp_path / "empty_cas")
    assert int(exc_no_w.value.exit_code) == 30
    assert "pixel-subsampling" in str(exc_no_w.value)

    # With a real ViT-B/14 model returning (8, 257, 768) last_hidden_state, CLS token is mean-pooled
    cls_expected = np.linspace(1.0, 2.0, EMBEDDING_DIM, dtype=np.float32)

    class _FakeViTB14:
        def __call__(self, pixel_values: _FakeTensor) -> Any:
            assert pixel_values.shape == (8, 3, 224, 224)
            hidden = np.zeros((8, 257, EMBEDDING_DIM), dtype=np.float32)
            hidden[:, 0, :] = cls_expected[None, :]
            return SimpleNamespace(last_hidden_state=_FakeTensor(hidden))

    vec = extract_8view_clay_probe(views, backend="dinov2_torch", model=_FakeViTB14())
    assert vec.shape == (EMBEDDING_DIM,)
    expected_norm = cls_expected / float(np.linalg.norm(cls_expected))
    assert np.allclose(vec, expected_norm, atol=1e-5)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="PyTorch not installed in this environment",
)
def test_dinov2_torch_loads_real_vitb14_checkpoint_and_rejects_deleted_or_corrupt(
    tmp_path: Path,
) -> None:
    """When valid ViT-B/14 weights exist, dinov2_torch executes real ViT; deleting weights raises 30."""
    torch = importlib.import_module("torch")

    torch.manual_seed(196)
    vit = _build_dinov2_vitb14_backbone(torch, depth=1)
    ckpt = tmp_path / "dinov2_vitb14.pt"
    torch.save(vit.state_dict(), ckpt)

    rng = np.random.default_rng(7)
    views = [rng.random((32, 32, 3), dtype=np.float32) for _ in range(8)]

    vec = extract_8view_clay_probe(views, backend="dinov2_torch", weights_path=ckpt)
    assert vec.shape == (EMBEDDING_DIM,)
    assert abs(float(np.linalg.norm(vec)) - 1.0) < 1e-4
    assert np.all(np.isfinite(vec))

    # Deleting weights immediately causes ExitCode 30 fail-closed (NEG-196-08)
    ckpt.unlink()
    with pytest.raises(MissingWeightsError) as exc_deleted:
        extract_8view_clay_probe(views, backend="dinov2_torch", weights_path=ckpt)
    assert int(exc_deleted.value.exit_code) == 30

    # Corrupt / zeroed checkpoint MUST also fail closed with ExitCode 30
    bad_ckpt = tmp_path / "zero_stub.pt"
    torch.save({"scalar_stub": torch.tensor(1.0)}, bad_ckpt)
    with pytest.raises(MissingWeightsError) as exc_stub:
        extract_8view_clay_probe(views, backend="dinov2_torch", weights_path=bad_ckpt)
    assert int(exc_stub.value.exit_code) == 30


# ---------------------------------------------------------------------------
# 4. Live _video_to_asset.py full Stage 1->4 HTTP orchestration & fail-closed
# ---------------------------------------------------------------------------


def test_video_to_asset_live_http_stage1_to_stage4_handshake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Live CLI runs Stage 1->4 HTTP handshakes across cloud_http/foundary/asset-vault/forgekit/render-farm."""
    video_file = tmp_path / "hero_clip.mp4"
    video_file.write_bytes(b"real-video-bytes-plan0196")
    out_dir = tmp_path / "artifacts"

    def _cloud_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "POST":
            assert body["model"] == "gemini-4-hydrogen"
            return 200, {
                "status": "ok",
                "model": body["model"],
                "refined_prompt": "cinema bust turnaround studio light",
                "commercial_allowed": True,
            }
        return 404, {"error": path}

    def _foundary_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/healthz":
            return 200, {
                "status": "ok",
                "weights_ready": {"wan4_open": True, "trellis2": True},
                "allow_mock": False,
            }
        if method == "POST" and path.startswith("/v1/"):
            svc = path.removeprefix("/v1/")
            return 200, {
                "status": "ok",
                "service": svc,
                "outputs": {
                    "model_id": svc,
                    "commercial_allowed": True,
                    "weights_sha256": hashlib.sha256(svc.encode()).hexdigest(),
                },
            }
        return 404, {"error": f"not found: {path}"}

    def _vault_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "POST" and path == "/api/v1/donor-templates/query":
            assert body["commercial_only"] is True
            assert len(body["shape_vec"]) == EMBEDDING_DIM
            return 200, {
                "matches": [
                    {
                        "asset_id": "donor_cinema_head_01",
                        "category": body["category"],
                        "spdx_license_id": "CC0-1.0",
                        "cosine_similarity": 0.91,
                        "commercial_allowed": True,
                    }
                ],
                "count": 1,
            }
        return 404, {"error": path}

    def _gateway_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/healthz":
            return 200, {"status": "ok"}
        if method == "POST" and path == "/api/v1/sculpt/sessions":
            return 200, {"session_id": "sess-plan0196-01", "status": "active"}
        if method == "POST" and path == "/api/v1/mesh/process":
            return 200, {"status": "ok", "algorithm": body["algorithm"], "baked_maps": ["albedo"]}
        if method == "DELETE" and path.startswith("/api/v1/sculpt/sessions/"):
            return 200, {"status": "closed"}
        return 404, {"error": path}

    def _farm_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/healthz":
            return 200, {"status": "ok"}
        if method == "POST" and path == "/api/v1/projects":
            assert body["pipeline_type"] == "video_to_asset"
            assert body["auto_submit"] is True
            return 201, {
                "id": "proj-v2a-196",
                "pipeline_type": "video_to_asset",
                "status": "queued",
            }
        return 404, {"error": path}

    with (
        _RecordingHTTPServer(_cloud_handler) as cloud_srv,
        _RecordingHTTPServer(_foundary_handler) as foundary_srv,
        _RecordingHTTPServer(_vault_handler) as vault_srv,
        _RecordingHTTPServer(_gateway_handler) as gw_srv,
        _RecordingHTTPServer(_farm_handler) as farm_srv,
    ):
        monkeypatch.setenv("DERVGEN_GEMINI_ENDPOINT", f"{cloud_srv.url}/v1/gemini")
        rc = main_synapse(
            [
                "video-to-asset",
                "run",
                "--input",
                str(video_file),
                "--asset-id",
                "hero_01",
                "--category",
                "human_head",
                "--models",
                "gemini-4-hydrogen,wan4_open,trellis2",
                "--commercial-only",
                "--require-live-gpu",
                "--foundary-url",
                foundary_srv.url,
                "--asset-vault-url",
                vault_srv.url,
                "--forgekit-gateway-url",
                gw_srv.url,
                "--render-farm-url",
                farm_srv.url,
                "--output-dir",
                str(out_dir),
                "--json",
            ]
        )
        assert rc == int(ExitCode.OK)
        payload = json.loads(capsys.readouterr().out)
        assert payload["status"] == "ok"
        assert payload["commercial_allowed"] is True
        assert payload["probe"]["route"] == "DONOR_ARAP_DIRECT"
        assert payload["probe"]["selected_donor_id"] == "donor_cinema_head_01"
        assert payload["stages"]["stage2"]["session_id"] == "sess-plan0196-01"
        assert payload["stages"]["stage3"]["status"] == "completed"
        assert payload["stages"]["stage4"]["job_id"] == "proj-v2a-196"
        assert len(payload["stages"]["stage1"]["cloud_receipts"]) == 1
        assert payload["stages"]["stage1"]["cloud_receipts"][0]["model_id"] == "gemini-4-hydrogen"

        # Verify all 5 services (including cloud_http) were actually invoked over HTTP
        assert [r["path"] for r in cloud_srv.requests] == ["/v1/gemini"]
        assert [r["path"] for r in foundary_srv.requests] == [
            "/healthz",
            "/v1/wan4_open",
            "/v1/trellis2",
        ]
        assert [r["path"] for r in vault_srv.requests] == ["/api/v1/donor-templates/query"]
        assert [r["path"] for r in gw_srv.requests] == [
            "/healthz",
            "/api/v1/sculpt/sessions",
            "/api/v1/mesh/process",
            "/api/v1/sculpt/sessions/sess-plan0196-01",
        ]
        assert [r["path"] for r in farm_srv.requests] == ["/healthz", "/api/v1/projects"]

        # Verify structured JSON stage artifacts persisted on disk
        for fname in (
            "stage1_probe_route.json",
            "ckpt_s1.json",
            "stage2_sculpt_arap.json",
            "stage3_bake_export.json",
            "stage4_render_farm.json",
            "run_summary.json",
        ):
            fpath = out_dir / fname
            assert fpath.is_file(), f"Missing expected stage artifact {fname}"
            assert isinstance(json.loads(fpath.read_text(encoding="utf-8")), dict)


def test_video_to_asset_live_fail_closed_unreachable_and_stage2_timeout(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Unreachable endpoint -> ExitCode 30; real Stage 2 timeout -> ExitCode 40 preserving ckpt_s1."""
    video_file = tmp_path / "shot.mp4"
    video_file.write_bytes(b"video-bytes")
    closed_port = _reserve_closed_port()

    # 1. Unreachable Foundary endpoint -> ExitCode 30
    rc30 = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(video_file),
            "--models",
            "wan4_open",
            "--require-live-gpu",
            "--foundary-url",
            f"http://127.0.0.1:{closed_port}",
            "--json",
        ]
    )
    assert rc30 == int(ExitCode.BACKEND_UNAVAILABLE)
    err30 = json.loads(capsys.readouterr().out)
    assert err30["exit_code"] == 30
    assert err30["agent_fix_hint"]

    # 2. Live Foundary server whose weights_ready reports False -> ExitCode 30
    srv = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "empty_cas", allow_mock=False)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        foundary_live_url = f"http://127.0.0.1:{srv.server_address[1]}"
        rc_weights = main_synapse(
            [
                "video-to-asset",
                "run",
                "--input",
                str(video_file),
                "--models",
                "wan4_open",
                "--require-live-gpu",
                "--foundary-url",
                foundary_live_url,
                "--json",
            ]
        )
        assert rc_weights == int(ExitCode.BACKEND_UNAVAILABLE)
        err_w = json.loads(capsys.readouterr().out)
        assert err_w["exit_code"] == 30
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=2.0)

    # 3. Client-side SPDX double-check when asset-vault returns Research-NC donor -> ExitCode 10
    def _nc_vault_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        return 200, {
            "matches": [
                {
                    "asset_id": "donor_nc_leak",
                    "category": "human_head",
                    "spdx_license_id": "Research-NC",
                    "cosine_similarity": 0.94,
                    "commercial_allowed": False,
                }
            ],
            "count": 1,
        }

    with _RecordingHTTPServer(_nc_vault_handler) as nc_vault:
        rc10 = main_synapse(
            [
                "video-to-asset",
                "run",
                "--input",
                str(video_file),
                "--models",
                "wan4_open",
                "--asset-vault-url",
                nc_vault.url,
                "--commercial-only",
                "--allow-partial-skip",
                "--json",
            ]
        )
        assert rc10 == int(ExitCode.CONTRACT_ERROR)
        err10 = json.loads(capsys.readouterr().out)
        assert err10["exit_code"] == 10

    # 4. Real Stage 2 timeout circuit breaker -> ExitCode 40 AND ckpt_s1.json preserved on disk
    timeout_dir = tmp_path / "timeout_artifacts"

    def _slow_gateway(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/healthz":
            return 200, {"status": "ok"}
        if method == "POST" and path == "/api/v1/sculpt/sessions":
            time.sleep(0.35)
            return 200, {"session_id": "late-sess"}
        return 404, {"error": path}

    with _RecordingHTTPServer(_slow_gateway) as slow_gw:
        rc40 = main_synapse(
            [
                "video-to-asset",
                "run",
                "--input",
                str(video_file),
                "--models",
                "wan4_open",
                "--forgekit-gateway-url",
                slow_gw.url,
                "--stage2-timeout-s",
                "0.15",
                "--output-dir",
                str(timeout_dir),
                "--allow-partial-skip",
                "--json",
            ]
        )
        assert rc40 == int(ExitCode.CIRCUIT_BREAKER)
        err40 = json.loads(capsys.readouterr().out)
        assert err40["exit_code"] == 40
        assert err40["details"]["checkpoint_preserved"] is True
        assert (timeout_dir / "ckpt_s1.json").is_file()
