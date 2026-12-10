# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""NEG-V8-01 security hardening regression tests (PLAN-M92-M96 PR-M92-01)."""

from __future__ import annotations

import argparse
import base64
import json
import os
import threading
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import (
    CoutureSynthAdapter,
    GvhmrAdapter,
    MotionExtractAdapter,
    UnirigAdapter,
)
from dervgen_serving.morph_http import execute_morph_http_request
from dervgen_serving.schemas import encode_ndarray
from dervgen_serving.server import ServingEngine, create_http_server
from dervgen_serving.studio_adapters import UnsafeImagePathError
from synapse.bridge.foundary_client import decode_foundary_ndarray
from synapse.bridge.http_security import SafeRedirectHandler
from synapse.cli._morph import register_morph_subparser
from synapse.errors import ContractValidationError, ExitCode
from synapse.viewer.server import export_static_html


def _http_call(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    raw_data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = {"Content-Type": "application/json"} if raw_data is not None else {}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, data=raw_data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return int(resp.status), {k.lower(): v for k, v in resp.headers.items()}, resp.read()
    except urllib.error.HTTPError as err:
        return int(err.code), {k.lower(): v for k, v in err.headers.items()}, err.read()


def test_neg_v8_01_morph_http_rejects_rce_path_escape_and_ssrf(tmp_path: Path) -> None:
    """NEG-V8-01: /api/v1/morph/run rejects forgekit_mcp_cmd RCE, path escapes, and SSRF."""
    marker = tmp_path / "pwned_marker"
    code, resp = execute_morph_http_request(
        {
            "task_id": "rce_probe",
            "base_asset_uri": str(tmp_path / "base.glb"),
            "image_refs": [{"image_uri": str(tmp_path / "ref.png")}],
            "forgekit_mcp_cmd": f"sh -c 'touch {marker}'",
        },
        allowed_roots=(tmp_path,),
    )
    assert code == 400
    assert resp["error_code"] == "ERR_UNTRUSTED_WORKER_CMD"
    assert resp["exit_code"] == int(ExitCode.CONTRACT_ERROR)
    assert not marker.exists()

    # Path escape on output_glb and base_asset_uri must be rejected
    safe_dir = tmp_path / "sandbox"
    safe_dir.mkdir()
    outside = tmp_path / "outside.glb"
    outside.write_bytes(b"glTF")
    code_esc, resp_esc = execute_morph_http_request(
        {
            "task_id": "escape_probe",
            "base_asset_uri": str(outside),
            "image_refs": [{"image_uri": str(safe_dir / "ref.png")}],
        },
        allowed_roots=(safe_dir,),
    )
    assert code_esc == 400
    assert "ERR_UNSAFE_PATH" in str(resp_esc.get("message", ""))

    # SSRF to AWS IMDS metadata endpoint or loopback via per-request vlm_url / foundary_url
    (safe_dir / "base.glb").write_bytes(b"glTF")
    (safe_dir / "ref.png").write_bytes(b"\x89PNG\r\n\x1a\n")
    for field_name, bad_url in (
        ("vlm_url", "http://169.254.169.254/latest/meta-data/"),
        ("foundary_url", "http://127.0.0.1:8080"),
    ):
        code_ssrf, resp_ssrf = execute_morph_http_request(
            {
                "task_id": "ssrf_probe",
                "profile": "character_face",
                "base_asset_uri": str(safe_dir / "base.glb"),
                "image_refs": [{"image_uri": str(safe_dir / "ref.png")}],
                field_name: bad_url,
            },
            allowed_roots=(safe_dir,),
        )
        assert code_ssrf == 400
        assert "ERR_SSRF_BLOCKED" in str(resp_ssrf.get("message", ""))


def test_neg_v8_01_morph_cli_removed_serve_daemon_flag() -> None:
    """NG-1: synapse morph CLI must not expose --serve or launch dervgen_serving."""
    root = argparse.ArgumentParser()
    sub = root.add_subparsers(dest="cmd")
    json_parent = argparse.ArgumentParser(add_help=False)
    register_morph_subparser(sub, json_parent=json_parent)
    with pytest.raises(SystemExit):
        root.parse_args(["morph", "--serve"])


def test_neg_v8_01_http_client_cannot_downgrade_allow_mock_or_strict_real_3d(
    tmp_path: Path,
) -> None:
    """NEG-V8-01: HTTP client params cannot override server-authoritative allow_mock=False / strict_real_3d=True."""
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    engine = ServingEngine(cas_dir=cas_dir, allow_mock=False, strict_real_3d=True)
    try:
        for svc in ("trellis", "trellis2", "wan4_open", "unirig", "couture_synth"):
            code, resp = engine.infer(
                svc,
                {
                    "inputs": {"prompt": "hero_bust"},
                    "params": {
                        "allow_mock": True,
                        "strict_real_3d": False,
                        "allow_synthetic_reference": True,
                    },
                },
            )
            assert code == 503, f"Service {svc} unexpectedly returned {code}: {resp}"
            assert resp["status"] == "error"
    finally:
        engine.close()


def test_neg_v8_01_serving_bearer_auth_and_explicit_cors_allowlist(tmp_path: Path) -> None:
    """Serving HTTP server enforces Bearer token auth and explicit CORS allowlist (never '*')."""
    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "cas",
        allow_mock=True,
        auth_token="secret-v8-token",
        cors_allowed_origins=("http://127.0.0.1", "app://dervgen"),
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # Health endpoints remain open without token
        h_code, h_hdrs, _ = _http_call(f"{base}/healthz")
        assert h_code == 200
        assert h_hdrs.get("access-control-allow-origin") != "*"

        # Protected endpoints reject missing or wrong Bearer token
        unauth_code, _, unauth_raw = _http_call(f"{base}/v1/models")
        assert unauth_code == 401
        assert json.loads(unauth_raw)["error_code"] == "ERR_UNAUTHORIZED"

        wrong_code, _, _ = _http_call(
            f"{base}/v1/models",
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert wrong_code == 401

        # Valid Bearer token + allowlisted Origin -> 200 with echoed Origin (not '*')
        ok_code, ok_hdrs, _ = _http_call(
            f"{base}/v1/models",
            headers={
                "Authorization": "Bearer secret-v8-token",
                "Origin": "http://127.0.0.1:5173",
            },
        )
        assert ok_code == 200
        assert ok_hdrs.get("access-control-allow-origin") == "http://127.0.0.1:5173"
        assert "origin" in ok_hdrs.get("vary", "").lower()

        # Disallowed Origin on OPTIONS preflight -> 403 and no ACAO header
        bad_opt_code, bad_opt_hdrs, _ = _http_call(
            f"{base}/v1/models",
            method="OPTIONS",
            headers={"Origin": "https://evil.attacker.invalid"},
        )
        assert bad_opt_code == 403
        assert "access-control-allow-origin" not in bad_opt_hdrs

        # Disallowed Origin on GET -> no ACAO header emitted
        dis_code, dis_hdrs, _ = _http_call(
            f"{base}/healthz",
            headers={"Origin": "https://evil.attacker.invalid"},
        )
        assert dis_code == 200
        assert "access-control-allow-origin" not in dis_hdrs
    finally:
        server.shutdown()
        server.server_close()


def test_neg_v8_01_adapter_path_sandboxing_for_unirig_couture_gvhmr_motion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unirig, CoutureSynth, Gvhmr, and MotionExtract reject paths escaping serving roots."""
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    outside_video = outside_dir / "leak.mp4"
    outside_video.write_bytes(b"\x00\x00\x00\x18ftypmp42")

    # 1. UnirigAdapter export_glb_path escape
    unirig = UnirigAdapter(cas_dir=cas_dir, allow_mock=True)
    verts = np.zeros((8, 3), dtype=np.float32)
    faces = np.array([[0, 1, 2], [2, 3, 4]], dtype=np.int32)
    with pytest.raises(UnsafeImagePathError):
        unirig._infer_synthetic(
            {"vertices": encode_ndarray(verts), "faces": encode_ndarray(faces)},
            {"export_glb_path": "/etc/synapse_escape.glb"},
        )

    # 2. GvhmrAdapter & MotionExtractAdapter video_path escape
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", "python3 dummy_worker.py")
    gvhmr = GvhmrAdapter(cas_dir=cas_dir, allow_mock=False, allow_non_commercial=True)
    with pytest.raises(UnsafeImagePathError):
        gvhmr._infer_torch({"video_path": str(outside_video)}, {})

    motion = MotionExtractAdapter(cas_dir=cas_dir, allow_mock=False, allow_non_commercial=True)
    with pytest.raises(UnsafeImagePathError):
        motion._infer_torch({"video_path": str(outside_video)}, {})

    # 3. CoutureSynthAdapter out_dir escape (with mock runner stub)
    couture = CoutureSynthAdapter(cas_dir=cas_dir, allow_mock=False)
    monkeypatch.setattr(
        "dervgen_serving.studio_adapters.ReconModelRunnerRegistry.get_runner",
        lambda name: (lambda _d, _i, _p: {"pbr_maps": {}}) if name == "trellis2" else None,
    )
    couture_cas = cas_dir / "couture_synth"
    couture_cas.mkdir(parents=True)
    (couture_cas / "model.safetensors").write_bytes(b"stub")
    with pytest.raises(UnsafeImagePathError):
        couture._infer_torch({}, {"out_dir": "/etc/synapse_couture_escape"})


def test_neg_v8_01_foundary_ndarray_rejects_zip_bomb() -> None:
    """NEG-V8-01: decode_foundary_ndarray rejects high-compression Zip-Bomb with ExitCode 10."""
    # 16 MiB of zeros compresses to ~16 KiB; decode with a 1 MiB cap must reject immediately
    bomb_raw = b"\x00" * (16 * 1024 * 1024)
    bomb_compressed = zlib.compress(bomb_raw, level=9)
    # Claim small declared shape so only bounded decompression catches the oversized zlib stream
    payload = {
        "__ndarray__": True,
        "dtype": "uint8",
        "shape": [1024],
        "encoding": "zlib_b64",
        "data": base64.b64encode(bomb_compressed).decode("ascii"),
    }
    with pytest.raises(ContractValidationError) as exc_info:
        decode_foundary_ndarray(payload, max_bytes=1024 * 1024)
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR
    assert "ERR_NDARRAY_DECOMPRESS_LIMIT" in str(exc_info.value)


def test_neg_v8_01_safe_redirect_handler_strips_auth_cross_origin() -> None:
    """SafeRedirectHandler strips Authorization/Cookie across origins, keeps them same-origin."""
    handler = SafeRedirectHandler(allow_loopback=True)

    req_cross = urllib.request.Request(
        "http://127.0.0.1:8080/start",
        headers={
            "Authorization": "Bearer top-secret",
            "Cookie": "sid=abc",
            "X-Keep": "yes",
        },
    )
    redirected_cross = handler.redirect_request(
        req_cross, None, 302, "Found", {}, "http://127.0.0.1:9090/other"
    )
    assert redirected_cross is not None
    lower_keys = {
        k.lower() for k in list(redirected_cross.headers) + list(redirected_cross.unredirected_hdrs)
    }
    assert "authorization" not in lower_keys
    assert "cookie" not in lower_keys
    assert "x-keep" in lower_keys

    req_same = urllib.request.Request(
        "http://127.0.0.1:8080/start",
        headers={"Authorization": "Bearer top-secret"},
    )
    redirected_same = handler.redirect_request(
        req_same, None, 302, "Found", {}, "http://127.0.0.1:8080/next"
    )
    assert redirected_same is not None
    same_keys = {
        k.lower() for k in list(redirected_same.headers) + list(redirected_same.unredirected_hdrs)
    }
    assert "authorization" in same_keys


def test_neg_v8_01_viewer_server_rejects_ancestor_symlink(tmp_path: Path) -> None:
    """viewer/server.py rejects output HTML when any parent directory is a symlink."""
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "manifest.json").write_text('{"frames": []}', encoding="utf-8")

    real_target = tmp_path / "real_out"
    real_target.mkdir()
    link_dir = tmp_path / "link_dir"
    link_dir.symlink_to(real_target, target_is_directory=True)

    with pytest.raises(ContractValidationError) as exc_info:
        export_static_html(dataset_dir, output_path=link_dir / "viewer.html")
    assert exc_info.value.exit_code == ExitCode.CONTRACT_ERROR
    assert "Symlink detected" in str(exc_info.value)


def test_neg_v8_01_zero_raw_urllib_urlopen_in_python_package() -> None:
    """All outbound HTTP in python/ MUST route through safe_urlopen (zero raw urlopen)."""
    repo_root = Path(__file__).resolve().parents[1]
    python_dir = repo_root / "python"
    offenders: list[str] = []
    for py_file in sorted(python_dir.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if "urllib.request.urlopen(" in line and not line.lstrip().startswith("#"):
                offenders.append(f"{py_file.relative_to(repo_root)}:{lineno}")
    assert offenders == [], f"Found raw urllib.request.urlopen calls: {offenders}"


def test_neg_v8_01_gvhmr_motion_adapter_does_not_mutate_os_environ(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GvhmrMotionAdapter passes worker_cmd_override instead of mutating process-global os.environ."""
    from dervgen_serving.studio_adapters import GvhmrMotionAdapter

    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    vid = cas_dir / "clip.mp4"
    vid.write_bytes(b"fake")

    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR_MOTION", "python3 gvhmr_worker.py")
    monkeypatch.delenv("DERVGEN_RECON_WORKER_GVHMR", raising=False)

    observed_env: list[str | None] = []
    observed_override: list[str | None] = []

    def _fake_extract(_vpath: str, *, config: Any) -> Any:
        observed_env.append(os.environ.get("DERVGEN_RECON_WORKER_GVHMR"))
        observed_override.append(getattr(config, "worker_cmd_override", None))
        raise RuntimeError("sentinel_stop")

    monkeypatch.setattr("synapse.mocap.motion_extract.extract_video_motion", _fake_extract)
    adp = GvhmrMotionAdapter(cas_dir=cas_dir, allow_mock=False, allow_non_commercial=True)
    with pytest.raises(RuntimeError, match="sentinel_stop"):
        adp._try_run_real_runtime({"video_path": str(vid)}, {}, None)

    assert observed_env == [None]
    assert observed_override == ["python3 gvhmr_worker.py"]
    assert "DERVGEN_RECON_WORKER_GVHMR" not in os.environ
