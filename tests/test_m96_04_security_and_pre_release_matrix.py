"""PR-M96-04: Pre-release security regression matrix & full-stack hardening tests."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import urllib.error
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Any

import pytest
from dervgen_serving import create_http_server
from synapse.bench.registry import safe_extract_archive
from synapse.bridge.http_security import validate_safe_url
from synapse.bridge.wire_codec import decode_wire_ndarray
from synapse.errors import ContractValidationError, ExitCode

REPO_ROOT = Path(__file__).resolve().parent.parent


def _http_request(
    url: str,
    *,
    method: str = "POST",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            raw = resp.read().decode("utf-8")
            body = json.loads(raw) if raw.strip() else {}
            return int(resp.status), body, dict(resp.headers.items())
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        body = json.loads(raw) if raw.strip() else {}
        return int(err.code), body, dict(err.headers.items())


def test_dervgen_serving_security_regression_matrix(tmp_path: Path) -> None:
    """NEG-V8-01: Auth, CORS, server policy authority, and morph command removal."""
    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "empty_cas",
        allow_mock=False,
        strict_real_3d=True,
        commercial_only=True,
        auth_token="v8-secret-token",
        cors_allowed_origins=("http://localhost", "app://dervgen"),
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"

        # 1. Missing or invalid Bearer token -> 401
        code_no_auth, _, _ = _http_request(f"{base}/v1/trellis", payload={"inputs": {}})
        assert code_no_auth == 401
        code_bad_auth, _, _ = _http_request(
            f"{base}/v1/trellis",
            payload={"inputs": {}},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert code_bad_auth == 401

        auth_hdr = {"Authorization": "Bearer v8-secret-token"}

        # 2. Disallowed CORS preflight Origin -> 403
        code_cors, _, _ = _http_request(
            f"{base}/v1/trellis",
            method="OPTIONS",
            headers={"Origin": "https://evil.example.com"},
        )
        assert code_cors == 403

        # 3. Client cannot override allow_mock=True or strict_real_3d=False -> 503 (weights missing)
        code_downgrade, body_downgrade, _ = _http_request(
            f"{base}/v1/trellis",
            payload={
                "inputs": {"frame_shape": [2, 16, 16, 3]},
                "params": {"allow_mock": True, "strict_real_3d": False},
            },
            headers=auth_hdr,
        )
        assert code_downgrade == 503, body_downgrade

        # 4. Client cannot override commercial_only=True to invoke NC model (gvhmr) -> 403
        code_nc, body_nc, _ = _http_request(
            f"{base}/v1/gvhmr",
            payload={
                "inputs": {"frame_shape": [2, 16, 16, 3]},
                "params": {"allow_non_commercial": True, "commercial_only": False},
            },
            headers=auth_hdr,
        )
        assert code_nc == 403, body_nc

        # 5. Removed /api/v1/morph/run arbitrary command execution endpoint -> 404/403/410
        code_morph, _, _ = _http_request(
            f"{base}/api/v1/morph/run",
            payload={"forgekit_mcp_cmd": "sh -c id"},
            headers=auth_hdr,
        )
        assert code_morph in {400, 403, 404, 410}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_ssrf_zip_slip_and_zip_bomb_guards(tmp_path: Path) -> None:
    """NEG-V8-01: SSRF private IP, Zip-Slip traversal, and ndarray Zip-Bomb are 100% blocked."""
    # 1. SSRF private/metadata IPs blocked when allow_loopback=False
    for bad_url in (
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8080/v1/models",
        "file:///etc/passwd",
    ):
        with pytest.raises(ContractValidationError) as exc_ssrf:
            validate_safe_url(bad_url, allow_loopback=False)
        assert exc_ssrf.value.exit_code == ExitCode.CONTRACT_ERROR

    # 2. Zip-Slip path traversal blocked
    zip_path = tmp_path / "slip.zip"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("../../escaped.txt", b"pwned")
    zip_path.write_bytes(buf.getvalue())
    with pytest.raises(ContractValidationError) as exc_slip:
        safe_extract_archive(zip_path, tmp_path / "out")
    assert exc_slip.value.exit_code == ExitCode.CONTRACT_ERROR

    # 3. High-compression Zip-Bomb in wire_codec.decode_ndarray blocked
    import base64

    bomb_bytes = zlib.compress(b"\x00" * (2 * 1024 * 1024), level=9)
    bomb_payload = {
        "__ndarray__": True,
        "dtype": "uint8",
        "shape": [2 * 1024 * 1024],
        "encoding": "zlib+base64",
        "data": base64.b64encode(bomb_bytes).decode("ascii"),
    }
    with pytest.raises(ContractValidationError) as exc_bomb:
        decode_wire_ndarray(bomb_payload, max_bytes=64 * 1024)
    assert exc_bomb.value.exit_code == ExitCode.CONTRACT_ERROR


def test_cross_repo_contract_verifier_cli_passes() -> None:
    """verify_cross_repo_contracts.py --json returns Exit 0 cleanly."""
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_cross_repo_contracts.py"),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    report = json.loads(proc.stdout)
    assert report["status"] == "ok"
