# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Boundary and fail-closed unit tests for python/dervgen_serving/ (PLAN-0226 PR-226-07).

Covers:
  - server.py: worker crash & recovery guard (VRAM pin release on sync/async crash),
    OOD/malformed request rejection, untrusted worker_cmd rejection, server-authoritative
    policy lock, HTTP malformed JSON / oversized body / Bearer auth fail-closed.
  - _server_security.py: _ValidatedAdapterRegistry commercial policy validation,
    CORS wildcard stripping & scheme/smuggling rejection, non-loopback bind auth guard.
  - vram_manager.py: VRAM budget overflow fail-closed (InsufficientVramError / VramBusyRetryError),
    offload capping, fragmentation watchdog threshold & reset, GPU profile validation,
    _safe_extract_meta_tar traversal/symlink rejection, ephemeral_rclone_config wipe-on-exception.
"""

from __future__ import annotations

import io
import json
import os
import stat
import tarfile
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from dervgen_serving._adapters.base import AdapterMetadata, BaseServingAdapter
from dervgen_serving._server_security import (
    _assert_non_loopback_auth,
    _is_cors_origin_allowed,
    _resolve_cors_allowed_origins,
    _ValidatedAdapterRegistry,
)
from dervgen_serving.adapters import ServiceWeightsUnavailableError
from dervgen_serving.server import _MAX_BODY_BYTES, ServingEngine, create_http_server
from dervgen_serving.vram_manager import (
    InsufficientVramError,
    VRAMBudgetManager,
    VramBusyRetryError,
    _safe_extract_meta_tar,
    ephemeral_rclone_config,
    resolve_gpu_budget_profile,
)

from tests._helpers import http_request


class _FlakyWorkerAdapter(BaseServingAdapter):
    """Test adapter that crashes on demand to verify worker recovery and VRAM slot release."""

    meta = AdapterMetadata(service_name="sam2", model_repo="test/flaky", role="seg", min_vram_gb=2)
    commercial_allowed = True

    def __init__(self, *, cas_dir: Path, fail_mode: str = "none") -> None:
        super().__init__(cas_dir=cas_dir, allow_mock=True)
        self.fail_mode = fail_mode
        self.calls = 0

    def _infer_torch(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        return {"ok": True}

    def _infer_synthetic(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        _ = (inputs, params)
        return {"ok": True}

    def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        mode = str(params.get("inject_fault", self.fail_mode))
        if mode == "crash":
            raise RuntimeError("simulated worker segfault")
        if mode == "vram_overflow":
            raise InsufficientVramError("VRAM budget exceeded")
        if mode == "vram_busy":
            raise VramBusyRetryError("All VRAM slots pinned")
        if mode == "weights_missing":
            raise ServiceWeightsUnavailableError("missing weights", agent_fix_hint="stage weights")
        if mode == "bad_value":
            raise ValueError("invalid tensor shape")
        return {"ok": True, "call": self.calls, "echo_inputs": inputs}


# ---------------------------------------------------------------------------
# server.py: worker crash/recovery & OOD/malformed request fail-closed
# ---------------------------------------------------------------------------


def test_serving_sync_worker_crash_releases_vram_slot_and_recovers(tmp_path: Path) -> None:
    """Unhandled adapter crash returns HTTP 500, releases VRAM pin, and allows next call to pass."""
    adapter = _FlakyWorkerAdapter(cas_dir=tmp_path / "cas")
    vram = VRAMBudgetManager(max_vram_gb=4.0, allocated_vram_probe=lambda: 0.0)
    engine = ServingEngine(
        adapters={"sam2": adapter},
        cas_dir=tmp_path / "cas",
        allow_mock=True,
        vram_manager=vram,
    )
    try:
        code_err, body_err = engine.infer(
            "sam2", {"inputs": {}, "params": {"inject_fault": "crash"}}
        )
        assert code_err == 500
        assert body_err["status"] == "error"
        assert body_err["error_code"] == "ERR_INTERNAL_SERVER_ERROR"
        assert "simulated worker segfault" in body_err["error_message"]
        # Slot must be unpinned so another model or subsequent call is never deadlocked.
        assert vram._vram_slots["sam2"].active_refs == 0

        code_ok, body_ok = engine.infer("sam2", {"inputs": {"x": 1}, "params": {}})
        assert code_ok == 200
        assert body_ok["status"] == "ok"
        assert body_ok["outputs"]["ok"] is True
    finally:
        engine.close()


def test_serving_async_worker_crash_fails_job_and_pool_recovers(tmp_path: Path) -> None:
    """Async job worker crash transitions job to failed, releases VRAM pin, and keeps pool alive."""
    adapter = _FlakyWorkerAdapter(cas_dir=tmp_path / "cas")
    vram = VRAMBudgetManager(max_vram_gb=4.0, allocated_vram_probe=lambda: 0.0)
    engine = ServingEngine(
        adapters={"sam2": adapter},
        cas_dir=tmp_path / "cas",
        allow_mock=True,
        vram_manager=vram,
        max_workers=1,
    )
    try:
        code1, j1 = engine.submit_job("sam2", {"inputs": {}, "params": {"inject_fault": "crash"}})
        assert code1 == 202
        deadline = time.monotonic() + 5.0
        st1: dict[str, Any] = {}
        while time.monotonic() < deadline:
            _, st1 = engine.get_job(j1["job_id"])
            if st1["state"] in ("succeeded", "failed"):
                break
            time.sleep(0.01)
        assert st1["state"] == "failed"
        assert "simulated worker segfault" in st1["error_message"]
        assert vram._vram_slots["sam2"].active_refs == 0

        code2, j2 = engine.submit_job("sam2", {"inputs": {"recover": True}, "params": {}})
        assert code2 == 202
        deadline2 = time.monotonic() + 5.0
        st2: dict[str, Any] = {}
        while time.monotonic() < deadline2:
            _, st2 = engine.get_job(j2["job_id"])
            if st2["state"] in ("succeeded", "failed"):
                break
            time.sleep(0.01)
        assert st2["state"] == "succeeded"
        assert st2["outputs"]["ok"] is True
    finally:
        engine.close()


@pytest.mark.parametrize(
    ("fault", "expected_http", "expected_code"),
    [
        ("vram_overflow", 503, "ERR_INSUFFICIENT_VRAM"),
        ("vram_busy", 503, "ERR_VRAM_BUSY"),
        ("weights_missing", 503, "ERR_MODEL_WEIGHTS_INVALID"),
        ("bad_value", 400, "ERR_INVALID_REQUEST"),
    ],
)
def test_serving_error_status_mapping_fail_closed(
    tmp_path: Path,
    fault: str,
    expected_http: int,
    expected_code: str,
) -> None:
    """Typed adapter/VRAM exceptions map deterministically to fail-closed HTTP status codes."""
    adapter = _FlakyWorkerAdapter(cas_dir=tmp_path / "cas")
    engine = ServingEngine(adapters={"sam2": adapter}, cas_dir=tmp_path / "cas", allow_mock=True)
    try:
        code, body = engine.infer("sam2", {"inputs": {}, "params": {"inject_fault": fault}})
        assert code == expected_http
        assert body["status"] == "error"
        assert body["error_code"] == expected_code
    finally:
        engine.close()


def test_serving_rejects_ood_service_malformed_payload_and_worker_cmd(tmp_path: Path) -> None:
    """Unknown service, malformed schema, and client params.worker_cmd fail closed (404 / 400)."""
    adapter = _FlakyWorkerAdapter(cas_dir=tmp_path / "cas")
    engine = ServingEngine(adapters={"sam2": adapter}, cas_dir=tmp_path / "cas", allow_mock=True)
    try:
        # Unknown service
        c_unk_sync, _ = engine.infer("nonexistent_model_99", {"inputs": {}, "params": {}})
        assert c_unk_sync == 404
        c_unk_async, _ = engine.submit_job("nonexistent_model_99", {"inputs": {}, "params": {}})
        assert c_unk_async == 404
        c_unk_job, _ = engine.get_job("job-does-not-exist")
        assert c_unk_job == 404

        # Malformed request schema (inputs/params not dicts)
        c_bad_sync, b_bad_sync = engine.infer("sam2", {"inputs": "not-a-dict", "params": []})
        assert c_bad_sync == 400
        assert b_bad_sync["error_code"] == "ERR_INVALID_REQUEST"

        c_bad_async, b_bad_async = engine.submit_job("sam2", {"inputs": "not-a-dict"})
        assert c_bad_async == 400
        assert b_bad_async["error_code"] == "ERR_INVALID_REQUEST"

        # Untrusted worker_cmd injection
        c_cmd_sync, b_cmd_sync = engine.infer(
            "sam2", {"inputs": {}, "params": {"worker_cmd": "rm -rf /"}}
        )
        assert c_cmd_sync == 400
        assert b_cmd_sync["error_code"] == "ERR_UNTRUSTED_WORKER_CMD"

        c_cmd_async, b_cmd_async = engine.submit_job(
            "sam2", {"inputs": {}, "params": {"worker_cmd": "sh -c evil"}}
        )
        assert c_cmd_async == 400
        assert b_cmd_async["error_code"] == "ERR_UNTRUSTED_WORKER_CMD"
    finally:
        engine.close()


def test_serving_server_authoritative_policy_cannot_be_weakened_by_client(tmp_path: Path) -> None:
    """Client payload cannot override allow_mock=False, strict_real_3d=True, or commercial_only=True."""
    from dervgen_serving.schemas import ServingRequest

    adapter = _FlakyWorkerAdapter(cas_dir=tmp_path / "cas")
    engine = ServingEngine(
        adapters={"sam2": adapter},
        cas_dir=tmp_path / "cas",
        allow_mock=False,
        allow_synthetic_reference=False,
        strict_real_3d=True,
        commercial_only=True,
    )
    try:
        req = ServingRequest(
            service="sam2",
            inputs={},
            params={
                "allow_mock": True,
                "allow_synthetic_reference": True,
                "strict_real_3d": False,
                "commercial_only": False,
                "allow_non_commercial": True,
            },
        )
        eff = engine._build_effective_params(req)
        assert eff["allow_mock"] is False
        assert eff["allow_synthetic_reference"] is False
        assert eff["strict_real_3d"] is True
        assert eff["commercial_only"] is True
        assert eff["allow_non_commercial"] is False
    finally:
        engine.close()


def test_serving_http_rejects_malformed_json_oversized_body_and_missing_auth(
    tmp_path: Path,
) -> None:
    """HTTP transport rejects missing Bearer token (401), invalid JSON (400), >32MiB body (400), and bad CORS (403)."""
    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "cas",
        allow_mock=True,
        auth_token="secret-boundary-tok",
    )
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        auth = {"Authorization": "Bearer secret-boundary-tok", "Content-Type": "application/json"}

        code_unauth, _, _ = http_request(f"{base}/v1/sam2", method="POST", body=b"{}")
        assert code_unauth == 401

        code_cors, _, raw_cors = http_request(
            f"{base}/v1/sam2",
            method="OPTIONS",
            headers={"Origin": "http://evil.example.com:5173"},
        )
        assert code_cors == 403
        assert json.loads(raw_cors.decode("utf-8"))["error_code"] == "ERR_CORS_ORIGIN_FORBIDDEN"

        code_bad_json, _, raw_bad = http_request(
            f"{base}/v1/sam2", method="POST", headers=auth, body=b"{malformed-json"
        )
        assert code_bad_json == 400
        assert "error" in json.loads(raw_bad.decode("utf-8")).get("status", "error")

        # Oversized Content-Length header fails closed with HTTP 400 without buffering payload
        import http.client

        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.putrequest("POST", "/v1/sam2")
            conn.putheader("Authorization", "Bearer secret-boundary-tok")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(_MAX_BODY_BYTES + 1))
            conn.endheaders()
            resp = conn.getresponse()
            body = json.loads(resp.read().decode("utf-8"))
            assert resp.status == 400
            assert "outside" in str(body.get("error_message", ""))
        finally:
            conn.close()
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# _server_security.py: commercial registry, CORS & bind-auth boundaries
# ---------------------------------------------------------------------------


def test_validated_adapter_registry_rejects_missing_or_unsafe_commercial_policy() -> None:
    """_ValidatedAdapterRegistry rejects missing/non-bool policy, disabled firewall, and None."""

    class _NoPolicy:
        pass

    class _BadTypePolicy:
        commercial_allowed = "yes"

        def assert_commercial_policy(self, params: dict[str, Any]) -> None:
            _ = params

    class _UnfirewalledNonCommercial:
        commercial_allowed = False
        enforce_commercial_firewall = False

        def assert_commercial_policy(self, params: dict[str, Any]) -> None:
            _ = params

    class _MissingCallableHook:
        commercial_allowed = True

    reg = _ValidatedAdapterRegistry()
    with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_MISSING"):
        reg["x"] = _NoPolicy()  # type: ignore[assignment]
    with pytest.raises(TypeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_INVALID"):
        reg["x"] = _BadTypePolicy()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_FIREWALL_DISABLED"):
        reg["x"] = _UnfirewalledNonCommercial()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_MISSING"):
        reg["x"] = _MissingCallableHook()  # type: ignore[assignment]
    with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_MISSING"):
        reg.setdefault("missing", None)


def test_cors_and_non_loopback_auth_security_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """CORS strips '*', blocks unsafe schemes/queries/fragments; bind guard permits loopback or token."""
    assert "*" not in _resolve_cors_allowed_origins(("*", "http://127.0.0.1", "  "))
    monkeypatch.setenv("DERVGEN_SERVING_CORS_ORIGINS", "*, http://localhost, app://dervgen")
    resolved = _resolve_cors_allowed_origins()
    assert resolved == ("http://localhost", "app://dervgen")

    for bad_origin in (
        "",
        "*",
        "null",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "http://127.0.0.1:5173?q=1",
        "http://127.0.0.1:5173#frag",
        "http://evil.example.com:5173",
    ):
        assert _is_cors_origin_allowed(bad_origin, resolved) is False

    # Loopback hosts succeed without token; non-loopback fails without token and succeeds with token
    monkeypatch.delenv("DERVGEN_SERVING_ALLOW_UNAUTHENTICATED", raising=False)
    for loopback in ("127.0.0.1", "::1", "localhost"):
        _assert_non_loopback_auth(loopback, "")
    with pytest.raises(RuntimeError, match="ERR_UNAUTHENTICATED_NON_LOOPBACK_BIND"):
        _assert_non_loopback_auth("192.168.1.50", "")
    _assert_non_loopback_auth("0.0.0.0", "valid-secret-token")


# ---------------------------------------------------------------------------
# vram_manager.py: VRAM budget overflow, pinned eviction, watchdog & tar/rclone
# ---------------------------------------------------------------------------


def test_vram_manager_budget_overflow_and_pinned_slot_fail_closed() -> None:
    """Oversized model without offload raises InsufficientVramError; all-pinned raises VramBusyRetryError."""
    mgr = VRAMBudgetManager(max_vram_gb=8.0, allocated_vram_probe=lambda: 0.0)

    with pytest.raises(ValueError, match="positive"):
        mgr.acquire_model("bad_zero", 0.0)
    with pytest.raises(ValueError, match="positive"):
        mgr.acquire_model("bad_neg", -2.0)

    with pytest.raises(InsufficientVramError) as exc_info:
        mgr.acquire_model("giant_model", 16.0, allow_offload=False)
    assert exc_info.value.error_code == "ERR_INSUFFICIENT_VRAM"
    assert mgr.used_vram_gb() == 0.0

    # With allow_offload=True, effective VRAM is capped <= 90% of max_vram_gb
    slot_off = mgr.acquire_model("giant_model", 16.0, allow_offload=True)
    assert slot_off.offloaded is True
    assert slot_off.estimated_vram_gb <= 8.0 * 0.90 + 1e-6
    mgr.release_model("giant_model")

    # Pin 6 GiB -> acquiring another 4 GiB must fail closed with VramBusyRetryError
    mgr.acquire_model("pinned_a", 6.0)
    with pytest.raises(VramBusyRetryError) as busy_exc:
        mgr.acquire_model("need_4g", 4.0)
    assert busy_exc.value.error_code == "ERR_VRAM_BUSY_RETRY"
    assert "pinned_a" in mgr.snapshot()["loaded_models"]
    mgr.release_model("pinned_a")


def test_vram_manager_fragmentation_watchdog_and_profile_validation() -> None:
    """3 consecutive evictions with residual > threshold trigger graceful restart; unknown profile fails."""
    with pytest.raises(ValueError, match="Unsupported GPU profile"):
        resolve_gpu_budget_profile("rtx-9999-nonexistent")
    with pytest.raises(ValueError, match="Unknown GPU budget profile"):
        VRAMBudgetManager.for_profile("rtx-9999-nonexistent")

    prof_name, budget = resolve_gpu_budget_profile("t4")
    assert prof_name == "colab-t4" and budget == pytest.approx(14.5)

    residual_gb = {"val": 2.5}
    mgr = VRAMBudgetManager(
        max_vram_gb=10.0,
        fragmentation_threshold_gb=1.5,
        fragmentation_limit_switches=3,
        allocated_vram_probe=lambda: residual_gb["val"],
        cuda_cleanup_hook=lambda: None,
    )
    for idx in range(4):
        mid = f"frag_m{idx}"
        mgr.acquire_model(mid, 6.0)
        mgr.release_model(mid)
    assert mgr.eviction_count() == 3
    assert mgr.needs_graceful_restart is True


def test_vram_manager_meta_tar_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    """_safe_extract_meta_tar must fail closed on ../ traversal, absolute paths, and symlink members."""
    bad_rel_tar = tmp_path / "traversal.tar"
    with tarfile.open(bad_rel_tar, "w") as tf:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 4
        tf.addfile(info, io.BytesIO(b"evil"))
    with pytest.raises(ValueError, match="traversal"):
        _safe_extract_meta_tar(bad_rel_tar, tmp_path / "out_rel")

    bad_abs_tar = tmp_path / "abs.tar"
    with tarfile.open(bad_abs_tar, "w") as tf:
        info = tarfile.TarInfo("/etc/evil.txt")
        info.size = 4
        tf.addfile(info, io.BytesIO(b"evil"))
    with pytest.raises(ValueError, match="traversal"):
        _safe_extract_meta_tar(bad_abs_tar, tmp_path / "out_abs")

    bad_sym_tar = tmp_path / "sym.tar"
    with tarfile.open(bad_sym_tar, "w") as tf:
        info = tarfile.TarInfo("link.txt")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ValueError, match="non-regular"):
        _safe_extract_meta_tar(bad_sym_tar, tmp_path / "out_sym")


def test_ephemeral_rclone_config_enforces_0600_and_wipes_on_exception(tmp_path: Path) -> None:
    """ephemeral_rclone_config creates chmod 0600 secret and wipes it even when caller raises."""
    conf = tmp_path / "rclone.conf"
    with (
        pytest.raises(RuntimeError, match="abort pull"),
        ephemeral_rclone_config(conf, "[gdrive]\ntoken = super-secret\n") as p,
    ):
        assert p.is_file()
        mode = stat.S_IMODE(os.stat(p).st_mode)
        assert mode == 0o600
        raise RuntimeError("abort pull")
    assert not conf.exists()
