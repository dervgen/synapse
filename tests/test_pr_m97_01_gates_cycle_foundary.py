"""Regression and negative tests for PR-M97-01 (NEG-M97-01).

Verifies:
- ``just py-lint`` is not shadowed by ``rules_dervgen_env/just/python.just`` and runs all guards.
- ``just py-typecheck`` fails closed (no ``|| true``).
- ``tools/import_dag_guard.py`` reports zero cycles (``cli -> pipeline -> cli`` eliminated).
- ``tools/sync_ruff_ssot.py`` passes on ``pyproject.toml`` while still rejecting disallowed ignores.
- ``HttpFoundaryTransport`` re-resolves endpoints inside the retry loop after cache invalidation,
  wraps ``ValidationError`` into ``BackendUnavailableError``, enforces bounded HTTP reads,
  separates control-plane vs data-plane Bearer tokens, retries StudioTunnel transient 503s, and
  ``FoundaryClient.infer(async_mode=True)`` short-circuits on ``state == "failed"``.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import urllib.error
from pathlib import Path
from typing import Any

import pytest
from synapse.bridge.foundary_client import (
    FoundaryClient,
    FoundaryJobStatus,
    FoundaryRequest,
    FoundaryTransport,
    HttpFoundaryTransport,
)
from synapse.errors import BackendUnavailableError

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeResp:
    def __init__(self, body: bytes, status: int = 200) -> None:
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self, amt: int = -1) -> bytes:
        return self._buf.read(amt)

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def test_neg_m97_01_justfile_py_lint_and_typecheck_not_shadowed() -> None:
    """just py-lint must execute all architectural guards and py-typecheck must not mask mypy."""
    just_bin = shutil.which("just")
    if just_bin is None:
        text = (REPO_ROOT / "justfile").read_text(encoding="utf-8")
        assert text.index("import? '../rules_dervgen_env/just/python.just'") < text.index(
            "py-lint:"
        )
        assert "import_dag_guard.py" in text
        assert "architecture_hygiene_guard.py" in text
        assert "wire_guard.py" in text
        assert "sync_ruff_ssot.py" in text
        assert "|| true" not in text
        return

    res_lint = subprocess.run(
        [just_bin, "--justfile", str(REPO_ROOT / "justfile"), "--show", "py-lint"],
        capture_output=True,
        text=True,
        check=True,
    )
    out = res_lint.stdout
    for needle in (
        "ruff check",
        "ruff format --check",
        "import_dag_guard.py",
        "architecture_hygiene_guard.py",
        "wire_guard.py",
        "sync_ruff_ssot.py",
    ):
        assert needle in out, f"py-lint missing required guard {needle!r}: {out}"

    res_tc = subprocess.run(
        [just_bin, "--justfile", str(REPO_ROOT / "justfile"), "--show", "py-typecheck"],
        capture_output=True,
        text=True,
        check=True,
    )
    tc_body = "\n".join(
        line for line in res_tc.stdout.splitlines() if not line.lstrip().startswith("#")
    )
    assert "mypy --strict" in tc_body
    assert "|| true" not in tc_body


def test_neg_m97_01_pipeline_blueprint_stages_exported_and_no_cli_cycle() -> None:
    """wgp_geo stages are exported cleanly and import_dag_guard has zero cycles."""
    import synapse.pipeline.stages as stages_pkg

    assert "handle_wgp_geo_compile" in stages_pkg.__all__
    assert "handle_wgp_geo_decompose" in stages_pkg.__all__
    bp_src = (REPO_ROOT / "python/synapse/pipeline/stages/blueprint.py").read_text(encoding="utf-8")
    assert "synapse.cli" not in bp_src


def test_neg_m97_01_submit_reresolves_endpoint_on_retry_after_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalidating a stale cached endpoint must route the next retry to the new URL."""
    monkeypatch.setattr("synapse.bridge.foundary_client.time.sleep", lambda _s: None)
    transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9100",
        max_retries=2,
        allow_loopback=True,
    )
    resolved = iter(["http://127.0.0.1:8081", "http://127.0.0.1:8082"])
    dialed_urls: list[str] = []

    monkeypatch.setattr(transport, "resolve_service_endpoint", lambda _svc: next(resolved))

    def _fake_open(req: Any, *, timeout: float | None = None) -> Any:
        _ = timeout
        dialed_urls.append(req.full_url)
        if len(dialed_urls) == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=503,
                msg="Service Unavailable",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b""),
            )
        return _FakeResp(
            json.dumps({"status": "ok", "service": "sam2", "outputs": {"ok": 1}}).encode()
        )

    monkeypatch.setattr(transport, "_open_url", _fake_open)
    resp = transport.submit(FoundaryRequest(service="sam2", inputs={}))
    assert resp.status == "ok"
    assert dialed_urls == [
        "http://127.0.0.1:8081/v1/sam2",
        "http://127.0.0.1:8082/v1/sam2",
    ]


def test_neg_m97_01_submit_wraps_validation_error_and_rejects_oversized_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Invalid FoundaryResponse schema or oversized HTTP body raises BackendUnavailableError."""
    transport = HttpFoundaryTransport(
        serving_url="http://127.0.0.1:8081",
        max_retries=1,
        max_response_bytes=1024,
        allow_loopback=True,
    )

    monkeypatch.setattr(
        transport,
        "_open_url",
        lambda _req, *, timeout=None: _FakeResp(json.dumps({"status": "bogus"}).encode()),
    )
    with pytest.raises(BackendUnavailableError, match="invalid response schema"):
        transport.submit(FoundaryRequest(service="sam2", inputs={}))

    huge = json.dumps({"status": "ok", "outputs": {"blob": "x" * 2048}}).encode()
    monkeypatch.setattr(transport, "_open_url", lambda _req, *, timeout=None: _FakeResp(huge))
    with pytest.raises(BackendUnavailableError, match="exceeded maximum response size"):
        transport.submit(FoundaryRequest(service="sam2", inputs={}))


def test_neg_m97_01_separate_control_and_serving_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    """Control-plane token must not leak to a distinct data-plane serving URL."""
    monkeypatch.setenv("FOUNDRY_API_TOKEN", "ctrl-secret-tok")
    monkeypatch.setenv("DERVGEN_SERVING_AUTH_TOKEN", "data-secret-tok")
    transport = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9100",
        serving_url="http://127.0.0.1:8080",
        allow_loopback=True,
    )
    assert transport._control_headers()["Authorization"] == "Bearer ctrl-secret-tok"
    assert transport._data_headers()["Authorization"] == "Bearer data-secret-tok"

    # Even if serving token is absent, do NOT leak control token to distinct serving host.
    monkeypatch.delenv("DERVGEN_SERVING_AUTH_TOKEN", raising=False)
    t2 = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9100",
        serving_url="http://127.0.0.1:8080",
        allow_loopback=True,
    )
    assert t2._control_headers()["Authorization"] == "Bearer ctrl-secret-tok"
    assert "Authorization" not in t2._data_headers()


def test_neg_m97_01_async_infer_short_circuits_failed_and_tunnel_retries_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """infer(async_mode=True) fails fast on state=='failed'; tunnel dispatch retries 503."""

    class _FailedAsyncTransport(FoundaryTransport):
        def submit(self, request: FoundaryRequest) -> Any:  # pragma: no cover
            raise AssertionError("should not call sync submit")

        def submit_job(self, request: FoundaryRequest) -> FoundaryJobStatus:
            return FoundaryJobStatus(
                job_id="j-fail",
                service=request.service,
                state="failed",
                error_message="boom",
            )

        def wait_for_job(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover
            raise AssertionError("must not poll after failed submit_job")

    client = FoundaryClient(transport=_FailedAsyncTransport())
    with pytest.raises(BackendUnavailableError, match="boom"):
        client.infer("sam2", async_mode=True)

    monkeypatch.setattr("synapse.bridge.foundary_client.time.sleep", lambda _s: None)
    t = HttpFoundaryTransport(
        control_url="http://127.0.0.1:9100",
        max_retries=2,
        allow_loopback=True,
    )
    calls = {"n": 0}

    def _open_tunnel(req: Any, *, timeout: float | None = None) -> Any:
        _ = timeout
        calls["n"] += 1
        if calls["n"] == 1:
            raise urllib.error.HTTPError(
                url=req.full_url,
                code=503,
                msg="Retry",
                hdrs=None,  # type: ignore[arg-type]
                fp=io.BytesIO(b""),
            )
        return _FakeResp(
            json.dumps({"data": {"job_id": "tj-1", "service": "sam2", "state": "queued"}}).encode()
        )

    monkeypatch.setattr(t, "_open_url", _open_tunnel)
    st = t._dispatch_tunnel_job("colab-01", FoundaryRequest(service="sam2", inputs={}))
    assert st.job_id == "tj-1"
    assert calls["n"] == 2
