"""Tests for python/dervgen_serving HTTP server, adapters, CAS, and packaging (PR-125-12)."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving import (
    SERVING_SERVICES,
    WEARABLE_PART_LABELS,
    create_http_server,
    decode_ndarray,
    encode_ndarray,
    resolve_cas_blob,
    verify_blob_sha256,
)
from dervgen_serving.adapters import ServiceWeightsUnavailableError, get_adapter

from scripts.package_serving import verify_sha256sums, write_sha256sums


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    hdrs = dict(headers or {})
    if data is not None:
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return int(resp.status), body, dict(resp.headers.items())
    except urllib.error.HTTPError as err:
        body = json.loads(err.read().decode("utf-8"))
        return int(err.code), body, dict(err.headers.items())


@pytest.fixture
def serving_url(tmp_path: Path) -> Any:
    """Start an isolated local ThreadingHTTPServer with mock adapter outputs."""
    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "cas",
        allow_mock=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_no_custom_dockerfile_in_repo_or_package() -> None:
    """NEG-125-13: Serving package and synapse repo contain zero custom Dockerfiles."""
    repo_root = Path(__file__).resolve().parent.parent
    dockerfiles = [
        p
        for p in repo_root.rglob("Dockerfile*")
        if ".git" not in p.parts and "dist" not in p.parts and ".pytest_tmp" not in p.parts
    ]
    assert dockerfiles == [], f"Unexpected custom Dockerfile(s): {dockerfiles}"


def test_healthz_and_all_five_services_sync(serving_url: str) -> None:
    """G125-09: /healthz and synchronous /v1/{service} routes serve all 5 adapters."""
    code, health, _ = _http_json(f"{serving_url}/healthz")
    assert code == 200
    assert health["status"] == "ok"
    assert set(SERVING_SERVICES).issubset(set(health["services"]))

    # sam2
    code, resp, hdrs = _http_json(
        f"{serving_url}/v1/sam2",
        method="POST",
        payload={"inputs": {"frame_shape": [2, 32, 32, 3]}, "params": {}},
        headers={
            "Idempotency-Key": "k-sam2",
            "traceparent": "00-1234567890abcdef1234567890abcdef-1111222233334444-01",
        },
    )
    assert code == 200
    assert resp["status"] == "ok"
    assert resp["service"] == "sam2"
    assert hdrs.get("traceparent", "").startswith("00-1234567890abcdef")
    masks = decode_ndarray(resp["outputs"]["masks"])
    assert masks.shape == (2, 32, 32)
    assert masks.dtype == np.bool_

    # human_parsing (15 classes including gloves + RoI boxes + DWPose)
    assert len(WEARABLE_PART_LABELS) == 15
    assert WEARABLE_PART_LABELS[14] == "gloves"
    code, hp, _ = _http_json(
        f"{serving_url}/v1/human_parsing",
        method="POST",
        payload={"inputs": {"frame_shape": [2, 64, 48, 3]}, "params": {"return_probs": True}},
    )
    assert code == 200
    assert hp["outputs"]["taxonomy"] == list(WEARABLE_PART_LABELS)
    lmap = decode_ndarray(hp["outputs"]["label_maps"])
    probs = decode_ndarray(hp["outputs"]["class_probabilities"])
    assert lmap.shape == (2, 64, 48)
    assert probs.shape == (2, 15, 64, 48)
    assert "wrist_l" in hp["outputs"]["dwpose_keypoints"]
    assert any(b["label"] == "brooch" for b in hp["outputs"]["roi_boxes"])

    # trellis
    code, tr, _ = _http_json(
        f"{serving_url}/v1/trellis",
        method="POST",
        payload={"inputs": {}, "params": {"topology_hint": "open_surface_allowed"}},
    )
    assert code == 200
    verts = decode_ndarray(tr["outputs"]["vertices"])
    faces = decode_ndarray(tr["outputs"]["faces"])
    assert verts.ndim == 2 and verts.shape[1] == 3 and verts.shape[0] > 50
    assert faces.ndim == 2 and faces.shape[1] == 3
    assert tr["outputs"]["open_surface"] is True

    # wham (Track-R non-commercial: requires explicit allow_non_commercial=True)
    code, wh, _ = _http_json(
        f"{serving_url}/v1/wham",
        method="POST",
        payload={
            "inputs": {"frame_shape": [4, 32, 32, 3]},
            "params": {"fps": 24.0, "allow_non_commercial": True},
        },
    )
    assert code == 200
    jp = decode_ndarray(wh["outputs"]["joint_positions"])
    assert jp.shape == (4, 17, 3)

    # unirig
    code, ur, _ = _http_json(
        f"{serving_url}/v1/unirig",
        method="POST",
        payload={"inputs": {"vertices": encode_ndarray(verts)}},
    )
    assert code == 200
    b_idx = decode_ndarray(ur["outputs"]["bone_indices"])
    b_wt = decode_ndarray(ur["outputs"]["bone_weights"])
    assert b_idx.shape == (verts.shape[0], 4)
    assert np.allclose(np.sum(b_wt, axis=1), 1.0, atol=1e-4)


def test_async_job_lifecycle_and_poll(serving_url: str) -> None:
    """POST /v1/{service}/jobs and poll GET /v1/jobs/{job_id} to completion."""
    code, job, _ = _http_json(
        f"{serving_url}/v1/human_parsing/jobs",
        method="POST",
        payload={"inputs": {"frame_shape": [1, 32, 32, 3]}},
    )
    assert code == 202
    job_id = job["job_id"]
    deadline = time.monotonic() + 5.0
    final_state = job
    while time.monotonic() < deadline:
        pcode, final_state, _ = _http_json(f"{serving_url}/v1/jobs/{job_id}")
        assert pcode == 200
        if final_state["state"] in ("succeeded", "failed"):
            break
        time.sleep(0.02)
    assert final_state["state"] == "succeeded"
    assert final_state["progress"] == pytest.approx(1.0)
    assert "label_maps" in final_state["outputs"]


def test_missing_weights_fails_closed_without_mock(tmp_path: Path) -> None:
    """NEG-125-10: Production server rejects inference cleanly (HTTP 503) if CAS weights are missing."""
    server = create_http_server("127.0.0.1", 0, cas_dir=tmp_path / "empty_cas", allow_mock=False)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_address[1]}"
        code, health, _ = _http_json(f"{base}/healthz")
        assert code == 200
        assert health["weights_ready"]["sam2"] is False

        code, err_body, _ = _http_json(
            f"{base}/v1/sam2",
            method="POST",
            payload={"inputs": {"frame_shape": [1, 16, 16, 3]}},
        )
        assert code == 503
        assert err_body["status"] == "error"
        assert "Weights unavailable" in err_body["error_message"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)

    adp = get_adapter("human_parsing", cas_dir=tmp_path / "empty_cas", allow_mock=False)
    with pytest.raises(ServiceWeightsUnavailableError):
        adp.infer({}, {})


def test_cas_sha256_verification_and_packaging_sums(tmp_path: Path) -> None:
    """Verify CAS SHA-256 verification and SHA256SUMS manifest integrity."""
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    payload = b"dummy-checkpoint-weights"
    digest = hashlib.sha256(payload).hexdigest()
    blob = cas_dir / digest
    blob.write_bytes(payload)

    assert verify_blob_sha256(blob, digest) is True
    assert resolve_cas_blob(cas_dir, digest, verify_digest=True) == blob.resolve()
    assert resolve_cas_blob(cas_dir, "../etc/passwd") is None

    blob.write_bytes(b"corrupted")
    assert verify_blob_sha256(blob, digest) is False
    assert resolve_cas_blob(cas_dir, digest, verify_digest=True) is None

    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    whl = dist_dir / "dervgen_serving-0.1.0-py3-none-any.whl"
    whl.write_bytes(b"wheel-bytes")
    sums = write_sha256sums(dist_dir)
    assert sums.is_file()
    assert verify_sha256sums(dist_dir) == []
    whl.write_bytes(b"tampered")
    assert len(verify_sha256sums(dist_dir)) == 1


def test_publish_pypi_workflow_covers_both_packages() -> None:
    """Verify publish-pypi.yml builds, checks, and publishes both synapse and dervgen-serving."""
    wf_text = (
        Path(__file__).resolve().parent.parent / ".github" / "workflows" / "publish-pypi.yml"
    ).read_text(encoding="utf-8")
    assert "scripts/package_serving.py" in wf_text
    assert "dist/serving" in wf_text
    assert "twine check" in wf_text
    assert "dist/serving/*.whl" in wf_text
