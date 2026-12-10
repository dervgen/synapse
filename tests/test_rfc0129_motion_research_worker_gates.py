# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Live HTTP serving integration tests for motion_extract & research_only worker gates (PR-207-19).

Verifies PLAN-0207 G207-05, G207-11, and NEG-207-08 over a live ``dervgen_serving`` HTTP server:
- Strict HTTP 503 Fail-Closed with structured ``agent_fix_hint``, ``commercial_allowed``,
  ``license_id``, and ``compliance_tier`` when weights or real workers are absent across
  ``motion_extract``, ``hy_motion_1_0``, ``hy_motion_1_0_lite``, ``smirk``, and ``hamer``.
- Strict HTTP 503 rejection when an upstream worker returns ``is_mock=True`` (zero fake-green).
- Real local subprocess worker bridge for ``motion_extract`` (GVHMR) preserving full kinematics:
  root translation, joint rotations, root/joint linear velocities, joint angular velocities,
  foot contacts, and timestamps.
- Real local subprocess worker bridges for ``hy_motion_1_0``, ``hy_motion_1_0_lite``, ``smirk``,
  and ``hamer`` preserving o6dp/SMPL/FLAME/MANO parameters and exact ``research_only`` SPDX tags.
"""

from __future__ import annotations

import http.client
import json
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.schemas import decode_ndarray, encode_ndarray
from dervgen_serving.server import create_http_server
from synapse.models.profiles import ARKIT52_NAMES

_EXPECTED_RESEARCH_LICENSES: dict[str, str] = {
    "motion_extract": "NonCommercial-Research",
    "hy_motion_1_0": "Tencent-HY-Motion-1.0-Community",
    "hy_motion_1_0_lite": "Tencent-HY-Motion-1.0-Community",
    "smirk": "FLAME-NonCommercial",
    "hamer": "MANO-NonCommercial",
}


@contextmanager
def _live_serving_http(
    cas_dir: Path,
    *,
    allow_mock: bool = False,
    gpu_profile: str = "colab-l4",
) -> Iterator[tuple[str, int]]:
    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=cas_dir,
        allow_mock=allow_mock,
        gpu_profile=gpu_profile,
    )
    host, port = server.server_address[:2]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield str(host), int(port)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5.0)


def _post_json(
    host: str, port: int, path: str, payload: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    conn = http.client.HTTPConnection(host, port, timeout=30.0)
    try:
        body = json.dumps(payload).encode("utf-8")
        conn.request("POST", path, body=body, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        return int(resp.status), json.loads(raw)
    finally:
        conn.close()


def _non_commercial_params(service: str) -> dict[str, Any]:
    if service in ("hy_motion_1_0", "hy_motion_1_0_lite"):
        return {
            "commercial_only": False,
            "allow_restricted_community": True,
            "territory": "US",
            "duration_sec": 2.0,
            "return_format": "kinematics",
        }
    return {"allow_non_commercial": True, "commercial_only": False}


def _minimal_inputs(service: str, cas_dir: Path) -> dict[str, Any]:
    if service in ("hy_motion_1_0", "hy_motion_1_0_lite"):
        return {"prompt": "person walks steadily forward"}
    if service == "motion_extract":
        vid = cas_dir / "inputs" / "clip.npy"
        vid.parent.mkdir(parents=True, exist_ok=True)
        if not vid.exists():
            np.save(vid, np.full((6, 32, 32, 3), 120, dtype=np.uint8))
        return {"video_path": str(vid)}
    frames = np.full((4, 32, 32, 3), 128, dtype=np.uint8)
    return {"frames": encode_ndarray(frames)}


def _write_worker_script(path: Path, body: str) -> str:
    path.write_text(body, encoding="utf-8")
    return f"{sys.executable} {path}"


# ---------------------------------------------------------------------------
# 1. Missing Weights / Missing Worker -> Strict HTTP 503 with Structured Metadata
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("service", list(_EXPECTED_RESEARCH_LICENSES.keys()))
def test_live_http_503_fail_closed_when_weights_and_worker_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service: str,
) -> None:
    """All 5 motion/research services return HTTP 503 with hint, commercial_allowed, license_id."""
    for var in (
        "DERVGEN_RECON_WORKER_GVHMR",
        "DERVGEN_RECON_WORKER_MOTION_EXTRACT",
        "DERVGEN_RECON_WORKER_HY_MOTION",
        "DERVGEN_RECON_WORKER_HY_MOTION_LITE",
        "DERVGEN_RECON_WORKER_SMIRK",
        "DERVGEN_RECON_WORKER_HAMER",
    ):
        monkeypatch.delenv(var, raising=False)

    cas_dir = tmp_path / "empty_cas"
    cas_dir.mkdir(parents=True, exist_ok=True)
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        status, body = _post_json(
            host,
            port,
            f"/v1/{service}",
            {
                "inputs": _minimal_inputs(service, cas_dir),
                "params": _non_commercial_params(service),
            },
        )
    assert status == 503, f"Expected HTTP 503 for {service}, got {status}: {body}"
    assert body["status"] == "error"
    assert body["error_code"] in {
        "ERR_MODEL_WEIGHTS_INVALID",
        "ERR_REAL_3D_RUNTIME_UNAVAILABLE",
        "ERR_WORKER_UNAVAILABLE",
    }
    assert isinstance(body.get("agent_fix_hint"), str) and len(body["agent_fix_hint"].strip()) > 10
    assert body["commercial_allowed"] is False
    assert body["license_id"] == _EXPECTED_RESEARCH_LICENSES[service]
    assert body["compliance_tier"] == "research_only"


@pytest.mark.parametrize("service", list(_EXPECTED_RESEARCH_LICENSES.keys()))
def test_live_http_403_commercial_firewall_blocks_research_services(
    tmp_path: Path,
    service: str,
) -> None:
    """Commercial-only requests to research_only services are blocked with HTTP 403."""
    cas_dir = tmp_path / "cas_403"
    cas_dir.mkdir(parents=True, exist_ok=True)
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        status, body = _post_json(
            host,
            port,
            f"/v1/{service}",
            {
                "inputs": _minimal_inputs(service, cas_dir),
                "params": {"commercial_only": True},
            },
        )
    assert status == 403, f"Expected HTTP 403 for {service}, got {status}: {body}"
    assert body["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
    assert body["commercial_allowed"] is False


# ---------------------------------------------------------------------------
# 2. Real GVHMR Local Worker Harness -> Full Kinematics Preservation & is_mock Rejection
# ---------------------------------------------------------------------------


_GVHMR_WORKER_CODE = """
import json, math, sys
from pathlib import Path
import numpy as np
from synapse.mocap.motion_extract import SMPL22_JOINT_NAMES, SMPL22_PARENTS, SMPL22_REST_LOCAL_POSITIONS_M, forward_kinematics_positions
from synapse.mocap.types import MocapKinematics

req = json.loads(sys.stdin.read())
emit_mock = bool(int(sys.argv[1])) if len(sys.argv) > 1 else False
t_count = max(6, int(req["num_frames"]))
fps = float(req.get("fps") or 30.0)
dt = 1.0 / fps
j_count = len(SMPL22_JOINT_NAMES)
rest = np.asarray(SMPL22_REST_LOCAL_POSITIONS_M, dtype=np.float32)

# Analytical kinematics: constant forward velocity vz=1.2 m/s, pelvis yaw rate wy=0.5 rad/s
times = np.arange(t_count, dtype=np.float64) * dt
root_t = np.zeros((t_count, 3), dtype=np.float32)
root_t[:, 1] = 0.94
root_t[:, 2] = (1.2 * times).astype(np.float32)

rots = np.zeros((t_count, j_count, 4), dtype=np.float32)
rots[..., 3] = 1.0
for i, sec in enumerate(times.tolist()):
    half = 0.5 * (0.5 * sec)
    rots[i, 0] = np.array([0.0, math.sin(half), 0.0, math.cos(half)], dtype=np.float32)
    half_knee = 0.5 * (0.3 * math.sin(2.0 * math.pi * sec))
    rots[i, 4] = np.array([math.sin(half_knee), 0.0, 0.0, math.cos(half_knee)], dtype=np.float32)

world_pos = forward_kinematics_positions(root_t, rots, SMPL22_PARENTS, rest)
contacts = np.zeros((t_count, 2), dtype=np.float32)
contacts[0::2, 0] = 1.0
contacts[1::2, 1] = 1.0

kin = MocapKinematics(
    frame_count=t_count,
    joint_names=list(SMPL22_JOINT_NAMES),
    joint_positions=world_pos,
    foot_contacts=contacts,
    joint_rotations_xyzw=rots,
    root_translations=root_t,
    parent_indices=list(SMPL22_PARENTS),
    rest_local_positions=rest,
    fps=fps,
    skeleton_convention="smpl22",
)
out_npz = Path(req["output_motion_npz"])
kin.to_npz(out_npz)
out_cam = Path(req["output_camera_json"])
out_cam.write_text(json.dumps({"frame_count": t_count, "intrinsics": {"fx": 500.0, "fy": 500.0, "cx": 16.0, "cy": 16.0}, "extrinsics": []}), encoding="utf-8")
print(json.dumps({"motion_npz": str(out_npz), "camera_json": str(out_cam), "is_mock": emit_mock, "telemetry": {"backend": "gvhmr_local_harness", "is_mock": emit_mock}}))
"""


def test_live_http_motion_extract_real_worker_preserves_full_kinematics_and_rejects_mock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live HTTP /v1/motion_extract preserves full GVHMR kinematics and rejects is_mock=True."""
    cas_dir = tmp_path / "cas_gvhmr"
    cas_dir.mkdir(parents=True, exist_ok=True)
    worker_py = tmp_path / "gvhmr_harness.py"
    worker_py.write_text(_GVHMR_WORKER_CODE, encoding="utf-8")

    # 1. Real non-mock worker -> HTTP 200 with full kinematic tensors
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", f"{sys.executable} {worker_py} 0")
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        status, body = _post_json(
            host,
            port,
            "/v1/motion_extract",
            {
                "inputs": _minimal_inputs("motion_extract", cas_dir),
                "params": {
                    "allow_non_commercial": True,
                    "commercial_only": False,
                    "fps": 30.0,
                    "apply_zero_slip_ik": False,
                },
            },
        )
    assert status == 200, f"Unexpected status {status}: {body}"
    out = body["outputs"]
    assert out["is_mock"] is False
    assert out["weights_loaded"] is True
    assert out["commercial_allowed"] is False
    assert out["license_id"] == "NonCommercial-Research"
    assert out["compliance_tier"] == "research_only"
    assert out["research_only"] is True
    assert out["frame_count"] == 6
    assert out["fps"] == pytest.approx(30.0)

    ts = decode_ndarray(out["timestamps"])
    rt = decode_ndarray(out["root_translation"])
    rv = decode_ndarray(out["root_linear_velocity"])
    rots = decode_ndarray(out["joint_rotations"])
    pos = decode_ndarray(out["joint_positions"])
    jv = decode_ndarray(out["joint_velocities"])
    av = decode_ndarray(out["joint_angular_velocities"])
    fc = decode_ndarray(out["foot_contacts"])

    assert ts.shape == (6,)
    assert np.allclose(ts, np.arange(6, dtype=np.float32) / 30.0, atol=1e-5)
    assert rt.shape == (6, 3)
    assert rv.shape == (6, 3)
    assert np.allclose(rv[:, 2], 1.2, atol=1e-3)
    assert rots.shape == (6, 22, 4)
    assert pos.shape == (6, 22, 3)
    assert jv.shape == (6, 22, 3)
    assert av.shape == (6, 22, 3)
    # Pelvis (joint 0) yaw angular velocity must match analytical 0.5 rad/s around Y-axis
    assert np.allclose(av[:, 0, 1], 0.5, atol=1e-2)
    assert fc.shape == (6, 2)
    assert float(np.sum(fc)) == pytest.approx(6.0)

    # 2. Upstream worker returning is_mock=True -> strictly rejected with HTTP 503 (NEG-207-08)
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", f"{sys.executable} {worker_py} 1")
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        status_m, body_m = _post_json(
            host,
            port,
            "/v1/motion_extract",
            {
                "inputs": _minimal_inputs("motion_extract", cas_dir),
                "params": {"allow_non_commercial": True, "commercial_only": False, "fps": 30.0},
            },
        )
    assert status_m == 503, f"Mock GVHMR worker must be rejected with 503, got {status_m}: {body_m}"
    assert body_m["error_code"] == "ERR_WORKER_UNAVAILABLE"
    assert body_m["commercial_allowed"] is False
    assert body_m["license_id"] == "NonCommercial-Research"


# ---------------------------------------------------------------------------
# 3. Real Local Worker Harnesses for hy_motion_1_0[_lite], smirk, hamer + is_mock Rejection
# ---------------------------------------------------------------------------


_HYMOTION_WORKER_CODE = """
import argparse, json, sys
from pathlib import Path
from dervgen_serving.schemas import encode_ndarray
from synapse.mocap.hymotion_codec import build_synthetic_o6dp_walk_fixture

p = argparse.ArgumentParser()
p.add_argument("--request", required=True)
p.add_argument("--response", required=True)
p.add_argument("--emit-mock", type=int, default=0)
args = p.parse_args()
req = json.loads(Path(args.request).read_text(encoding="utf-8"))
arr = build_synthetic_o6dp_walk_fixture(num_frames=int(req["num_frames"]))
out = {
    "o6dp": encode_ndarray(arr),
    "inference_backend": "isolated_worker_" + str(req["service"]),
    "is_mock": bool(args.emit_mock),
}
Path(args.response).write_text(json.dumps(out), encoding="utf-8")
"""


@pytest.mark.parametrize(
    ("service", "env_var"),
    [
        ("hy_motion_1_0", "DERVGEN_RECON_WORKER_HY_MOTION"),
        ("hy_motion_1_0_lite", "DERVGEN_RECON_WORKER_HY_MOTION_LITE"),
    ],
)
def test_live_http_hymotion_real_worker_and_mock_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    service: str,
    env_var: str,
) -> None:
    """Live HTTP /v1/hy_motion_1_0[_lite] preserves exact community SPDX and rejects is_mock=True."""
    cas_dir = tmp_path / f"cas_{service}"
    cas_dir.mkdir(parents=True, exist_ok=True)
    worker_py = tmp_path / f"{service}_worker.py"
    worker_py.write_text(_HYMOTION_WORKER_CODE, encoding="utf-8")

    monkeypatch.setenv(env_var, f"{sys.executable} {worker_py} --emit-mock 0")
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        status, body = _post_json(
            host,
            port,
            f"/v1/{service}",
            {
                "inputs": _minimal_inputs(service, cas_dir),
                "params": _non_commercial_params(service),
            },
        )
    assert status == 200, f"Expected 200 for {service}, got {status}: {body}"
    out = body["outputs"]
    assert out["is_mock"] is False
    assert out["weights_loaded"] is True
    assert out["commercial_allowed"] is False
    assert out["research_only"] is True
    assert out["compliance_tier"] == "research_only"
    assert out["license_id"] == "Tencent-HY-Motion-1.0-Community"
    assert decode_ndarray(out["o6dp"]).shape == (60, 201)
    assert decode_ndarray(out["joint_positions"]).shape == (60, 22, 3)

    # Upstream worker returning is_mock=True must be rejected with HTTP 503
    monkeypatch.setenv(env_var, f"{sys.executable} {worker_py} --emit-mock 1")
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        status_m, body_m = _post_json(
            host,
            port,
            f"/v1/{service}",
            {
                "inputs": _minimal_inputs(service, cas_dir),
                "params": _non_commercial_params(service),
            },
        )
    assert status_m == 503, f"Mock {service} worker must fail with 503, got {status_m}: {body_m}"
    assert body_m["error_code"] == "ERR_WORKER_UNAVAILABLE"
    assert body_m["license_id"] == "Tencent-HY-Motion-1.0-Community"
    assert body_m["commercial_allowed"] is False


_SMIRK_WORKER_CODE = """
import json, sys
import numpy as np
from dervgen_serving.schemas import decode_ndarray, encode_ndarray

req = json.loads(sys.stdin.read())
emit_mock = bool(int(sys.argv[1])) if len(sys.argv) > 1 else False
frames = decode_ndarray(req["inputs"]["frames"])
t = int(frames.shape[0])
rng = np.random.default_rng(2026)
out = {
    "arkit52_weights": encode_ndarray(rng.uniform(0.05, 0.75, size=(t, 52)).astype(np.float32)),
    "jaw_pose": encode_ndarray(rng.uniform(-0.2, 0.4, size=(t, 3)).astype(np.float32)),
    "gaze_direction": encode_ndarray(np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (t, 1))),
    "flame_expression": encode_ndarray(rng.normal(0.0, 0.5, size=(t, 50)).astype(np.float32)),
    "flame_shape": encode_ndarray(rng.normal(0.0, 0.3, size=(100,)).astype(np.float32)),
    "flame_pose": encode_ndarray(rng.normal(0.0, 0.1, size=(t, 6)).astype(np.float32)),
    "inference_backend": "isolated_worker_smirk_flame",
    "is_mock": emit_mock,
}
print(json.dumps(out))
"""

_HAMER_WORKER_CODE = """
import json, sys
import numpy as np
from dervgen_serving.schemas import decode_ndarray, encode_ndarray

req = json.loads(sys.stdin.read())
emit_mock = bool(int(sys.argv[1])) if len(sys.argv) > 1 else False
frames = decode_ndarray(req["inputs"]["frames"])
t = int(frames.shape[0])
rng = np.random.default_rng(2027)
out = {
    "left_hand_joints": encode_ndarray(rng.uniform(-0.3, 0.3, size=(t, 15, 3)).astype(np.float32)),
    "right_hand_joints": encode_ndarray(rng.uniform(-0.3, 0.3, size=(t, 15, 3)).astype(np.float32)),
    "hand_confidence": encode_ndarray(np.full((t, 2), 0.96, dtype=np.float32)),
    "mano_pose": encode_ndarray(rng.normal(0.0, 0.25, size=(t, 2, 45)).astype(np.float32)),
    "mano_betas": encode_ndarray(rng.normal(0.0, 0.2, size=(2, 10)).astype(np.float32)),
    "inference_backend": "isolated_worker_hamer_mano",
    "is_mock": emit_mock,
}
print(json.dumps(out))
"""


def test_live_http_smirk_and_hamer_real_workers_and_mock_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live HTTP /v1/smirk & /v1/hamer preserve FLAME/MANO tensors, research_only tags, and reject mock."""
    cas_dir = tmp_path / "cas_smirk_hamer"
    cas_dir.mkdir(parents=True, exist_ok=True)
    smirk_py = tmp_path / "smirk_harness.py"
    hamer_py = tmp_path / "hamer_harness.py"
    smirk_py.write_text(_SMIRK_WORKER_CODE, encoding="utf-8")
    hamer_py.write_text(_HAMER_WORKER_CODE, encoding="utf-8")

    # 1. Real SMIRK (FLAME) worker -> HTTP 200
    monkeypatch.setenv("DERVGEN_RECON_WORKER_SMIRK", f"{sys.executable} {smirk_py} 0")
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        st_s, body_s = _post_json(
            host,
            port,
            "/v1/smirk",
            {
                "inputs": _minimal_inputs("smirk", cas_dir),
                "params": _non_commercial_params("smirk"),
            },
        )
    assert st_s == 200, f"SMIRK worker failed: {st_s} {body_s}"
    out_s = body_s["outputs"]
    assert out_s["is_mock"] is False
    assert out_s["weights_loaded"] is True
    assert out_s["commercial_allowed"] is False
    assert out_s["research_only"] is True
    assert out_s["compliance_tier"] == "research_only"
    assert out_s["license_id"] == "FLAME-NonCommercial"
    assert out_s["blendshape_names"] == list(ARKIT52_NAMES)
    assert decode_ndarray(out_s["arkit52_weights"]).shape == (4, 52)
    assert decode_ndarray(out_s["flame_expression"]).shape == (4, 50)
    assert decode_ndarray(out_s["flame_shape"]).shape == (100,)
    assert decode_ndarray(out_s["flame_pose"]).shape == (4, 6)

    # 2. Mock SMIRK worker -> HTTP 503 fail-closed
    monkeypatch.setenv("DERVGEN_RECON_WORKER_SMIRK", f"{sys.executable} {smirk_py} 1")
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        st_sm, body_sm = _post_json(
            host,
            port,
            "/v1/smirk",
            {
                "inputs": _minimal_inputs("smirk", cas_dir),
                "params": _non_commercial_params("smirk"),
            },
        )
    assert st_sm == 503
    assert body_sm["error_code"] == "ERR_WORKER_UNAVAILABLE"
    assert body_sm["license_id"] == "FLAME-NonCommercial"
    assert body_sm["commercial_allowed"] is False

    # 3. Real HaMeR (MANO) worker -> HTTP 200
    monkeypatch.setenv("DERVGEN_RECON_WORKER_HAMER", f"{sys.executable} {hamer_py} 0")
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        st_h, body_h = _post_json(
            host,
            port,
            "/v1/hamer",
            {
                "inputs": _minimal_inputs("hamer", cas_dir),
                "params": _non_commercial_params("hamer"),
            },
        )
    assert st_h == 200, f"HaMeR worker failed: {st_h} {body_h}"
    out_h = body_h["outputs"]
    assert out_h["is_mock"] is False
    assert out_h["weights_loaded"] is True
    assert out_h["commercial_allowed"] is False
    assert out_h["research_only"] is True
    assert out_h["compliance_tier"] == "research_only"
    assert out_h["license_id"] == "MANO-NonCommercial"
    assert decode_ndarray(out_h["left_hand_joints"]).shape == (4, 15, 3)
    assert decode_ndarray(out_h["right_hand_joints"]).shape == (4, 15, 3)
    assert decode_ndarray(out_h["mano_pose"]).shape == (4, 2, 45)
    assert decode_ndarray(out_h["mano_betas"]).shape == (2, 10)

    # 4. Mock HaMeR worker -> HTTP 503 fail-closed
    monkeypatch.setenv("DERVGEN_RECON_WORKER_HAMER", f"{sys.executable} {hamer_py} 1")
    with _live_serving_http(cas_dir, allow_mock=False) as (host, port):
        st_hm, body_hm = _post_json(
            host,
            port,
            "/v1/hamer",
            {
                "inputs": _minimal_inputs("hamer", cas_dir),
                "params": _non_commercial_params("hamer"),
            },
        )
    assert st_hm == 503
    assert body_hm["error_code"] == "ERR_WORKER_UNAVAILABLE"
    assert body_hm["license_id"] == "MANO-NonCommercial"
    assert body_hm["commercial_allowed"] is False
