# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Comprehensive verification suite for PLAN-0207 PR-207-07 (RFC 0129 v1.3 / synapse).

Covers:
- Split-Plane /v1/face_morph_edit registration & zero Node forgekit-mcp subprocess (NEG-207-04)
- Real incremental Transfer-Encoding: chunked NDJSON streaming (proving intermediate stage arrives
  BEFORE final stage executes)
- Eyewear 8-16 px dilation + 2D cast-shadow/nose-pad pre-inpainting
- Eyebrow decoupling modes (preserve_target / extract_style_from_photo / shave)
- Lower-face ROI chroma + multi-orientation Gabor beard_density_mask estimator
- Route A (gnm_v3) GnmHeadModel.forward_vertices() + FrozenRegionGuard <= 0.05 mm + 2K bake
- Route B (generic) equal-topology ARAP/FFD + trellis2 < 18 GB VRAM Fail-Closed rejection
- Honest missing-weight HTTP 503 Fail-Closed with agent_fix_hint (NEG-207-08)
- R129-07 fixes: MotionExtractAdapter kinematics, _BaseHyMotionAdapter.license_id,
  face_landmark_ba MediaPipe Tasks FaceLandmarker 478->68 + ARKit52,
  _human_rig CINEMA_FULL_BODY_SKELETON_SPEC + eyewear/contact_lens slots,
  and workenv/google-colab/models.json weight registration.
"""

from __future__ import annotations

import base64
import hashlib
import http.client
import io
import json
import subprocess
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from dervgen_serving._face_morph_helpers import (
    MP478_TO_IBUG68_INDICES,
    FrozenRegionGuard,
    decouple_eyebrow_skin_mask,
    deocclude_eyewear_2d,
    estimate_beard_density_gabor,
    project_mediapipe_478_to_68,
)
from dervgen_serving.adapters import (
    FaceLandmarkBaAdapter,
    MotionExtractAdapter,
    build_default_adapters,
)
from dervgen_serving.face_morph_edit import (
    FACE_MORPH_EDIT_STAGES,
    FaceMorphEditAdapter,
)
from dervgen_serving.hymotion_adapter import (
    HyMotion1Adapter,
    HyMotion1LiteAdapter,
    _BaseHyMotionAdapter,
)
from dervgen_serving.schemas import SERVING_SERVICES, decode_ndarray
from dervgen_serving.server import ServingEngine, create_http_server
from PIL import Image
from synapse.bridge.foundary_client import CANONICAL_FOUNDARY_SERVICE_NAMES
from synapse.mocap.types import MocapKinematics
from synapse.models.profiles import ARKIT52_NAMES
from synapse.recon._human_rig import (
    CINEMA_FULL_BODY_SKELETON_SPEC,
    HUMANOID_SKELETON_SPEC,
    WEARABLE_SLOT_DEFAULTS,
    build_cinema_full_body_skeleton,
    build_default_humanoid_skeleton,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_face_png_b64(
    size: int = 96,
    *,
    with_glasses: bool = False,
    with_beard: bool = False,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Synthesize a deterministic face RGB image + 19-class CelebAMask-HQ parsing mask."""
    rng = np.random.default_rng(12345)
    rgb = np.full((size, size, 3), [0.15, 0.16, 0.18], dtype=np.float32)
    pm = np.zeros((size, size), dtype=np.uint8)

    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size * 0.5, size * 0.5
    face_oval = ((yy - cy) / (size * 0.38)) ** 2 + ((xx - cx) / (size * 0.30)) ** 2 <= 1.0
    pm[face_oval] = 1  # skin
    rgb[face_oval] = np.array([0.74, 0.58, 0.48], dtype=np.float32)

    # Eyebrows (2=l_brow, 3=r_brow)
    l_brow = (
        (yy >= int(size * 0.30))
        & (yy <= int(size * 0.35))
        & (xx >= int(size * 0.28))
        & (xx <= int(size * 0.44))
    )
    r_brow = (
        (yy >= int(size * 0.30))
        & (yy <= int(size * 0.35))
        & (xx >= int(size * 0.56))
        & (xx <= int(size * 0.72))
    )
    pm[l_brow] = 2
    pm[r_brow] = 3
    rgb[l_brow | r_brow] = np.array([0.16, 0.12, 0.10], dtype=np.float32)

    # Eyes (4=l_eye, 5=r_eye) and nose (10)
    l_eye = (
        (yy >= int(size * 0.38))
        & (yy <= int(size * 0.43))
        & (xx >= int(size * 0.31))
        & (xx <= int(size * 0.43))
    )
    r_eye = (
        (yy >= int(size * 0.38))
        & (yy <= int(size * 0.43))
        & (xx >= int(size * 0.57))
        & (xx <= int(size * 0.69))
    )
    pm[l_eye] = 4
    pm[r_eye] = 5
    rgb[l_eye | r_eye] = np.array([0.22, 0.20, 0.18], dtype=np.float32)
    nose = (
        (yy >= int(size * 0.42))
        & (yy <= int(size * 0.58))
        & (xx >= int(size * 0.46))
        & (xx <= int(size * 0.54))
    )
    pm[nose] = 10

    if with_glasses:
        # Dark black eyewear frame (eye_g = 6) + cast shadow halo around frame
        frame = (
            (yy >= int(size * 0.36))
            & (yy <= int(size * 0.46))
            & (xx >= int(size * 0.26))
            & (xx <= int(size * 0.74))
            & (~(l_eye | r_eye))
        )
        pm[frame] = 6
        rgb[frame] = np.array([0.05, 0.05, 0.06], dtype=np.float32)
        shadow = (
            (yy >= int(size * 0.46))
            & (yy <= int(size * 0.51))
            & (xx >= int(size * 0.26))
            & (xx <= int(size * 0.74))
            & face_oval
        )
        rgb[shadow] = np.array([0.30, 0.22, 0.19], dtype=np.float32)

    if with_beard:
        # Lower-face dark stubble + high-frequency checkerboard/stripe energy
        lower = face_oval & (yy >= int(size * 0.60)) & (yy <= int(size * 0.85))
        hf = ((yy % 2) ^ (xx % 2)).astype(np.float32) * 0.22
        noise = rng.uniform(-0.08, 0.08, size=(size, size)).astype(np.float32)
        rgb[lower, 0] = np.clip(0.32 + hf[lower] + noise[lower], 0.05, 0.95)
        rgb[lower, 1] = np.clip(0.28 + hf[lower] + noise[lower], 0.05, 0.95)
        rgb[lower, 2] = np.clip(0.30 + hf[lower] + noise[lower], 0.05, 0.95)

    img_u8 = np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(img_u8, mode="RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, rgb, pm


def _make_fake_landmarks_478() -> np.ndarray:
    """Create deterministic 478 normalized face landmarks."""
    t = np.linspace(0.0, 2.0 * np.pi, 478, dtype=np.float32)
    x = 0.5 + 0.22 * np.cos(t)
    y = 0.5 + 0.28 * np.sin(t)
    z = 0.02 * np.cos(2.0 * t)
    return np.stack([x, y, z], axis=-1).astype(np.float32)


class _StubGnmHeadModel:
    """Minimal deterministic GnmHeadModel test fixture with forward_vertices()."""

    identity_dim: int = 32
    expression_dim: int = 16

    def __init__(self, n_verts: int = 120) -> None:
        theta = np.linspace(0.0, 2.0 * np.pi, n_verts, dtype=np.float32)
        y = np.linspace(-0.12, 0.12, n_verts, dtype=np.float32)
        self._template = np.stack([0.09 * np.cos(theta), y, 0.08 * np.sin(theta)], axis=-1).astype(
            np.float32
        )
        rng = np.random.default_rng(7)
        self._basis = rng.normal(0.0, 0.008, size=(n_verts, 3, self.identity_dim)).astype(
            np.float32
        )
        self._ears = np.abs(self._template[:, 0]) >= 0.08
        self._neck = self._template[:, 1] <= -0.10
        self._mouth = (np.abs(self._template[:, 0]) < 0.02) & (
            np.abs(self._template[:, 1] + 0.03) < 0.015
        )

    def vertex_group_mask(self, name: str) -> np.ndarray:
        if name in ("ears", "ear_l", "ear_r"):
            return self._ears.copy()
        if name in ("neck", "neck_seam"):
            return self._neck.copy()
        if name in ("inner_mouth", "mouth_interior"):
            return self._mouth.copy()
        return np.zeros((self._template.shape[0],), dtype=bool)

    def forward_vertices(
        self,
        identity: np.ndarray | None = None,
        expression: np.ndarray | None = None,
    ) -> np.ndarray:
        _ = expression
        if identity is None:
            return self._template.copy()
        id_vec = np.asarray(identity, dtype=np.float32)[: self.identity_dim]
        delta = np.tensordot(self._basis, id_vec, axes=([2], [0]))
        return (self._template + delta).astype(np.float32)

    forward = forward_vertices


# ---------------------------------------------------------------------------
# 1. Registration, Split-Plane Zero Node Subprocess (NEG-207-04), Route A + Bake
# ---------------------------------------------------------------------------


def test_face_morph_edit_registration_and_zero_node_subprocess(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NEG-207-04: face_morph_edit runs pure Python/CUDA with ZERO Node/forgekit-mcp subprocesses."""
    assert "face_morph_edit" in SERVING_SERVICES
    assert "face_morph_edit" in CANONICAL_FOUNDARY_SERVICE_NAMES

    adapters = build_default_adapters(cas_dir=tmp_path / "cas", allow_mock=False)
    assert "face_morph_edit" in adapters
    adp = adapters["face_morph_edit"]
    assert isinstance(adp, FaceMorphEditAdapter)
    assert adp.commercial_allowed is True
    assert adp.license_id == "Apache-2.0"
    assert float(adp.meta.min_vram_gb) == 6.0

    # Static AST/source verification: zero forgekit-mcp or mcp_executor import
    fme_src = (_REPO_ROOT / "python/dervgen_serving/face_morph_edit.py").read_text(encoding="utf-8")
    assert "mcp_executor" not in fme_src
    assert "LiveForgeKitMcpExecutor" not in fme_src

    # Runtime verification: fail immediately if ANY subprocess is spawned during face_morph_edit
    def _forbid_subprocess(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"NEG-207-04 violation: subprocess spawned: {args} {kwargs}")

    monkeypatch.setattr(subprocess, "Popen", _forbid_subprocess)
    monkeypatch.setattr(subprocess, "run", _forbid_subprocess)

    img_b64, _rgb, pm = _make_face_png_b64(96, with_glasses=True, with_beard=True)
    gnm_stub = _StubGnmHeadModel(n_verts=120)
    stages_seen: list[tuple[str, int]] = []
    adp_fixture = FaceMorphEditAdapter(
        cas_dir=tmp_path / "cas",
        allow_mock=False,
        _test_fixture_override={
            "landmarks_478": _make_fake_landmarks_478(),
            "parsing_mask": pm,
            "gnm_model": gnm_stub,
        },
    )

    out = adp_fixture.infer(
        {"image_b64": img_b64},
        {
            "topology": "gnm_v3",
            "prompt": "sharper jawline, natural cheeks",
            "max_frozen_disp_mm": 5.0,  # Intentionally > 0.05 -> must be clamped <= 0.05 mm!
            "remove_eyewear_occlusion": True,
            "preserve_eyebrows_mode": "extract_style_from_photo",
            "preserve_beard_mode": "match_stubble_density",
            "texture_resolution": 64,
        },
        progress_callback=lambda stage, pct, _meta: stages_seen.append((stage, pct)),
    )

    assert [s for s, _ in stages_seen] == list(FACE_MORPH_EDIT_STAGES)
    assert out["commercial_allowed"] is True
    assert out["license_id"] == "Apache-2.0"
    assert out["node_subprocess_invoked"] is False
    assert out["is_mock"] is False

    report = out["omni_diff_report"]
    assert report["route"] == "route_a_gnm_v3"
    assert report["requires_rebind"] is False
    assert report["commercial_allowed"] is True
    assert report["license_id"] == "Apache-2.0"
    assert report["max_frozen_disp_mm_budget"] <= 0.05
    assert report["frozen_vertex_max_disp_mm"] <= 0.05
    assert report["frozen_gate_passed"] is True
    assert report["frozen_vertex_count"] > 0
    assert report["eyewear_deocclusion"]["inpainted_pixel_count"] > 0
    assert report["eyebrow_style"]["mode"] == "extract_style_from_photo"
    assert report["beard_density"]["density_score"] > 0.0

    # Verify delta_positions_b64 and PNG textures decode cleanly and match SHA-256 manifest
    delta_raw = base64.b64decode(out["delta_positions_b64"])
    delta_arr = np.frombuffer(delta_raw, dtype="<f4").reshape(-1, 3)
    assert delta_arr.shape == (120, 3)
    assert hashlib.sha256(delta_raw).hexdigest() == report["sha256"]["delta_positions"]
    for key, sha_key in (
        ("albedo_png_b64", "albedo_png"),
        ("normal_png_b64", "normal_png"),
        ("roughness_png_b64", "roughness_png"),
    ):
        raw_png = base64.b64decode(out[key])
        assert hashlib.sha256(raw_png).hexdigest() == report["sha256"][sha_key]
        img = Image.open(io.BytesIO(raw_png))
        assert img.size == (64, 64)


# ---------------------------------------------------------------------------
# 2. Real Incremental Transfer-Encoding: chunked NDJSON Streaming
# ---------------------------------------------------------------------------


def test_real_incremental_chunked_ndjson_streaming_before_completion(tmp_path: Path) -> None:
    """Prove intermediate NDJSON chunk arrives at HTTP client BEFORE final stage executes."""
    gate = threading.Event()
    stage1_emitted = threading.Event()

    class _GatedStreamingAdapter(FaceMorphEditAdapter):
        def infer(
            self,
            inputs: dict[str, Any],
            params: dict[str, Any] | None = None,
            *,
            progress_callback: Any = None,
        ) -> dict[str, Any]:
            eff = dict(params or {})
            cb = progress_callback or eff.pop("_progress_callback", None)
            if callable(cb):
                cb("parsing", 20, {"step": 1})
            stage1_emitted.set()
            # Block worker thread until client proves it ALREADY received parsing chunk!
            assert gate.wait(timeout=5.0), "Client never received incremental chunk before gate!"
            if callable(cb):
                cb("deocclusion", 40, {"step": 2})
                cb("gnm_fit", 65, {"step": 3})
                cb("bake", 85, {"step": 4})
                cb("package", 100, {"step": 5})
            return {"ok": True, "commercial_allowed": True, "license_id": "Apache-2.0"}

    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    adapter = _GatedStreamingAdapter(cas_dir=cas_dir, allow_mock=False)
    server = create_http_server(
        host="127.0.0.1",
        port=0,
        cas_dir=cas_dir,
        adapters={"face_morph_edit": adapter},
    )
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        port = server.server_address[1]
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        body = json.dumps({"inputs": {}, "params": {}}).encode("utf-8")
        conn.request(
            "POST",
            "/v1/face_morph_edit/jobs?stream=ndjson",
            body=body,
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        assert "chunked" in (resp.getheader("Transfer-Encoding") or "").lower()
        assert "application/x-ndjson" in (resp.getheader("Content-Type") or "").lower()

        # Read first two incremental chunks WHILE worker is still blocked on `gate`!
        received: list[dict[str, Any]] = []
        while len(received) < 2:
            raw_line = resp.readline()
            assert raw_line, "Stream ended prematurely before incremental chunks arrived"
            received.append(json.loads(raw_line.decode("utf-8")))

        assert received[0]["stage"] == "queued"
        assert received[1]["stage"] == "parsing"
        assert received[1]["pct"] == 20
        assert not gate.is_set()

        # Release gate so remaining stages flush incrementally
        gate.set()
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            received.append(json.loads(raw_line.decode("utf-8")))

        stages = [ev["stage"] for ev in received]
        assert stages == [
            "queued",
            "parsing",
            "deocclusion",
            "gnm_fit",
            "bake",
            "package",
            "completed",
        ]
        assert received[-1]["outputs"]["ok"] is True
        conn.close()
    finally:
        gate.set()
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------------------
# 3. Eyewear Dilation/Deocclusion + Eyebrow Decoupling + Gabor Beard Mask
# ---------------------------------------------------------------------------


def test_eyewear_deocclusion_eyebrow_modes_and_gabor_beard_estimator() -> None:
    """Verify eye_g 8-16px dilation/shadow inpaint, brow decoupling, and Gabor beard mask."""
    _, rgb_glasses, pm_glasses = _make_face_png_b64(96, with_glasses=True, with_beard=False)
    _, rgb_beard, pm_beard = _make_face_png_b64(96, with_glasses=False, with_beard=True)
    _, rgb_clean, pm_clean = _make_face_png_b64(96, with_glasses=False, with_beard=False)

    # Eyewear dilation clamped [8, 16] and reduces cast-shadow residual
    deoccl = deocclude_eyewear_2d(
        rgb_glasses, pm_glasses, dilate_px=4, remove_eyewear_occlusion=True
    )
    assert deoccl["dilate_px"] == 8  # clamped from 4 -> 8
    assert deoccl["inpainted_pixel_count"] > int(np.sum(pm_glasses == 6))
    assert deoccl["shadow_residual_after"] < deoccl["shadow_residual_before"]

    deoccl_off = deocclude_eyewear_2d(rgb_glasses, pm_glasses, remove_eyewear_occlusion=False)
    assert deoccl_off["inpainted_pixel_count"] == 0

    # Eyebrow decoupling modes
    b_keep = decouple_eyebrow_skin_mask(
        rgb_clean, pm_clean, preserve_eyebrows_mode="preserve_target"
    )
    brow_pixels = np.isin(pm_clean, [2, 3])
    assert float(np.max(b_keep["bake_skin_mask"][brow_pixels])) == 0.0
    assert b_keep["eyebrow_style"]["brows_excluded_from_skin_bake"] is True

    b_shave = decouple_eyebrow_skin_mask(rgb_clean, pm_clean, preserve_eyebrows_mode="shave")
    assert float(np.mean(b_shave["bake_skin_mask"][brow_pixels])) == 1.0
    assert b_shave["eyebrow_style"]["brows_excluded_from_skin_bake"] is False
    # Shaved brow area becomes noticeably lighter (closer to skin)
    assert float(np.mean(b_shave["image_rgb"][brow_pixels])) > float(
        np.mean(rgb_clean[brow_pixels])
    )

    # Gabor beard density mask distinguishes bearded vs clean-shaven lower face
    beard_on = estimate_beard_density_gabor(
        rgb_beard, pm_beard, preserve_beard_mode="match_stubble_density"
    )
    beard_off = estimate_beard_density_gabor(
        rgb_clean, pm_clean, preserve_beard_mode="preserve_target"
    )
    assert beard_on["beard_density_mask"].shape == pm_beard.shape
    assert float(np.min(beard_on["beard_density_mask"])) >= 0.0
    assert float(np.max(beard_on["beard_density_mask"])) <= 1.0
    assert (
        beard_on["beard_density"]["density_score"]
        > beard_off["beard_density"]["density_score"] + 0.15
    )
    assert (
        beard_on["beard_density"]["gabor_hf_energy"] > beard_off["beard_density"]["gabor_hf_energy"]
    )


# ---------------------------------------------------------------------------
# 4. FrozenRegionGuard <= 0.05 mm, Route B < 18 GB Rejection, Missing-Weight 503
# ---------------------------------------------------------------------------


def test_frozen_region_guard_and_route_b_vram_and_missing_weights_503(tmp_path: Path) -> None:
    """Verify FrozenRegionGuard <=0.05mm, trellis2 <18GB T4 rejection, and NEG-207-08 503."""
    # FrozenRegionGuard strictly clamps budget <= 0.05 mm and zeroes frozen vertices
    gnm_stub = _StubGnmHeadModel(n_verts=120)
    verts = gnm_stub.forward_vertices()
    huge_delta = np.full_like(verts, 0.02, dtype=np.float32)  # 20 mm everywhere
    guard = FrozenRegionGuard(max_frozen_disp_mm=1.0)
    assert guard.max_frozen_disp_mm == 0.05
    clamped_delta, frep = guard.apply(verts, huge_delta, gnm_model=gnm_stub)
    assert frep["frozen_vertex_max_disp_mm"] <= 0.05
    assert frep["frozen_gate_passed"] is True
    assert (
        float(np.max(np.linalg.norm(clamped_delta[gnm_stub.vertex_group_mask("ears")], axis=-1)))
        == 0.0
    )

    # Route B equal-topology generic morph works without remeshing
    cas_dir = tmp_path / "cas"
    cas_dir.mkdir()
    img_b64, _rgb, pm = _make_face_png_b64(64)
    verts_b64 = base64.b64encode(np.ascontiguousarray(verts, dtype="<f4").tobytes()).decode("ascii")
    adp = FaceMorphEditAdapter(
        cas_dir=cas_dir,
        allow_mock=False,
        _test_fixture_override={
            "landmarks_478": _make_fake_landmarks_478(),
            "parsing_mask": pm,
        },
    )
    out_b = adp.infer(
        {"image_b64": img_b64, "base_vertices_b64": verts_b64},
        {
            "topology": "generic",
            "allow_remesh": False,
            "texture_resolution": 64,
        },
    )
    assert out_b["omni_diff_report"]["route"] == "route_b_generic_equal_topo"
    assert out_b["omni_diff_report"]["requires_rebind"] is False
    assert out_b["omni_diff_report"]["frozen_vertex_max_disp_mm"] <= 0.05

    # Route B allow_remesh=True on 16 GB T4 (< 18 GB) MUST Fail-Closed with HTTP 503!
    engine_t4 = ServingEngine(cas_dir=cas_dir, allow_mock=True, gpu_profile="t4")
    try:
        code_t4, resp_t4 = engine_t4.infer(
            "face_morph_edit",
            {
                "inputs": {"image_b64": img_b64, "base_vertices_b64": verts_b64},
                "params": {"topology": "generic", "allow_remesh": True},
            },
        )
        assert code_t4 == 503
        assert resp_t4["error_code"] == "ERR_INSUFFICIENT_VRAM"
        assert "18.0 GB" in resp_t4["error_message"]

        # NEG-207-08: Missing real weights with NO fixture override MUST return HTTP 503
        # with actionable agent_fix_hint — even when engine allow_mock=True!
        code_503, resp_503 = engine_t4.infer(
            "face_morph_edit",
            {
                "inputs": {"image_b64": img_b64},
                "params": {"topology": "gnm_v3"},
            },
        )
        assert code_503 == 503
        assert resp_503.get("agent_fix_hint")
        assert "gnm_head.npz" in resp_503["error_message"]
    finally:
        engine_t4.close()


# ---------------------------------------------------------------------------
# 5. R129-07 Bug Fixes: MotionExtract, HyMotion SPDX, FaceLandmarkBa, Rig, models.json
# ---------------------------------------------------------------------------


def test_motion_extract_adapter_returns_real_kinematics(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MotionExtractAdapter preserves joint_rotations, joint_positions, and root_translation."""
    cas_dir = tmp_path / "cas"
    vid = cas_dir / "inputs" / "clip.mp4"
    vid.parent.mkdir(parents=True)
    vid.write_bytes(b"mp4-stub")
    monkeypatch.setenv("DERVGEN_RECON_WORKER_GVHMR", "/bin/true")

    t_frames, n_joints = 5, 3
    rot_expected = np.tile(
        np.array([0.0, 0.1, 0.0, 0.995], dtype=np.float32), (t_frames, n_joints, 1)
    )
    pos_expected = (
        np.arange(t_frames * n_joints * 3, dtype=np.float32).reshape(t_frames, n_joints, 3) * 0.01
    )
    rt_expected = np.arange(t_frames * 3, dtype=np.float32).reshape(t_frames, 3) * 0.05
    fake_kin = MocapKinematics(
        frame_count=t_frames,
        joint_names=["pelvis", "l_foot", "r_foot"],
        joint_positions=pos_expected,
        foot_contacts=np.ones((t_frames, 2), dtype=np.float32),
        joint_rotations_xyzw=rot_expected,
        root_translations=rt_expected,
        parent_indices=[-1, 0, 0],
        fps=30.0,
        skeleton_convention="smplx_65",
    )

    monkeypatch.setattr(
        "synapse.mocap.motion_extract.extract_video_motion",
        lambda *_a, **_kw: SimpleNamespace(kinematics=fake_kin),
    )

    adp = MotionExtractAdapter(cas_dir=cas_dir, allow_mock=False, allow_non_commercial=True)
    out = adp.infer(
        {"video_path": str(vid)}, {"commercial_only": False, "allow_non_commercial": True}
    )
    assert out["is_mock"] is False
    assert out["weights_loaded"] is True
    np.testing.assert_allclose(
        decode_ndarray(out["joint_rotations"], dtype=np.float32), rot_expected
    )
    np.testing.assert_allclose(
        decode_ndarray(out["joint_positions"], dtype=np.float32), pos_expected
    )
    np.testing.assert_allclose(
        decode_ndarray(out["root_translation"], dtype=np.float32), rt_expected
    )


def test_hymotion_adapter_explicit_license_id_and_non_commercial() -> None:
    """_BaseHyMotionAdapter explicitly sets Tencent-HY-Motion-1.0-Community (never Apache-2.0)."""
    assert _BaseHyMotionAdapter.license_id == "Tencent-HY-Motion-1.0-Community"
    assert _BaseHyMotionAdapter.commercial_allowed is False
    assert HyMotion1Adapter.license_id == "Tencent-HY-Motion-1.0-Community"
    assert HyMotion1LiteAdapter.license_id == "Tencent-HY-Motion-1.0-Community"
    assert HyMotion1Adapter.commercial_allowed is False
    assert HyMotion1LiteAdapter.commercial_allowed is False


def test_face_landmark_ba_uses_mediapipe_tasks_478_to_68_and_arkit52(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """face_landmark_ba uses MediaPipe Tasks FaceLandmarker (not mp.solutions.face_mesh)."""
    # Verify deterministic 478 -> 68 projection helper
    pts_478 = _make_fake_landmarks_478()
    pts_68 = project_mediapipe_478_to_68(pts_478)
    assert len(MP478_TO_IBUG68_INDICES) == 68
    assert pts_68.shape == (68, 3)
    np.testing.assert_allclose(pts_68[0], pts_478[MP478_TO_IBUG68_INDICES[0]])

    # Verify FaceLandmarkBaAdapter no longer references deprecated mp.solutions.face_mesh
    for rel in (
        "python/dervgen_serving/adapters.py",
        "python/dervgen_serving/_adapters/embed_registry.py",
    ):
        assert "solutions.face_mesh" not in (_REPO_ROOT / rel).read_text(encoding="utf-8")

    cas_dir = tmp_path / "cas"
    task_file = cas_dir / "face_landmark_ba" / "face_landmarker.task"
    task_file.parent.mkdir(parents=True)
    task_file.write_bytes(b"task-bytes")
    img_path = cas_dir / "inputs" / "ref.png"
    img_path.parent.mkdir(parents=True)
    Image.new("RGB", (64, 64), (160, 120, 100)).save(img_path)

    class _FakeLandmarker:
        @classmethod
        def create_from_options(cls, _options: Any) -> _FakeLandmarker:
            return cls()

        def detect(self, _img: Any) -> Any:
            lms = [SimpleNamespace(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in pts_478]
            bs = [
                SimpleNamespace(category_name="mouthSmileLeft", score=0.72),
                SimpleNamespace(category_name="eyeBlinkLeft", score=0.15),
            ]
            return SimpleNamespace(face_landmarks=[lms], face_blendshapes=[bs])

        def close(self) -> None:
            return None

    fake_mp = types.ModuleType("mediapipe")
    fake_mp.ImageFormat = SimpleNamespace(SRGB=1)  # type: ignore[attr-defined]
    fake_mp.Image = lambda image_format, data: (image_format, data)  # type: ignore[attr-defined]
    fake_tasks_py = types.ModuleType("mediapipe.tasks.python")
    fake_tasks_py.BaseOptions = lambda model_asset_path: SimpleNamespace(  # type: ignore[attr-defined]
        model_asset_path=model_asset_path
    )
    fake_vision = types.ModuleType("mediapipe.tasks.python.vision")
    fake_vision.FaceLandmarker = _FakeLandmarker  # type: ignore[attr-defined]
    fake_vision.FaceLandmarkerOptions = lambda **kw: SimpleNamespace(**kw)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mp)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks", types.ModuleType("mediapipe.tasks"))
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python", fake_tasks_py)
    monkeypatch.setitem(sys.modules, "mediapipe.tasks.python.vision", fake_vision)

    adp = FaceLandmarkBaAdapter(cas_dir=cas_dir, allow_mock=False)
    out = adp.infer({"image_uri": str(img_path)}, {})
    assert out["inference_backend"] == "mediapipe_face_landmarker"
    assert len(out["landmarks_478"]) == 478
    assert len(out["landmarks_68"]) == 68
    assert set(out["arkit52_blendshapes"].keys()) == set(ARKIT52_NAMES)
    assert out["arkit52_blendshapes"]["mouthSmileLeft"] == pytest.approx(0.72)
    assert out["arkit52_blendshapes"]["eyeBlinkLeft"] == pytest.approx(0.15)


def test_human_rig_cinema_full_body_bones_and_eyewear_slots() -> None:
    """HUMANOID_SKELETON_SPEC stays 65 bones; CINEMA_FULL_BODY_SKELETON_SPEC adds eyelids/tongue/5-toes."""
    assert len(HUMANOID_SKELETON_SPEC) == 65
    assert len(build_default_humanoid_skeleton()) == 65
    assert len(CINEMA_FULL_BODY_SKELETON_SPEC) == 103
    assert CINEMA_FULL_BODY_SKELETON_SPEC[:65] == HUMANOID_SKELETON_SPEC

    cinema_joints = build_cinema_full_body_skeleton()
    names = [j["name"] for j in cinema_joints]
    assert len(names) == len(set(names)), "Duplicate bone names in CINEMA_FULL_BODY_SKELETON_SPEC"
    # Verify acyclic parent indices
    for idx, j in enumerate(cinema_joints):
        assert j["parent_index"] < idx

    for required_bone in (
        "eyelid_upper_l",
        "eyelid_upper_r",
        "eyelid_lower_l",
        "eyelid_lower_r",
        "tongue_01",
        "tongue_02",
        "tongue_03",
        "tongue_04",
        "toe_hallux_01_l",
        "toe_pinky_03_l",
        "toe_hallux_01_r",
        "toe_pinky_03_r",
    ):
        assert required_bone in names

    # Verify WEARABLE_SLOT_DEFAULTS eyewear & contact_lens slots
    for slot in ("headwear", "eyewear", "contact_lens_left", "contact_lens_right"):
        assert slot in WEARABLE_SLOT_DEFAULTS


def test_colab_models_json_registers_rfc0129_weights() -> None:
    """synapse/workenv/google-colab/models.json registers gnm_head.npz (SHA256), sam2.1, dinov2, face_landmarker."""
    models_path = _REPO_ROOT / "workenv/google-colab/models.json"
    data = json.loads(models_path.read_text(encoding="utf-8"))
    by_id = {m.get("id"): m for m in data["required_models"] if m.get("id")}

    assert "gnm_head.npz" in by_id
    assert (
        by_id["gnm_head.npz"]["sha256"]
        == "61d78bbfb4ad8e0b38495804a4caef3214d3df00f8c3f68761e63b41ce3747eb"
    )
    assert by_id["gnm_head.npz"]["license"] == "Apache-2.0"
    assert by_id["gnm_head.npz"]["commercial_allowed"] is True

    for mid in ("sam2.1_hiera_large", "dinov2_vitb14", "face_landmarker.task"):
        assert mid in by_id, f"Missing required RFC 0129 model {mid!r} in models.json"
        assert by_id[mid]["license"] == "Apache-2.0"
        assert by_id[mid]["commercial_allowed"] is True
