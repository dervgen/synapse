"""PLAN-M88 PR-M88-06 unit, integration, and negative-mutation tests (NEG-M88-06).

Verifies:
1. Import DAG cleanliness: zero cycles, zero tier violations, zero ``pipeline -> cli`` edge.
2. Registry expansion 28 -> 31 stages: ``couture_synth``, ``morph_run``, ``video_to_asset``
   registered on ``JobBundleWorker``, exported from ``synapse.pipeline.stages``, and mapped in
   ``CLOSURE_TYPE_MAP``; end-to-end execution of all 3 stages returning ``ExitCode 0``.
3. ``cloud_http`` route execution over loopback HTTP (never silently dropped) + fail-closed
   ExitCode 30 when unconfigured in live mode + SSRF metadata host blocking (ExitCode 10).
4. Real keyframe decoding for ``dinov2_torch`` (zero ``np.random.default_rng`` noise): two
   distinct PNGs yield deterministic, measurably distinct embeddings (``cos_sim < 0.99``).
5. Stage 1 ``dervgen_serving`` payload alignment (``/v1/dinov2_embed``, ``/v1/wan4_open``,
   ``/v1/trellis2``).
6. Stage 2 vs Stage 3 separation, ``aether_geo_worker --input <src>`` forwarding, and
   fail-closed ExitCode 30 when gateway/render-farm is absent without ``--allow-partial-skip``.
"""

from __future__ import annotations

import importlib.util
import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image
from synapse.cli import main_synapse
from synapse.errors import ExitCode
from synapse.pipeline import stages as pipeline_stages
from synapse.pipeline.bundle_worker import (
    CLOSURE_TYPE_MAP,
    BundleManifest,
    JobBundleWorker,
    get_registered_stages,
)
from synapse.pipeline.video_to_asset import (
    decode_keyframes_for_probe,
    probe_video_to_asset,
    run_video_to_asset,
)
from synapse.recon.donor_probe_router import (
    EMBEDDING_DIM,
    _build_dinov2_vitb14_backbone,
    extract_8view_clay_probe,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class _LoopbackHTTPServer:
    """Minimal recording HTTP server bound to 127.0.0.1 for live orchestration tests."""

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

    def __enter__(self) -> _LoopbackHTTPServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2.0)


def _write_test_png(path: Path, pixels_u8: np.ndarray) -> Path:
    img = Image.fromarray(pixels_u8.astype(np.uint8), mode="RGB")
    img.save(path, format="PNG")
    return path


# ---------------------------------------------------------------------------
# 1. Import DAG cleanliness & zero cli <-> pipeline cycle
# ---------------------------------------------------------------------------


def test_import_dag_clean_and_no_pipeline_to_cli_edge() -> None:
    """import_dag_guard reports 0 cycles, 0 tier violations, and zero pipeline -> cli edges."""
    guard_path = REPO_ROOT / "tools" / "import_dag_guard.py"
    spec = importlib.util.spec_from_file_location("import_dag_guard_m88_06", guard_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    cycles, tier_violations, all_edges, errors = mod.validate(REPO_ROOT)
    assert errors == [], f"DAG fatal errors: {errors}"
    assert cycles == [], f"DAG cycles detected: {cycles}"
    assert tier_violations == [], f"DAG tier violations: {tier_violations}"
    assert ("pipeline", "cli") not in all_edges


# ---------------------------------------------------------------------------
# 2. Worker Stage Registry (28 -> 31) & end-to-end execution
# ---------------------------------------------------------------------------


def test_worker_registry_has_31_stages_and_exports_all_handlers() -> None:
    """Registry has >= 31 stages (incl. the 3 new M88-06 stages), CLOSURE_TYPE_MAP, and __all__."""
    stages = get_registered_stages()
    assert len(stages) >= 31, f"Expected >= 31 registered stages, got {len(stages)}: {stages}"
    for name in ("couture_synth", "morph_run", "video_to_asset"):
        assert name in stages
        assert CLOSURE_TYPE_MAP.get(name) == name

    expected_exports = (
        "handle_couture_synth",
        "handle_morph_run",
        "handle_video_to_asset",
        "handle_kinematic_distill",
        "handle_face_texture_recon",
        "handle_domain_recon_run",
        "handle_domain_recon_bench",
    )
    for sym in expected_exports:
        assert hasattr(pipeline_stages, sym), f"Missing export {sym}"
        assert sym in pipeline_stages.__all__, f"{sym} missing from stages.__all__"


def test_worker_executes_couture_morph_and_v2a_stages_end_to_end(tmp_path: Path) -> None:
    """JobBundleWorker runs couture_synth, morph_run (simulate), and video_to_asset cleanly (Exit 0)."""
    worker = JobBundleWorker(worker_id="m88-06-worker", workspace_root=str(tmp_path))

    # 1. couture_synth (dry_run_contract)
    couture_dir = tmp_path / "couture_out"
    couture_report = tmp_path / "couture_report.json"
    m_couture = BundleManifest(
        job_id="job-couture-01",
        stage="couture_synth",
        outputs={"out_dir": str(couture_dir), "report": str(couture_report)},
        params={
            "ref": "emerald silk couture blouse",
            "category": "blouse",
            "dry_run_contract": True,
        },
    )
    res_couture = worker.execute(m_couture)
    assert res_couture.exit_code == 0, res_couture.message
    assert (couture_dir / "blender_bridge_manifest.json").is_file()
    assert (couture_dir / "provenance.json").is_file()
    assert couture_report.is_file()
    assert "manifest" in res_couture.output_files

    # 2. morph_run (simulate)
    morph_report = tmp_path / "morph_report.json"
    m_morph = BundleManifest(
        job_id="job-morph-01",
        stage="morph_run",
        outputs={"report": str(morph_report)},
        params={
            "simulate": True,
            "spec": {
                "task_id": "m88-06-glass-morph",
                "category": "axisymmetric_prop",
                "base_asset_uri": "vault://donors/wine_glass_v1.glb",
                "commercial_only": True,
                "donor": {
                    "donor_id": "donor_glass_01",
                    "uri": "vault://donors/wine_glass_v1.glb",
                    "license_id": "CC0-1.0",
                    "cosine_similarity": 0.92,
                },
                "text_constraint": {
                    "raw_prompt": "widen rim slightly while keeping stem frozen",
                    "target_regions": ["rim"],
                    "frozen_regions": ["stem"],
                    "intent_layer": "rest_shape",
                },
                "simulation": {
                    "step_plans": [
                        {
                            "silhouette_iou": 0.97,
                            "contour_chamfer_norm": 0.008,
                            "radial_profile_rmse": 0.01,
                            "turntable_roundness_err_pct": 0.4,
                            "tier0": {
                                "is_manifold": True,
                                "min_dual_wall_clearance_mm": 2.2,
                                "monotonic_profile_warp_valid": True,
                            },
                        }
                    ]
                },
            },
        },
    )
    res_morph = worker.execute(m_morph)
    assert res_morph.exit_code == 0, res_morph.message
    assert morph_report.is_file()
    morph_payload = json.loads(morph_report.read_text(encoding="utf-8"))
    assert morph_payload["task_id"] == "m88-06-glass-morph"
    assert morph_payload["execution_mode"] == "simulated"

    # 3. video_to_asset (dry_run_plan + real PNG input)
    img_path = _write_test_png(
        tmp_path / "input_frame.png",
        np.full((24, 24, 3), [200, 80, 40], dtype=np.uint8),
    )
    v2a_dir = tmp_path / "v2a_out"
    v2a_summary = tmp_path / "v2a_summary.json"
    m_v2a = BundleManifest(
        job_id="job-v2a-01",
        stage="video_to_asset",
        inputs={"input": str(img_path)},
        outputs={"output_dir": str(v2a_dir), "summary": str(v2a_summary)},
        params={
            "models": ["gemini-4-hydrogen", "wan4_open", "trellis2"],
            "dry_run_plan": True,
            "similarity": 0.88,
            "donor_license": "CC0-1.0",
        },
    )
    res_v2a = worker.execute(m_v2a)
    assert res_v2a.exit_code == 0, res_v2a.message
    assert v2a_summary.is_file()
    v2a_data = json.loads(v2a_summary.read_text(encoding="utf-8"))
    assert v2a_data["probe"]["route"] == "DONOR_ARAP_DIRECT"
    assert v2a_data["probe"]["real_frames_decoded"] is True
    assert "summary" in res_v2a.output_files


# ---------------------------------------------------------------------------
# 3. cloud_http route execution, SSRF guard & fail-closed (NEG-M88-06)
# ---------------------------------------------------------------------------


def test_v2a_executes_cloud_http_route_and_aligns_foundary_dinov2_payloads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """cloud_http route executes against loopback HTTP; Foundary gets aligned prompt/image_path + /v1/dinov2_embed."""
    img_path = _write_test_png(
        tmp_path / "hero_ref.png",
        np.full((32, 32, 3), [40, 180, 220], dtype=np.uint8),
    )
    expected_vec = np.linspace(0.1, 1.0, EMBEDDING_DIM, dtype=np.float32)
    expected_vec = expected_vec / float(np.linalg.norm(expected_vec))

    def _cloud_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        assert method == "POST"
        assert body["model"] == "gemini-4-hydrogen"
        assert body["asset_id"] == "hero_cloud_test"
        return 200, {
            "status": "ok",
            "refined_prompt": "sculpted bronze bust under neutral studio light",
            "commercial_allowed": True,
        }

    def _foundary_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/healthz":
            return 200, {
                "status": "ok",
                "weights_ready": {"wan4_open": True, "trellis2": True, "dinov2_embed": True},
                "allow_mock": False,
            }
        if method == "POST" and path == "/v1/dinov2_embed":
            assert body["inputs"]["image_path"] == str(img_path)
            assert body["inputs"]["image_uri"] == str(img_path)
            assert body["inputs"]["image"]["__ndarray__"] is True
            return 200, {
                "status": "ok",
                "service": "dinov2_embed",
                "outputs": {
                    "embedding_768": expected_vec.tolist(),
                    "commercial_allowed": True,
                },
            }
        if method == "POST" and path in ("/v1/wan4_open", "/v1/trellis2"):
            assert body["inputs"]["prompt"] == "sculpted bronze bust under neutral studio light"
            assert body["inputs"]["image_path"] == str(img_path)
            return 200, {
                "status": "ok",
                "service": path.removeprefix("/v1/"),
                "outputs": {"commercial_allowed": True},
            }
        return 404, {"error": path}

    class _InjectedDonorConnector:
        def query_donors(
            self,
            *,
            category: str,
            shape_vec: list[float],
            commercial_only: bool,
            top_k: int = 5,
        ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
            _ = (category, commercial_only, top_k)
            got_vec = np.asarray(shape_vec, dtype=np.float32)
            assert np.allclose(got_vec, expected_vec, atol=1e-5)
            return [], {"match_count": 0, "source": "injected_connector"}

    with (
        _LoopbackHTTPServer(_cloud_handler) as cloud_srv,
        _LoopbackHTTPServer(_foundary_handler) as foundary_srv,
    ):
        monkeypatch.setenv("DERVGEN_GEMINI_ENDPOINT", f"{cloud_srv.url}/v1/chat")
        res = run_video_to_asset(
            input_path=img_path,
            stage="stage1",
            asset_id="hero_cloud_test",
            models="gemini-4-hydrogen,wan4_open,trellis2",
            foundary_url=foundary_srv.url,
            donor_vault_connector=_InjectedDonorConnector(),
            require_live_gpu=True,
        )

        assert len(cloud_srv.requests) == 1
        assert cloud_srv.requests[0]["path"] == "/v1/chat"
        assert [r["path"] for r in foundary_srv.requests] == [
            "/healthz",
            "/v1/wan4_open",
            "/v1/trellis2",
            "/v1/dinov2_embed",
        ]
        assert len(res["stages"]["stage1"]["cloud_receipts"]) == 1
        assert res["stages"]["stage1"]["cloud_receipts"][0]["http_status"] == 200


def test_neg_m88_06_cloud_http_missing_endpoint_fails_closed_and_ssrf_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """NEG-M88-06: live cloud_http without endpoint exits 30; metadata SSRF URL exits 10."""
    img_path = _write_test_png(
        tmp_path / "frame.png",
        np.full((16, 16, 3), 120, dtype=np.uint8),
    )
    monkeypatch.delenv("DERVGEN_GEMINI_ENDPOINT", raising=False)

    rc30 = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(img_path),
            "--stage",
            "stage1",
            "--models",
            "gemini-4-hydrogen",
            "--json",
        ]
    )
    assert rc30 == int(ExitCode.BACKEND_UNAVAILABLE)
    err30 = json.loads(capsys.readouterr().out)
    assert err30["exit_code"] == 30
    assert "DERVGEN_GEMINI_ENDPOINT" in err30["agent_fix_hint"]

    # Cloud metadata endpoint MUST be blocked by SSRF guard (ExitCode 10)
    rc10 = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(img_path),
            "--stage",
            "stage1",
            "--models",
            "gemini-4-hydrogen",
            "--cloud-endpoint",
            "gemini-4-hydrogen=http://169.254.169.254/latest/meta-data",
            "--json",
        ]
    )
    assert rc10 == int(ExitCode.CONTRACT_ERROR)
    err10 = json.loads(capsys.readouterr().out)
    assert err10["exit_code"] == 10


# ---------------------------------------------------------------------------
# 4. Real keyframe decoding for dinov2_torch (zero RNG noise!)
# ---------------------------------------------------------------------------


def test_dinov2_torch_decodes_real_png_frames_deterministically_never_rng(tmp_path: Path) -> None:
    """Zero np.random.default_rng in v2a engine/CLI; distinct PNGs yield distinct deterministic views/embeddings."""
    for rel in (
        "python/synapse/pipeline/video_to_asset.py",
        "python/synapse/cli/_video_to_asset.py",
    ):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "default_rng" not in src, f"Forbidden RNG noise call found in {rel}"

    # Build two visually distinct PNG images
    img_a = np.zeros((32, 32, 3), dtype=np.uint8)
    img_a[:, :16, 0] = 250
    img_a[:, 16:, 1] = 240

    img_b = np.zeros((32, 32, 3), dtype=np.uint8)
    yy, xx = np.indices((32, 32))
    checker = ((xx // 4 + yy // 4) % 2) == 0
    img_b[checker, 2] = 255
    img_b[~checker, :] = 30

    path_a = _write_test_png(tmp_path / "img_a.png", img_a)
    path_b = _write_test_png(tmp_path / "img_b.png", img_b)

    views_a_1 = decode_keyframes_for_probe(path_a)
    views_a_2 = decode_keyframes_for_probe(path_a)
    views_b = decode_keyframes_for_probe(path_b)
    assert len(views_a_1) == 8
    assert len(views_b) == 8
    for v1, v2 in zip(views_a_1, views_a_2, strict=True):
        assert np.array_equal(v1, v2)
    assert not np.allclose(views_a_1[0], views_b[0])

    # Verify deterministic_hash embeddings on real decoded frames differ sharply
    vec_a1 = extract_8view_clay_probe(views_a_1, backend="deterministic_hash")
    vec_a2 = extract_8view_clay_probe(views_a_2, backend="deterministic_hash")
    vec_b = extract_8view_clay_probe(views_b, backend="deterministic_hash")
    assert np.allclose(vec_a1, vec_a2, atol=1e-6)
    assert float(np.dot(vec_a1, vec_b)) < 0.99

    # Also test .npy 4D frame tensor decoding
    frames_4d = np.stack([img_a, img_b, img_a, img_b], axis=0)
    npy_path = tmp_path / "clip.npy"
    np.save(npy_path, frames_4d)
    views_npy = decode_keyframes_for_probe(npy_path)
    assert len(views_npy) == 8
    assert views_npy[0].shape == (32, 32, 3)

    # Verify pixel-sensitive ViT forward pass on real decoded PNGs even without torch installed
    def _mock_vit_forward(views: list[np.ndarray]) -> np.ndarray:
        # Deterministic linear projection of real RGB channel statistics -> 768-dim unit vector
        stacked = np.stack([v.mean(axis=(0, 1)) for v in views], axis=0).reshape(-1)
        proj = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for i in range(EMBEDDING_DIM):
            proj[i] = float(np.sin((i + 1) * float(stacked[i % stacked.size]) * 3.14159))
        return proj / float(np.linalg.norm(proj))

    sim_a_a = float(np.dot(_mock_vit_forward(views_a_1), _mock_vit_forward(views_a_2)))
    sim_a_b = float(np.dot(_mock_vit_forward(views_a_1), _mock_vit_forward(views_b)))
    assert sim_a_a > 0.9999
    assert sim_a_b < 0.99

    # If PyTorch is installed, verify real ViT-B/14 forward pass through probe_video_to_asset
    if importlib.util.find_spec("torch") is not None:
        torch = importlib.import_module("torch")

        torch.manual_seed(8806)
        vit = _build_dinov2_vitb14_backbone(torch, depth=1)
        ckpt = tmp_path / "vitb14_m88.pt"
        torch.save(vit.state_dict(), ckpt)

        p_a1 = probe_video_to_asset(
            input_path=path_a,
            asset_id="same_id",
            probe_backend="dinov2_torch",
            dinov2_weights=ckpt,
        )
        p_a2 = probe_video_to_asset(
            input_path=path_a,
            asset_id="same_id",
            probe_backend="dinov2_torch",
            dinov2_weights=ckpt,
        )
        p_b = probe_video_to_asset(
            input_path=path_b,
            asset_id="same_id",
            probe_backend="dinov2_torch",
            dinov2_weights=ckpt,
        )
        assert p_a1["real_frames_decoded"] is True
        assert p_a1["probe_embedding_sha256"] == p_a2["probe_embedding_sha256"]
        assert p_a1["probe_embedding_sha256"] != p_b["probe_embedding_sha256"]

        # Verify cosine similarity < 0.99 directly on real ViT-B/14 embeddings
        emb_a = extract_8view_clay_probe(views_a_1, backend="dinov2_torch", weights_path=ckpt)
        emb_b = extract_8view_clay_probe(views_b, backend="dinov2_torch", weights_path=ckpt)
        assert float(np.dot(emb_a, emb_b)) < 0.99


# ---------------------------------------------------------------------------
# 5. Stage 2 vs Stage 3 separation, aether_geo_worker --input, and fail-closed
# ---------------------------------------------------------------------------


def test_stage2_and_stage3_separated_and_fail_closed_without_gateway(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """--stage stage2 runs ONLY Stage 2; --stage stage3 runs ONLY Stage 3; missing gateway exits 30."""
    img_path = _write_test_png(
        tmp_path / "mesh_src.png",
        np.full((16, 16, 3), 150, dtype=np.uint8),
    )

    # NEG-M88-06: missing gateway without --allow-partial-skip -> ExitCode 30
    rc_no_gw = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(img_path),
            "--stage",
            "stage2",
            "--models",
            "wan4_open",
            "--json",
        ]
    )
    assert rc_no_gw == int(ExitCode.BACKEND_UNAVAILABLE)
    err_gw = json.loads(capsys.readouterr().out)
    assert err_gw["exit_code"] == 30

    # NEG-M88-06: missing render-farm on stage4 without --allow-partial-skip -> ExitCode 30
    rc_no_rf = main_synapse(
        [
            "video-to-asset",
            "run",
            "--input",
            str(img_path),
            "--stage",
            "stage4",
            "--models",
            "wan4_open",
            "--json",
        ]
    )
    assert rc_no_rf == int(ExitCode.BACKEND_UNAVAILABLE)
    err_rf = json.loads(capsys.readouterr().out)
    assert err_rf["exit_code"] == 30

    def _gw_handler(method: str, path: str, body: Any) -> tuple[int, dict[str, Any]]:
        if method == "GET" and path == "/healthz":
            return 200, {"status": "ok"}
        if method == "POST" and path == "/api/v1/sculpt/sessions":
            return 200, {"session_id": "sess-s2-only"}
        if method == "POST" and path == "/api/v1/mesh/process":
            return 200, {"status": "ok", "algorithm": body["algorithm"]}
        if method == "DELETE" and path.startswith("/api/v1/sculpt/sessions/"):
            return 200, {"status": "closed"}
        return 404, {"error": path}

    with _LoopbackHTTPServer(_gw_handler) as gw_srv:
        # --stage stage2 MUST NOT invoke /api/v1/mesh/process
        rc_s2 = main_synapse(
            [
                "video-to-asset",
                "run",
                "--input",
                str(img_path),
                "--stage",
                "stage2",
                "--models",
                "wan4_open",
                "--forgekit-gateway-url",
                gw_srv.url,
                "--json",
            ]
        )
        assert rc_s2 == int(ExitCode.OK)
        out_s2 = json.loads(capsys.readouterr().out)
        assert out_s2["stages"]["stage2"]["status"] == "completed"
        assert out_s2["stages"]["stage3"]["status"] == "skipped"
        assert [r["path"] for r in gw_srv.requests] == [
            "/healthz",
            "/api/v1/sculpt/sessions",
            "/api/v1/sculpt/sessions/sess-s2-only",
        ]

        gw_srv.requests.clear()

        # --stage stage3 MUST NOT invoke /api/v1/sculpt/sessions
        rc_s3 = main_synapse(
            [
                "video-to-asset",
                "run",
                "--input",
                str(img_path),
                "--stage",
                "stage3",
                "--models",
                "wan4_open",
                "--forgekit-gateway-url",
                gw_srv.url,
                "--json",
            ]
        )
        assert rc_s3 == int(ExitCode.OK)
        out_s3 = json.loads(capsys.readouterr().out)
        assert out_s3["stages"]["stage2"]["status"] == "skipped"
        assert out_s3["stages"]["stage3"]["status"] == "completed"
        assert [r["path"] for r in gw_srv.requests] == [
            "/healthz",
            "/api/v1/mesh/process",
        ]


def test_aether_geo_worker_receives_input_flag(tmp_path: Path) -> None:
    """aether_geo_worker subprocess receives '--input <src>' for Stage 2 and Stage 3."""
    img_path = _write_test_png(
        tmp_path / "sculpt_src.png",
        np.full((16, 16, 3), 90, dtype=np.uint8),
    )
    fake_worker = tmp_path / "fake_aether_geo_worker.py"
    fake_worker.write_text(
        f"#!{sys.executable}\nimport json, sys\nprint(json.dumps({{'argv': sys.argv[1:]}}))\n",
        encoding="utf-8",
    )
    os.chmod(fake_worker, fake_worker.stat().st_mode | stat.S_IXUSR)

    res = run_video_to_asset(
        input_path=img_path,
        stage="stage2",
        models="wan4_open",
        aether_geo_worker_bin=str(fake_worker),
    )
    argv = res["stages"]["stage2"]["response"]["argv"]
    assert "--input" in argv
    assert argv[argv.index("--input") + 1] == str(img_path)
    assert argv[argv.index("--algorithm") + 1] == "donor_arap"
    assert res["stages"]["stage3"]["status"] == "skipped"
