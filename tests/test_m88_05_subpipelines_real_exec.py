"""PR-M88-05 (NEG-M88-05) tests: real HTTP couture-synth, domain_recon_run, and inspect auto-fix/align."""

from __future__ import annotations

import json
import math
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from synapse.cli import main_synapse
from synapse.couture.synth import CoutureSynthConfig, run_couture_synth
from synapse.errors import BackendUnavailableError, ContractValidationError, ExitCode
from synapse.inspect.auto_fix import default_mesh_auto_fix
from synapse.pipeline.bundle_worker import BundleManifest
from synapse.pipeline.stages.inspect import handle_asset_inspect_3d, handle_inspect_refine
from synapse.pipeline.stages.recon import handle_domain_recon_run
from synapse.recon.domains import (
    AssetReconSpec,
    DomainReconContext,
    MetricBoundsM,
    MetricConstraints,
    run_domain_recon_pipeline,
)


def _unused_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _LoopbackJsonServer:
    """Minimal real HTTP loopback server for PR-M88-05 end-to-end tests."""

    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self.requests: list[tuple[str, dict[str, Any]]] = []
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                payload = json.loads(raw.decode("utf-8")) if raw else {}
                parent.requests.append((self.path, payload))
                status, body = parent._responder(self.path, payload)
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(int(status))
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                del format, args

        self._server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self._server.server_port
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> _LoopbackJsonServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()


def _make_matte_grid(size: int = 64, base: float = 0.52) -> list[list[float]]:
    grid: list[list[float]] = []
    for y in range(size):
        row: list[float] = []
        for x in range(size):
            h = ((x * 73856093) ^ (y * 19349663) ^ 42) & 0xFF
            delta = ((h / 255.0) - 0.5) * 0.24
            row.append(round(min(0.95, max(0.08, base + delta)), 4))
        grid.append(row)
    return grid


def _make_specular_grid(size: int = 64, base: float = 0.08) -> list[list[float]]:
    grid: list[list[float]] = []
    for y in range(size):
        row: list[float] = []
        for x in range(size):
            h = ((x * 31) ^ (y * 17) ^ 7) & 0xF
            delta = ((h / 15.0) - 0.5) * 0.02
            row.append(round(min(0.14, max(0.01, base + delta)), 4))
        grid.append(row)
    return grid


def _unit_cube_vf() -> tuple[np.ndarray, np.ndarray]:
    verts = np.array(
        [
            [-0.25, 0.0, -0.25],
            [0.25, 0.0, -0.25],
            [0.25, 0.5, -0.25],
            [-0.25, 0.5, -0.25],
            [-0.25, 0.0, 0.25],
            [0.25, 0.0, 0.25],
            [0.25, 0.5, 0.25],
            [-0.25, 0.5, 0.25],
        ],
        dtype=np.float64,
    )
    # Outward-oriented watertight cube (12 triangles)
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def _write_obj(path: Path, verts: np.ndarray, faces: np.ndarray) -> Path:
    lines = ["# test mesh"]
    for v in verts:
        lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    for f in faces:
        lines.append(f"f {int(f[0]) + 1} {int(f[1]) + 1} {int(f[2]) + 1}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_defective_cube_obj(path: Path) -> Path:
    """Create a watertight cube polluted with 2 degenerate faces + 2 non-manifold fin faces."""
    verts, faces = _unit_cube_vf()
    # Add extra vertices for degenerate collinear triangle and non-manifold fins sharing cube edge (0, 1)
    extra_v = np.array(
        [
            [0.0, 0.0, -0.25],  # v8: midpoint of (v0, v1) -> collinear degenerate tri (0, 8, 1)
            [0.0, -0.3, -0.5],  # v9: fin apex attached to edge (0, 1) -> edge degree becomes 3
            [0.0, -0.2, -0.6],  # v10: second fin apex on edge (0, 1) -> edge degree becomes 4
        ],
        dtype=np.float64,
    )
    all_v = np.vstack([verts, extra_v])
    extra_f = np.array(
        [
            [0, 8, 1],  # degenerate zero-area collinear triangle
            [2, 2, 3],  # degenerate duplicate-vertex triangle
            [0, 1, 9],  # non-manifold fin 1 on edge (0, 1)
            [0, 1, 10],  # non-manifold fin 2 on edge (0, 1)
        ],
        dtype=np.int64,
    )
    all_f = np.vstack([faces, extra_f])
    return _write_obj(path, all_v, all_f)


# ---------------------------------------------------------------------------
# 1. couture-synth real HTTP execution & all-parts microsurface checks
# ---------------------------------------------------------------------------


def test_couture_synth_unreachable_serving_url_fails_closed_exit30(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEG-M88-05: unreachable serving_url MUST raise ExitCode 30, never fake live_inference."""
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    dead_port = _unused_loopback_port()
    out_dir = tmp_path / "unreachable_couture"
    cfg = CoutureSynthConfig(
        category="blouse",
        ref="silk_blouse_ref",
        out_dir=out_dir,
        serving_url=f"http://127.0.0.1:{dead_port}",
        http_timeout_sec=2.0,
    )
    with pytest.raises(BackendUnavailableError) as exc_info:
        run_couture_synth(cfg)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
    assert not (out_dir / "provenance.json").exists()


def test_couture_synth_http_503_and_missing_parts_raise_exit30(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTTP 503 or malformed empty parts payload must fail closed with ExitCode 30."""
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)

    with _LoopbackJsonServer(
        lambda _p, _b: (503, {"status": "error", "error_message": "no gpu"})
    ) as srv:
        with pytest.raises(BackendUnavailableError) as exc_503:
            run_couture_synth(
                CoutureSynthConfig(
                    category="blouse",
                    ref="silk_ref",
                    out_dir=tmp_path / "err_503",
                    serving_url=srv.base_url,
                )
            )
        assert exc_503.value.exit_code == ExitCode.BACKEND_UNAVAILABLE
        assert len(srv.requests) == 1
        assert srv.requests[0][0] == "/v1/couture_synth"

    with _LoopbackJsonServer(
        lambda _p, _b: (200, {"status": "ok", "outputs": {"parts": []}})
    ) as srv:
        with pytest.raises(BackendUnavailableError) as exc_empty:
            run_couture_synth(
                CoutureSynthConfig(
                    category="blouse",
                    ref="silk_ref",
                    out_dir=tmp_path / "err_empty",
                    serving_url=srv.base_url,
                )
            )
        assert exc_empty.value.exit_code == ExitCode.BACKEND_UNAVAILABLE


def test_couture_synth_real_http_loopback_validates_all_parts_and_rejects_bad_part1(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Live HTTP serving call parses all parts and rejects defect on part[1] (not only part[0])."""
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    matte_grid = _make_matte_grid()
    spec_grid = _make_specular_grid()

    def _good_responder(_path: str, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "status": "ok",
            "service": "couture_synth",
            "outputs": {
                "asset_id": "live_blouse_01",
                "is_mock": False,
                "parts": [
                    {
                        "part_id": "silk_shell_live",
                        "wearable_slot": "apparel_mid",
                        "finish_class": "organic_or_fabric_matte",
                        "openpbr": {
                            "coat_weight": 0.0,
                            "roughness_base": 0.42,
                            "metallic": 0.0,
                            "albedo_range_linear": [0.05, 0.84],
                        },
                        "offbody_vertex_count": 15200,
                        "worn_vertex_count": 15200,
                        "roughness_grid": matte_grid,
                        "tangent_normal_hf_energy": 0.055,
                        "mikk_t_space_verified": True,
                    },
                    {
                        "part_id": "pearl_buttons_live",
                        "wearable_slot": "apparel_mid",
                        "finish_class": "optical_or_polished_specular",
                        "openpbr": {
                            "coat_weight": 0.85,
                            "roughness_base": 0.08,
                            "metallic": 0.15,
                            "albedo_range_linear": [0.06, 0.85],
                        },
                        "offbody_vertex_count": 2100,
                        "worn_vertex_count": 2100,
                        "roughness_grid": spec_grid,
                        "tangent_normal_hf_energy": 0.015,
                        "mikk_t_space_verified": True,
                    },
                ],
            },
        }

    with _LoopbackJsonServer(_good_responder) as srv:
        out_dir = tmp_path / "live_ok"
        res = run_couture_synth(
            CoutureSynthConfig(
                category="blouse",
                ref="ivory_silk_blouse",
                out_dir=out_dir,
                serving_url=srv.base_url,
            )
        )
        assert len(srv.requests) == 1
        assert srv.requests[0][0] == "/v1/couture_synth"
        assert res.provenance["execution_mode"] == "live_inference"
        assert res.provenance["serving_endpoint"] == f"{srv.base_url}/v1/couture_synth"
        assert res.microsurface_report["parts_evaluated"] == 2
        assert res.microsurface_report["all_parts_passed"] is True
        assert set(res.microsurface_report["parts"].keys()) == {
            "silk_shell_live",
            "pearl_buttons_live",
        }
        assert res.bridge_manifest["geometry"]["offbody_vertex_count"] == 17300

    # Now make part[1] fail MikkTSpace & specular roughness gate -> MUST fail closed (ContractValidationError)
    def _bad_part1_responder(_path: str, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        status, body = _good_responder(_path, _payload)
        body["outputs"]["parts"][1]["mikk_t_space_verified"] = False
        body["outputs"]["parts"][1]["roughness_grid"] = [[0.75] * 64 for _ in range(64)]
        return status, body

    with (
        _LoopbackJsonServer(_bad_part1_responder) as srv,
        pytest.raises(ContractValidationError, match="pearl_buttons_live"),
    ):
        run_couture_synth(
            CoutureSynthConfig(
                category="blouse",
                ref="ivory_silk_blouse",
                out_dir=tmp_path / "live_bad_part1",
                serving_url=srv.base_url,
            )
        )


# ---------------------------------------------------------------------------
# 2. domain_recon_run (Orchestrator, Stage, CLI) real inputs & serving generator
# ---------------------------------------------------------------------------


def test_domain_recon_fail_closed_exit30_without_real_input_or_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NEG-M88-05: orchestrator (strict), stage, and CLI fail closed with Exit 30 without real input."""
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)

    spec = AssetReconSpec(
        asset_id="strict_rigid_01",
        domain="generic_rigid",
        representation="watertight_mesh",
        metric_constraints=MetricConstraints(
            target_bounds_m=MetricBoundsM(width=0.5, height=0.5, length=0.5),
            bounds_tolerance_pct=5.0,
        ),
    )

    # 1. Orchestrator with allow_procedural_fallback=False and empty ctx raises Exit 30
    empty_ctx = DomainReconContext(
        asset_id=spec.asset_id,
        views_rgba=[],
        camera_rig={},
        domain="generic_rigid",
        representation="watertight_mesh",
    )
    with pytest.raises(BackendUnavailableError) as exc_orch:
        run_domain_recon_pipeline(spec, empty_ctx, allow_procedural_fallback=False)
    assert exc_orch.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # 2. Stage handler without mesh/views/serving_url/procedural_smoke raises Exit 30
    manifest = BundleManifest(
        job_id="dom-fail-01",
        stage="domain_recon_run",
        params={"spec": spec.to_spec_dict()},
    )
    with pytest.raises(BackendUnavailableError) as exc_stage:
        handle_domain_recon_run(manifest)
    assert exc_stage.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # 3. CLI without --input-dir/--serving-url/--procedural-smoke returns Exit 30
    spec_file = tmp_path / "spec_rigid.json"
    spec_file.write_text(json.dumps(spec.to_spec_dict()), encoding="utf-8")
    rc = main_synapse(["recon", "run-domain", "--spec", str(spec_file), "--json"])
    assert rc == int(ExitCode.BACKEND_UNAVAILABLE)


def test_domain_recon_real_obj_input_and_loopback_serving_generator(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage & CLI execute cleanly with real .obj mesh or loopback dervgen_serving generator."""
    monkeypatch.delenv("DERVGEN_SERVING_URL", raising=False)
    verts, faces = _unit_cube_vf()
    cube_obj = _write_obj(tmp_path / "cube.obj", verts, faces)

    spec = AssetReconSpec(
        asset_id="real_cube_01",
        domain="generic_rigid",
        representation="watertight_mesh",
        metric_constraints=MetricConstraints(
            target_bounds_m=MetricBoundsM(width=0.5, height=0.5, length=0.5),
            bounds_tolerance_pct=5.0,
        ),
    )
    spec_file = tmp_path / "spec_cube.json"
    spec_file.write_text(json.dumps(spec.to_spec_dict()), encoding="utf-8")

    # 1. Stage with real manifest.inputs["mesh"]
    m_mesh = BundleManifest(
        job_id="dom-mesh-01",
        stage="domain_recon_run",
        inputs={"mesh": str(cube_obj)},
        params={
            "spec": spec.to_spec_dict(),
            "output_dir": str(tmp_path / "stage_mesh_out"),
        },
    )
    res_stage = handle_domain_recon_run(m_mesh)
    assert res_stage["passed"] is True
    assert res_stage["triage"] == "L0_PASS"
    assert res_stage["provenance"]["execution_mode"] == "real_input"

    # 2. CLI with --input-dir pointing to real .obj
    rc_cli = main_synapse(
        [
            "recon",
            "run-domain",
            "--spec",
            str(spec_file),
            "--input-dir",
            str(cube_obj),
            "--output-dir",
            str(tmp_path / "cli_mesh_out"),
            "--json",
        ]
    )
    assert rc_cli == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["passed"] is True
    assert cli_out["provenance"]["execution_mode"] == "real_input"

    # 3. CLI with loopback --serving-url returning real geometry
    def _serving_responder(_path: str, _payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        return 200, {
            "status": "ok",
            "outputs": {
                "is_mock": False,
                "vertices": verts.tolist(),
                "faces": faces.tolist(),
            },
        }

    with _LoopbackJsonServer(_serving_responder) as srv:
        rc_srv = main_synapse(
            [
                "recon",
                "run-domain",
                "--spec",
                str(spec_file),
                "--serving-url",
                srv.base_url,
                "--json",
            ]
        )
        assert rc_srv == 0
        srv_out = json.loads(capsys.readouterr().out)
        assert srv_out["passed"] is True
        assert srv_out["provenance"]["execution_mode"] == "live_serving"
        assert len(srv.requests) == 1


# ---------------------------------------------------------------------------
# 3. inspect: NEG-106-02 stage parity, default_mesh_auto_fix, and inspect align
# ---------------------------------------------------------------------------


def test_asset_inspect_3d_stage_enforces_neg10602_fail_closed_exit30() -> None:
    """NEG-106-02: asset_inspect_3d without vlm_endpoint_url and without allow_mock=True raises 30."""
    manifest = BundleManifest(
        job_id="insp-neg10602",
        stage="asset_inspect_3d",
        params={"asset_id": "a01", "asset_name": "Hero"},
    )
    with pytest.raises(BackendUnavailableError) as exc_info:
        handle_asset_inspect_3d(manifest)
    assert exc_info.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    # Explicit allow_mock=True is permitted and marked non-production
    mock_manifest = BundleManifest(
        job_id="insp-mock",
        stage="asset_inspect_3d",
        params={"asset_id": "a01", "asset_name": "Hero", "allow_mock": True},
    )
    mock_res = handle_asset_inspect_3d(mock_manifest)
    assert mock_res["transport_kind"] == "mock"
    assert mock_res["production_eligible"] is False


def test_inspect_refine_stage_and_cli_auto_fix_real_defective_obj(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """NEG-M88-05: inspect_refine (Stage & CLI) remediates defective .obj without Exit 50."""
    bad_obj = _write_defective_cube_obj(tmp_path / "defective_cube.obj")

    # Direct helper check
    direct = default_mesh_auto_fix(
        bad_obj,
        {"defect_id": "d_direct", "category": "non_manifold", "suggested_action": "auto_remesh"},
        tmp_path / "direct_out",
    )
    assert direct["delta_degenerate"] < 0
    assert direct["delta_non_manifold"] < 0
    assert direct["after_degenerate"] == 0
    assert direct["after_non_manifold"] == 0
    assert Path(direct["remediated_mesh_path"]).is_file()

    defective_report = {
        "schema_version": "2.1.0",
        "asset_id": "defective_cube_01",
        "asset_name": "Defective Cube",
        "inspection_timestamp": "2026-12-09T00:00:00Z",
        "overall_quality_score": 0.4,
        "defects": [
            {
                "defect_id": "d001",
                "category": "mesh_crumple",
                "severity": 0.6,
                "confidence": 0.8,
                "center_3d": [0.0, 0.0, 0.0],
                "bounding_radius_m": 0.1,
                "affected_vertices_count": 8,
                "suggested_action": "auto_remesh",
            },
            {
                "defect_id": "d002",
                "category": "texture_stretch",
                "severity": 0.4,
                "confidence": 0.7,
                "center_3d": [0.0, 0.2, 0.0],
                "bounding_radius_m": 0.1,
                "affected_vertices_count": 8,
                "suggested_action": "auto_inpaint_texture",
            },
        ],
        "requires_hitl": False,
    }

    # 1. Stage handle_inspect_refine with manifest.inputs["mesh"]
    stage_out_json = tmp_path / "stage_refine" / "refined.json"
    m_ref = BundleManifest(
        job_id="refine-real-01",
        stage="inspect_refine",
        inputs={"mesh": str(bad_obj)},
        outputs={"refined_mesh": str(stage_out_json)},
        params={"report": defective_report},
    )
    stage_res = handle_inspect_refine(m_ref)
    assert stage_res["fixed_count"] == 2
    assert stage_res["unfixed_auto_count"] == 0
    assert stage_res["gate_result"]["passed"] is True
    assert stage_res["gate_result"]["checks"]["non_manifold_edges"] == 0
    fix0 = stage_res["defect_actions"][0]["fix_result"]
    assert fix0["delta_degenerate"] < 0
    assert fix0["delta_non_manifold"] < 0
    assert Path(stage_res["output_paths"]["remediated_mesh"]).is_file()

    # 2. CLI `synapse inspect refine --report ... --mesh ... --output-dir ... --json`
    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps(defective_report), encoding="utf-8")
    cli_out_dir = tmp_path / "cli_refine"
    rc = main_synapse(
        [
            "--json",
            "inspect",
            "refine",
            "--report",
            str(report_file),
            "--mesh",
            str(bad_obj),
            "--output-dir",
            str(cli_out_dir),
        ]
    )
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["fixed_count"] == 2
    assert cli_payload["unfixed_auto_count"] == 0
    assert cli_payload["defect_actions"][0]["fix_result"]["delta_degenerate"] < 0
    assert cli_payload["defect_actions"][0]["fix_result"]["delta_non_manifold"] <= 0
    assert Path(cli_payload["remediated_mesh_path"]).is_file()


def test_cli_inspect_align_3d_meshes_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """synapse inspect align --pred-mesh ... --gt-mesh ... --json runs align_mesh_to_gt."""
    gt_v, gt_f = _unit_cube_vf()
    # Apply known Sim(3) transform: scale 1.25 + 90-deg Y rotation + translation
    angle = math.pi / 2.0
    rot = np.array(
        [
            [math.cos(angle), 0.0, math.sin(angle)],
            [0.0, 1.0, 0.0],
            [-math.sin(angle), 0.0, math.cos(angle)],
        ],
        dtype=np.float64,
    )
    pred_v = (gt_v * 0.8) @ rot.T + np.array([0.15, -0.05, 0.2], dtype=np.float64)

    gt_obj = _write_obj(tmp_path / "gt.obj", gt_v, gt_f)
    pred_obj = _write_obj(tmp_path / "pred.obj", pred_v, gt_f)

    rc = main_synapse(
        [
            "--json",
            "inspect",
            "align",
            "--pred-mesh",
            str(pred_obj),
            "--gt-mesh",
            str(gt_obj),
            "--samples",
            "512",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["estimated_scale"] == pytest.approx(1.25, abs=0.05)
    assert payload["sim3_chamfer_mm"] < 5.0
    assert isinstance(payload["converged"], bool)
    assert len(payload["sim3_matrix"]) == 4
