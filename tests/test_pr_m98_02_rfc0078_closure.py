# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""NEG-M98-02 regression tests: SYN-RFC-0078 4-repo contract closure (wgp/aether/forgekit/asset-forge)."""

from __future__ import annotations

import argparse
import stat
import sys
from pathlib import Path

import numpy as np
from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient
from synapse.cli._recon_wgp_geo import (
    _cmd_wgp_geo_compile,
    _cmd_wgp_geo_decompose,
    _cmd_wgp_geo_verify,
)
from synapse.recon.wgp_geo import (
    GeoPart,
    PrimOp,
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    format_wgp_geo_dsl,
)
from synapse.recon.wgp_geo.schema import verify_with_wgp_if_available


def test_neg_m98_02_cli_json_matches_asset_forge_response_interfaces(tmp_path: Path) -> None:
    """Verify WgpCompile/WgpVerify/WgpDecompose JSON outputs expose every asset-forge TS field."""
    bp = WgpGeoBlueprint(
        wgp_version="2.1",
        blueprint_id="af_parity_cube",
        category="calibration.prop",
        metric_bbox_m=(0.1, 0.1, 0.1),
        parts=[GeoPart(part_id="box0", operator=PrimOp(kind="box", size_m=(0.06, 0.06, 0.06)))],
    )
    wgp_file = tmp_path / "af_parity_cube.wgp"
    wgp_file.write_text(format_wgp_geo_dsl(bp), encoding="utf-8")

    # 1. Verify response
    v_res = _cmd_wgp_geo_verify(argparse.Namespace(blueprint_path=str(wgp_file), param=[]))
    assert v_res["status"] == "ok"
    assert v_res["valid"] is True
    assert v_res["blueprint_id"] == "af_parity_cube"
    assert v_res["violations"] == []

    # 2. Compile response
    out_dir = tmp_path / "compiled"
    c_res = _cmd_wgp_geo_compile(
        argparse.Namespace(
            blueprint_path=str(wgp_file),
            param=[],
            output=str(out_dir),
            strict_determinism=True,
            strict_native=False,
            no_native_worker=True,
        )
    )
    for key in (
        "status",
        "blueprint_id",
        "part_count",
        "vertex_count",
        "face_count",
        "all_manifold",
        "mesh_sha256",
        "glb_path",
        "manifest_path",
    ):
        assert key in c_res, f"Missing asset-forge WgpCompileResponse key: {key}"
    assert c_res["vertex_count"] == c_res["total_vertices"] > 0
    assert c_res["face_count"] == c_res["total_faces"] > 0
    assert c_res["mesh_sha256"] == c_res["geometry_sha256"]
    assert c_res["manifest_path"] == c_res["summary_json"]

    # 3. Decompose response
    views_dir = tmp_path / "views"
    views_dir.mkdir()
    mask = np.zeros((32, 32), dtype=bool)
    mask[8:24, 8:24] = True
    np.save(views_dir / "front.npy", mask)
    np.save(views_dir / "right.npy", mask)
    dec_out = tmp_path / "decomposed"
    d_res = _cmd_wgp_geo_decompose(
        argparse.Namespace(
            views_dir=str(views_dir),
            blueprint_id="dec_parity",
            category="prop.generic",
            bbox="0.10,0.10,0.10",
            max_rounds=1,
            backend="analytical",
            output=str(dec_out),
        )
    )
    for key in (
        "status",
        "blueprint_id",
        "best_iou",
        "rounds_run",
        "wgp_path",
        "glb_path",
        "review_dashboard_path",
    ):
        assert key in d_res, f"Missing asset-forge WgpDecomposeResponse key: {key}"
    assert isinstance(d_res["rounds_run"], int)
    assert d_res["review_dashboard_path"] == d_res["dashboard_md_path"]


def test_neg_m98_02_worker_passes_sandbox_dir_and_prevents_filename_collision(
    tmp_path: Path,
) -> None:
    """aether_geo_worker receives --sandbox-dir and staged param file named input.fmesh.bin cannot clobber input."""
    clash_file = tmp_path / "input.fmesh.bin"
    clash_file.write_text('{"dummy": true}', encoding="utf-8")

    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        f"#!{sys.executable}\n"
        "import json, shutil, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert '--sandbox-dir' in args, f'missing --sandbox-dir in {args}'\n"
        "sandbox = Path(args[args.index('--sandbox-dir') + 1]).resolve()\n"
        "in_p = Path(args[args.index('--input') + 1]).resolve()\n"
        "out_p = Path(args[args.index('--output') + 1]).resolve()\n"
        "params = json.loads(args[args.index('--params') + 1])\n"
        "gp = Path(params['guideCurvesPath']).resolve()\n"
        "assert gp != in_p, 'staged param file clobbered input.fmesh.bin!'\n"
        "assert gp.parent == sandbox and in_p.parent == sandbox\n"
        "shutil.copyfile(in_p, out_p)\n",
        encoding="utf-8",
    )
    fake_worker.chmod(fake_worker.stat().st_mode | stat.S_IEXEC)

    client = AetherGeoWorkerClient(worker_bin=fake_worker)
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    f = np.array([[0, 1, 2]], dtype=np.int32)
    out = client.quadriflow(v, f, guide_curves_path=clash_file)
    assert len(out.vertices) == 3


def test_neg_m98_02_wgp_version_and_four_repo_cross_check() -> None:
    """Support wgp_version='2.1', verify_with_wgp_if_available, and live 8/8 cross-repo verifier."""
    import importlib.util

    bp = WgpGeoBlueprint(
        wgp_version="2.1",
        blueprint_id="v21_probe",
        category="calibration.prop",
        metric_bbox_m=(0.1, 0.1, 0.1),
        parts=[GeoPart(part_id="b0", operator=PrimOp(kind="box", size_m=(0.05, 0.05, 0.05)))],
    )
    res = verify_with_wgp_if_available(bp)
    assert res["verifier"] in {"synapse", "wgp+synapse"}
    compiled = compile_wgp_geo_blueprint(bp, prefer_native_worker=False)
    assert compiled.execution_backend == "python_oracle"

    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "verify_cross_repo_contracts.py"
    spec = importlib.util.spec_from_file_location("_verify_cross_repo_m98_02", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_verify_cross_repo_m98_02"] = mod
    spec.loader.exec_module(mod)

    siblings = mod._default_siblings_root()
    has_all = all((siblings / r).is_dir() for r in ("wgp", "aether", "forgekit", "asset-forge"))
    code, report = mod.run_verification(siblings_root=siblings, require_siblings=has_all)
    assert code == 0, f"Cross-repo verification failed: {report}"
    chk = next(c for c in report["checks"] if c["check_id"] == "rfc0078_wgp_4repo")
    if has_all:
        assert chk["status"] == "passed"
