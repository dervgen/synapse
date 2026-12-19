# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Domain-consolidated architecture, DAG, wire-guard, build & fixture hygiene gates.

Consolidates repository-wide architectural invariants from:
  - PR-M97-01 (justfile lint/typecheck guards & blueprint DAG exports: NEG-M97-01)
  - PR-M97-03 (hygiene guard AST checks on scripts/: NEG-M97-03)
  - PR-M98-03 (zero file-level import DAG cycles: NEG-M98-03)
  - PR-M98-04 (Layer 2.5 HTTP boundary, CLI JSON errors, wire_guard mutations: NEG-M98-04)
  - PR-M98-05 (orphan C++ configs, uv workspace/lock parity, CI hygiene: NEG-M98-05)
  - PR-M99-01 (mechanical split ban & Ruff exemptions: NEG-M99-01)
  - PR-M99-02 (shared IO/PNG/GLB/report_kit/rasterizer & IO-RAW-CODEC guard: NEG-M99-02)
  - PR-M99-03 (18 legacy shims sunset, zero DeprecationWarning, normals SSOT: NEG-M99-03)
  - PR-M99-04 (dev_preview_viewer retirement, LOC ratchet tightening, wgp CLI: NEG-M99-04)
  - PR-M99-05 (zero byte-duplicate fixture ratchet, test helpers, M102 exports: NEG-M99-05)
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tomllib
from collections import defaultdict
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from synapse.bridge.http_json import resolve_gemini_api_key
from synapse.cli.common import _run_with_json_mode
from synapse.errors import ExitCode
from synapse.io.glb import GLB_MAGIC, GLB_MAGIC_BYTES, pack_glb_chunks, parse_glb_chunks_bytes
from synapse.io.png import PNG_MAGIC, encode_png_stdlib, write_png_stdlib
from synapse.io.report_kit import (
    png_data_uri,
    render_html_document,
    render_markdown_table,
    render_status_badge,
)
from synapse.morph.glb_io import compute_vertex_normals as morph_normals
from synapse.pipeline._bench_raster_helpers import _compute_vertex_normals as raster_normals
from synapse.pipeline.recon_e2e_eval import _compute_vertex_normals as eval_normals
from synapse.recon.domains.geometry_ops import compute_vertex_normals as domain_normals
from synapse.render_core.mesh import compute_vertex_normals as ssot_normals
from synapse.render_core.rasterizer import rasterize_ortho_normal_diagnostic
from synapse.telemetry import TraceContext

from tests._helpers import (
    REPO_ROOT,
    capture_synapse_cli,
    make_minimal_png_bytes,
    make_test_camera,
    make_test_fgpp_sequence,
    make_unit_cube_mesh,
)
from tools import architecture_hygiene_guard as ahg
from tools.import_dag_guard import validate as validate_import_dag

# ---------------------------------------------------------------------------
# Justfile lint/typecheck & blueprint stage DAG (NEG-M97-01 / NEG-M97-03)
# ---------------------------------------------------------------------------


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


def test_neg_m97_03_hygiene_guard_detects_scripts_opener_pickle_and_torch_load(
    tmp_path: Path,
) -> None:
    """architecture_hygiene_guard must scan scripts/ and flag opener.open, pickle.loads, torch.load."""
    bad_script = tmp_path / "scripts" / "bad_fetch.py"
    bad_script.parent.mkdir(parents=True, exist_ok=True)
    bad_script.write_text(
        "import pickle, torch, urllib.request\n"
        "opener = urllib.request.build_opener()\n"
        "opener.open('https://example.com')\n"
        "pickle.loads(b'abc')\n"
        "torch.load('x.pt', weights_only=False)\n",
        encoding="utf-8",
    )
    code, payload = ahg.run_hygiene_guard(repo_root=tmp_path)
    assert code == 10
    rule_ids = {v["rule_id"] for v in payload["violations"]}
    assert "SEC-OPENER-OPEN" in rule_ids
    assert "SEC-PICKLE" in rule_ids
    assert "SEC-TORCH-LOAD" in rule_ids


# ---------------------------------------------------------------------------
# Import DAG cycle freedom (NEG-M98-03)
# ---------------------------------------------------------------------------


def test_neg_m98_03_live_repo_has_zero_package_and_file_cycles() -> None:
    """Validate that both python/synapse and python/dervgen_serving have 0 file-level runtime SCCs."""
    cycles, tier_violations, _edges, errors = validate_import_dag(REPO_ROOT)
    assert errors == [], f"Unexpected DAG errors: {errors}"
    assert tier_violations == [], f"Unexpected tier violations: {tier_violations}"
    assert cycles == [], f"Unexpected runtime import cycles: {cycles}"


def test_neg_m98_03_guard_catches_synthetic_dervgen_serving_and_intrapkg_cycles(
    tmp_path: Path,
) -> None:
    """Injecting a 2-file cycle inside dervgen_serving or synapse/recon must fail validate()."""
    syn = tmp_path / "python" / "synapse"
    (syn / "recon").mkdir(parents=True)
    (syn / "__init__.py").write_text("", encoding="utf-8")
    (syn / "recon" / "__init__.py").write_text("", encoding="utf-8")
    (syn / "recon" / "a.py").write_text("from synapse.recon.b import B\nA = 1\n", encoding="utf-8")
    (syn / "recon" / "b.py").write_text("from synapse.recon.a import A\nB = 2\n", encoding="utf-8")

    cycles, _tv, _edges, _errs = validate_import_dag(tmp_path)
    assert any({"synapse.recon.a", "synapse.recon.b"}.issubset(set(c)) for c in cycles), (
        f"Guard failed to detect intra-package synapse cycle: {cycles}"
    )

    (syn / "recon" / "b.py").write_text("B = 2\n", encoding="utf-8")
    srv = tmp_path / "python" / "dervgen_serving"
    srv.mkdir(parents=True)
    (srv / "__init__.py").write_text("", encoding="utf-8")
    (srv / "alpha.py").write_text(
        "def f():\n    from dervgen_serving.beta import g\n    return g()\n", encoding="utf-8"
    )
    (srv / "beta.py").write_text(
        "def g():\n    from dervgen_serving.alpha import f\n    return f()\n", encoding="utf-8"
    )

    cycles2, _tv2, _edges2, _errs2 = validate_import_dag(tmp_path)
    assert any(
        {"dervgen_serving.alpha", "dervgen_serving.beta"}.issubset(set(c)) for c in cycles2
    ), f"Guard failed to detect dervgen_serving cycle: {cycles2}"


def test_neg_m98_03_extracted_leaf_reexports_preserve_public_apis() -> None:
    """Verify backward-compatible re-exports across all 6 broken SCC boundaries."""
    from dervgen_serving.adapters import ServiceWeightsUnavailableError
    from dervgen_serving.studio_adapters import RFC0116_WORKER_SPECS, depth_map_to_watertight_mesh
    from synapse.adapters.lora.patcher import LoRAPatchHook
    from synapse.bench.wgp_roundtrip_staging import load_staged_mesh_file
    from synapse.mocap.motion_extract import forward_kinematics_positions
    from synapse.pipeline.bundle_worker import get_registered_stages, register_stage
    from synapse.recon.face_tex.topology import CanonicalHeadTemplate, compute_vertex_tangent_frame

    assert callable(register_stage)
    assert len(get_registered_stages()) >= 36
    assert LoRAPatchHook is not None
    assert callable(forward_kinematics_positions)
    assert CanonicalHeadTemplate is not None
    assert callable(compute_vertex_tangent_frame)
    assert callable(load_staged_mesh_file)
    assert ServiceWeightsUnavailableError is not None
    assert callable(depth_map_to_watertight_mesh)
    assert "wan4_open" in RFC0116_WORKER_SPECS


# ---------------------------------------------------------------------------
# Layer 2.5 boundary, CLI JSON errors & wire_guard mutations (NEG-M98-04)
# ---------------------------------------------------------------------------


def test_neg_m98_04_zero_http_status_in_synapse_layer() -> None:
    """python/synapse/ must contain zero HTTPStatus route handlers; morph HTTP lives in dervgen_serving."""
    synapse_root = REPO_ROOT / "python" / "synapse"
    hits = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted(synapse_root.rglob("*.py"))
        if "HTTPStatus" in p.read_text(encoding="utf-8")
    ]
    assert hits == [], f"Found forbidden HTTPStatus in python/synapse/: {hits}"
    assert not (synapse_root / "morph" / "http_service.py").exists()
    assert not (synapse_root / "morph" / "cli.py").exists()
    assert not (REPO_ROOT / "python" / "dervgen_serving" / "morph_http.py").exists()

    from synapse.cli._morph import dispatch_morph, register_morph_subparser
    from synapse.morph.metrics_report import build_measured_metrics_payload
    from synapse.morph.spec_loader import load_morph_spec_payload

    assert callable(build_measured_metrics_payload)
    assert callable(register_morph_subparser)
    assert callable(dispatch_morph)
    assert callable(load_morph_spec_payload)


def test_neg_m98_04_generate_json_invalid_arg_emits_structured_error() -> None:
    """synapse --json generate with unknown flag emits valid JSON and Exit 10."""
    rc, stdout, _ = capture_synapse_cli(["--json", "generate", "--definitely-unknown-flag"])
    assert rc == int(ExitCode.CONTRACT_ERROR)
    payload = json.loads(stdout)
    assert payload["exit_code"] == 10
    assert "agent_fix_hint" in payload


def test_neg_m98_04_common_json_mode_distinguishes_file_not_found() -> None:
    """_run_with_json_mode maps FileNotFoundError -> 20 and ValueError -> 10."""
    trace = TraceContext.from_env_or_dict()

    def _raise_missing(_args: argparse.Namespace) -> dict[str, object]:
        raise FileNotFoundError("missing.json")

    def _raise_val(_args: argparse.Namespace) -> dict[str, object]:
        raise ValueError("bad param")

    buf1 = io.StringIO()
    with redirect_stdout(buf1):
        rc1 = _run_with_json_mode(_raise_missing, argparse.Namespace(), True, trace)
    assert rc1 == int(ExitCode.RESOURCE_MISSING)
    assert json.loads(buf1.getvalue())["exit_code"] == 20

    buf2 = io.StringIO()
    with redirect_stdout(buf2):
        rc2 = _run_with_json_mode(_raise_val, argparse.Namespace(), True, trace)
    assert rc2 == int(ExitCode.CONTRACT_ERROR)
    assert json.loads(buf2.getvalue())["exit_code"] == 10


def test_neg_m98_04_caelum_bridge_removes_nonexistent_probes() -> None:
    """caelum_bridge.py must not probe nonexistent cryptomatte_name_hash or caelum.metrics.detect_fireflies."""
    src = (REPO_ROOT / "python" / "synapse" / "bridge" / "caelum_bridge.py").read_text(
        encoding="utf-8"
    )
    assert "cryptomatte_name_hash" not in src
    assert 'getattr(cm, "detect_fireflies"' not in src


def test_neg_m98_04_wire_guard_catches_schema_and_stage_enum_mutations(tmp_path: Path) -> None:
    """Mutating job_bundle stage enum, closure_type enum, or asset_recon_spec triggers wire_guard errors."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    from _wire_guard_schemas import _check_json_schemas

    schema_copy = tmp_path / "schemas"
    shutil.copytree(REPO_ROOT / "schemas", schema_copy)
    assert _check_json_schemas(strict_unregistered=True, schema_dir=schema_copy) == []

    jb_path = schema_copy / "job_bundle.v1.0.schema.json"
    jb = json.loads(jb_path.read_text(encoding="utf-8"))
    jb["oneOf"][0]["properties"]["stage"]["enum"].pop()
    jb_path.write_text(json.dumps(jb), encoding="utf-8")
    errs_stage = _check_json_schemas(strict_unregistered=True, schema_dir=schema_copy)
    assert any("stage enum drift" in e for e in errs_stage), errs_stage

    shutil.copy(REPO_ROOT / "schemas" / "job_bundle.v1.0.schema.json", jb_path)
    ars_path = schema_copy / "asset_recon_spec.v1.schema.json"
    ars = json.loads(ars_path.read_text(encoding="utf-8"))
    ars["properties"]["bogus_unmapped_field"] = {"type": "string"}
    ars_path.write_text(json.dumps(ars), encoding="utf-8")
    errs_ars = _check_json_schemas(strict_unregistered=True, schema_dir=schema_copy)
    assert any("asset_recon_spec.v1.schema.json" in e for e in errs_ars), errs_ars


# ---------------------------------------------------------------------------
# Build, workspace lock & CI hygiene (NEG-M98-05)
# ---------------------------------------------------------------------------


def test_neg_m98_05_orphan_cpp_bazel_configs_removed() -> None:
    """Zero-C++ synapse repo must not retain orphan C++/Bazel root config files."""
    for name in (".bazelversion", ".bazelignore", ".clang-format", ".clang-tidy", "CPPLINT.cfg"):
        assert not (REPO_ROOT / name).exists(), f"Orphan root config still exists: {name}"


def test_neg_m98_05_pyproject_workspace_and_lock_parity() -> None:
    """Root pyproject declares uv workspace including python/ (dervgen-serving) and matches uv.lock."""
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    serving_pyproj = tomllib.loads(
        (REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8")
    )

    dev_deps = pyproj["project"]["optional-dependencies"]["dev"]
    assert not any("pybind11" in dep for dep in dev_deps), "Unused pybind11 still in dev deps"

    ws_members = pyproj.get("tool", {}).get("uv", {}).get("workspace", {}).get("members", [])
    assert "python" in ws_members, "python/ (dervgen-serving) must be a uv workspace member"

    lock = tomllib.loads((REPO_ROOT / "uv.lock").read_text(encoding="utf-8"))
    pkgs = {p["name"]: p["version"] for p in lock.get("package", [])}
    assert pkgs.get("synapse") == pyproj["project"]["version"]
    assert pkgs.get("dervgen-serving") == serving_pyproj["project"]["version"]


def test_neg_m98_05_ci_workflow_has_no_deleted_paths_and_runs_all_guards() -> None:
    """ci.yml must not reference deleted tools/data-inspector and must run all static gates."""
    ci_txt = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "tools/data-inspector" not in ci_txt
    assert "electron-inspector" not in ci_txt
    for required_cmd in (
        "ruff format --check",
        "sync_ruff_ssot.py --check",
        "architecture_hygiene_guard.py --check",
        "mypy --strict python/synapse python/dervgen_serving tools/",
        "import_dag_guard.py --check",
        "wire_guard.py --check",
        "uv lock --check",
    ):
        assert required_cmd in ci_txt, f"ci.yml missing required check: {required_cmd}"


# ---------------------------------------------------------------------------
# Mechanical split ban, shared foundations, shim sunset & ratchets (NEG-M99-01..05)
# ---------------------------------------------------------------------------


def test_neg_m99_01_zero_mechanical_split_files_under_python() -> None:
    """No part_N.py, _core_N.py, _runner_N.py, or _v2a_stageN.py files may exist under python/."""
    py_root = REPO_ROOT / "python"
    offenders = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted(py_root.rglob("*.py"))
        if p.name.startswith("part_")
        or ("_core_" in p.name and p.stem[-1].isdigit())
        or ("_runner_" in p.name and p.stem[-1].isdigit())
        or p.name.startswith("_v2a_stage")
    ]
    assert offenders == [], f"Mechanical split files remain: {offenders}"


def test_neg_m99_01_hygiene_guard_rejects_mechanical_split_filenames() -> None:
    """architecture_hygiene_guard must reject synthetic part_1.py / _core_4.py / _runner_5.py."""
    for bad_path in (
        "python/synapse/foo/part_1.py",
        "python/synapse/morph/_controller_core_4.py",
        "python/synapse/morph/_benchmarks_runner_5.py",
        "python/synapse/pipeline/_v2a_stage1.py",
    ):
        v = ahg._scan_security_and_spdx(REPO_ROOT, bad_path, "x = 1\n")
        assert any(item.rule_id == "ARCH-MECH-SPLIT" for item in v), (bad_path, v)

    ok_v = ahg._scan_security_and_spdx(
        REPO_ROOT, "python/synapse/morph/_controller_engine.py", "x = 1\n"
    )
    assert not any(item.rule_id == "ARCH-MECH-SPLIT" for item in ok_v)


def test_neg_m99_01_pyproject_removed_7_mechanical_exemptions() -> None:
    """The 7 mechanical-split Ruff per-file-ignores must be permanently removed from pyproject.toml."""
    pyproj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    ignores = pyproj.get("tool", {}).get("ruff", {}).get("lint", {}).get("per-file-ignores", {})
    for banned_glob in (
        "python/synapse/pipeline/_verification/*",
        "python/synapse/bench/_staging/*",
        "python/synapse/bench/_motion_runner/*",
        "python/synapse/bench/_colab_*.py",
        "python/synapse/bench/colab_nightly.py",
        "python/synapse/mocap/_gdrive/*",
        "python/dervgen_serving/_parity/*",
    ):
        assert banned_glob not in ignores, f"Stale exemption still in pyproject.toml: {banned_glob}"


def test_neg_m99_02_hygiene_guard_bans_raw_glb_and_png_magic_outside_io() -> None:
    """IO-RAW-CODEC must flag 0x46546C67, b'glTF', and PNG signature outside python/synapse/io/."""
    for bad_src in (
        "MAGIC = 0x46546C67\n",
        "HDR = b'glTF'\n",
        "SIG = b'\\x89PNG\\r\\n\\x1a\\n'\n",
    ):
        v = ahg._scan_security_and_spdx(REPO_ROOT, "python/synapse/bench/fake.py", bad_src)
        assert any(item.rule_id == "IO-RAW-CODEC" for item in v), (bad_src, v)

    ok_v = ahg._scan_security_and_spdx(
        REPO_ROOT, "python/synapse/io/glb.py", "MAGIC = 0x46546C67\n"
    )
    assert not any(item.rule_id == "IO-RAW-CODEC" for item in ok_v)


def test_neg_m99_02_shared_io_png_glb_report_kit_and_rasterizer(tmp_path: Path) -> None:
    """Shared PNG (gray/RGB/RGBA), GLB, report_kit, http_json creds, and ortho normal rasterizer."""
    gray = np.full((8, 8), 128, dtype=np.uint8)
    rgb = np.full((8, 8, 3), 200, dtype=np.uint8)
    rgba = np.full((8, 8, 4), 255, dtype=np.uint8)
    for arr in (gray, rgb, rgba):
        raw = encode_png_stdlib(arr)
        assert raw.startswith(PNG_MAGIC)
    out_png = write_png_stdlib(tmp_path / "gray.png", gray)
    assert out_png.is_file() and out_png.read_bytes().startswith(PNG_MAGIC)

    glb = pack_glb_chunks({"asset": {"version": "2.0"}}, b"\x01\x02\x03\x04")
    assert glb[:4] == GLB_MAGIC_BYTES and GLB_MAGIC == 0x46546C67
    doc, bin_buf = parse_glb_chunks_bytes(glb)
    assert doc["asset"]["version"] == "2.0" and bin_buf == b"\x01\x02\x03\x04"

    uri = png_data_uri(rgb)
    assert uri.startswith("data:image/png;base64,")
    badge = render_status_badge("<script>alert(1)</script>", state="fail")
    assert "<script>" not in badge and "&lt;script&gt;" in badge
    html_doc = render_html_document("Test <Report>", badge)
    assert "<!DOCTYPE html>" in html_doc and "<title>Test &lt;Report&gt;</title>" in html_doc
    html_zh = render_html_document(
        "Test",
        badge,
        lang="zh-CN",
        head_extra='<meta name="viewport" content="width=device-width">',
        use_default_css=False,
        extra_css="body{margin:0}",
    )
    assert '<html lang="zh-CN">' in html_zh and "body{margin:0}" in html_zh
    assert "http://" not in html_doc and "https://" not in html_doc
    md = render_markdown_table(["Model", "Status"], [["WC01", "PASS"]])
    assert "| WC01 | PASS |" in md

    cred = resolve_gemini_api_key(environ={"GOOGLE_API_KEY": "AIzaSySecretKey1234"})
    assert cred.is_present and cred.source_env == "GOOGLE_API_KEY"
    assert "AIzaSySecretKey1234" not in repr(cred)

    verts = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    img_front = rasterize_ortho_normal_diagnostic(
        verts, faces, azimuth_deg=0.0, elevation_deg=0.0, grid_size=32
    )
    assert int(img_front[:, :, 1].max()) > int(img_front[:, :, 0].max())


def test_neg_m99_03_all_18_legacy_shims_removed() -> None:
    """All 15 recon->mocap shims plus _png_stdlib, _license_guard, render_core/backend are sunset."""
    removed = [
        "python/synapse/bench/_png_stdlib.py",
        "python/synapse/training/_license_guard.py",
        "python/synapse/render_core/backend.py",
        *(
            f"python/synapse/recon/{m}.py"
            for m in (
                "aquatic_mocap_distill",
                "bvh_loader",
                "combat_tracking",
                "flow_ingest",
                "glb_anim_injector",
                "human_motion_fusion",
                "hymotion_client",
                "hymotion_codec",
                "kinematics",
                "mocap_library",
                "motion_extract",
                "multi_person",
                "open_motion_datasets",
                "retargeting",
                "tactile_solver",
            )
        ),
    ]
    still_present = [p for p in removed if (REPO_ROOT / p).exists()]
    assert still_present == [], f"Legacy shims still exist: {still_present}"


def test_neg_m99_03_zero_internal_deprecation_warnings_in_python_tree() -> None:
    """No production module under python/ may emit DeprecationWarning shims anymore."""
    hits = [
        str(p.relative_to(REPO_ROOT))
        for p in sorted((REPO_ROOT / "python").rglob("*.py"))
        if "DeprecationWarning" in p.read_text(encoding="utf-8")
    ]
    assert hits == [], f"Unexpected DeprecationWarning emitters remain: {hits}"


def test_neg_m99_03_unified_vertex_normals_parity() -> None:
    """All delegated compute_vertex_normals callers agree with Tier-0 render_core.mesh SSOT."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.uint32)
    ref = ssot_normals(verts, faces)
    np.testing.assert_allclose(eval_normals(verts, faces), ref, atol=1e-6)
    np.testing.assert_allclose(raster_normals(verts, faces), ref, atol=1e-6)
    np.testing.assert_allclose(morph_normals(verts, faces), ref, atol=1e-6)
    np.testing.assert_allclose(domain_normals(verts, faces).astype(np.float32), ref, atol=1e-6)


def test_neg_m99_04_dev_preview_viewer_retired() -> None:
    """scripts/dev_preview_viewer.py and legacy _get_dev_launch_viewer stub are removed."""
    import synapse.cli._generate as gen_mod

    assert not (REPO_ROOT / "scripts" / "dev_preview_viewer.py").exists()
    assert not hasattr(gen_mod, "_get_dev_launch_viewer")
    assert not hasattr(gen_mod, "main_data_gen")


def test_neg_m99_04_ratchet_slack_guard_and_auto_tighten(tmp_path: Path) -> None:
    """architecture_hygiene_guard flags stale/slack ratchet entries and tighten_ratchet closes them."""
    py_dir = tmp_path / "python" / "synapse"
    py_dir.mkdir(parents=True)
    small = py_dir / "small.py"
    small.write_text("x = 1\n" * 50, encoding="utf-8")
    big = py_dir / "big.py"
    big.write_text("x = 1\n" * 820, encoding="utf-8")

    ratchet = tmp_path / "tools" / "loc_entropy_ratchet.json"
    ratchet.parent.mkdir(parents=True)
    ratchet.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "python_loc_cap": 800,
                "scripts_loc_cap": 300,
                "python_legacy_ceilings": {
                    "python/synapse/small.py": 850,
                    "python/synapse/big.py": 900,
                    "python/synapse/deleted.py": 850,
                },
                "scripts_legacy_ceilings": {},
            }
        ),
        encoding="utf-8",
    )

    code, payload = ahg.run_hygiene_guard(repo_root=tmp_path, ratchet_path=ratchet)
    assert code != 0
    slack_rules = [v for v in payload["violations"] if v["rule_id"] == "ENTROPY-RATCHET-SLACK"]
    assert len(slack_rules) == 3

    tightened = ahg.tighten_ratchet(repo_root=tmp_path, ratchet_path=ratchet)
    assert tightened["python_legacy_ceilings"] == {"python/synapse/big.py": 820}

    code_after, payload_after = ahg.run_hygiene_guard(repo_root=tmp_path, ratchet_path=ratchet)
    assert code_after == 0, payload_after


def test_neg_m99_04_live_route_step_decomposed_under_350_loc_per_fn() -> None:
    """_execute_live_route_step must be split so no function in _mcp_live_route_step.py exceeds 350 LOC."""
    src = (REPO_ROOT / "python" / "synapse" / "morph" / "_mcp_live_route_step.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            span = (node.end_lineno or node.lineno) - node.lineno + 1
            assert span <= 350, f"{node.name} is {span} LOC (expected <= 350)"


def test_neg_m99_04_canonical_synapse_bench_wgp_cli() -> None:
    """synapse bench --json wgp --suite blueprint --mode fast executes via canonical CLI."""
    rc, stdout, _ = capture_synapse_cli(
        ["bench", "--json", "wgp", "--suite", "blueprint", "--mode", "fast"]
    )
    assert rc == 0, stdout
    payload = json.loads(stdout)
    assert payload["status"] == "ok"
    assert payload["domain"] == "wgp"
    assert payload["suite"] == "blueprint"


def test_neg_m99_05_zero_byte_duplicates_in_data_and_benchmarks() -> None:
    """No byte-identical duplicate fixture or manifest files may exist under data/ or benchmarks/."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    for root in (REPO_ROOT / "data", REPO_ROOT / "benchmarks"):
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file():
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                by_hash[digest].append(str(p.relative_to(REPO_ROOT)))
    dups = [paths for paths in by_hash.values() if len(paths) > 1]
    assert dups == [], f"Byte-duplicate files found: {dups}"


def test_neg_m99_05_retired_colab_shell_scripts_and_compact_mock_baselines() -> None:
    """Obsolete Colab .sh scripts and gt_asset_catalog.json are deleted; mock baselines are compact."""
    assert not (REPO_ROOT / "benchmarks" / "recon_bench" / "gt_asset_catalog.json").exists()
    for sh_name in ("setup_colab.sh", "tailscale.sh", "vscode_tunnel.sh"):
        assert not (REPO_ROOT / "workenv" / "google-colab" / sh_name).exists()

    for name in ("mock_clean.json", "mock_perturbed_baseline.json"):
        p = REPO_ROOT / "data" / "baselines" / "synapse_bench_4track" / name
        assert p.is_file()
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 200


def test_neg_m99_05_shared_test_helpers_work_cleanly() -> None:
    """tests._helpers provides canonical CLI capture, unit cube mesh, and PNG helper."""
    verts, faces = make_unit_cube_mesh()
    assert verts.shape == (8, 3) and faces.shape == (12, 3)
    png = make_minimal_png_bytes(4, 4)
    assert png.startswith(PNG_MAGIC)
    rc, out, _ = capture_synapse_cli(["--json", "bench", "list"])
    assert rc == 0 and "t1_rigid_cube_orbit" in out
    cam = make_test_camera(16, 16)
    assert cam.width == 16 and cam.height == 16
    seq = make_test_fgpp_sequence(n_frames=2, h=8, w=8)
    assert len(seq.frames) == 2 and seq.frames[0].depth.shape == (8, 8)


def test_m102_public_package_exports_wired() -> None:
    """PR-6 (M102-06): previously unexported tested modules are wired into package __init__.py."""
    import dervgen_serving
    import synapse.bench as bench_pkg
    import synapse.training as training_pkg

    assert callable(bench_pkg.run_face_hair_eyewear_benchmark)
    assert callable(bench_pkg.export_reports_to_traceboard)
    assert callable(training_pkg.compile_jev_defect_corpus)
    assert callable(training_pkg.get_quadforge_track_recipe)
    assert callable(dervgen_serving.postprocess_and_export_mesh)


def test_neg_m105_01_io_tier0_gltf_roundtrip_and_judge_redline(tmp_path: Path) -> None:
    """NEG-M105-01: synapse.io is Tier-0, write_mesh_gltf_pair writes valid glTF+.bin, judges reject clay rasterizer."""
    import json

    import import_dag_guard
    from synapse.io.glb import write_mesh_gltf_pair

    assert import_dag_guard.TIER_MAP["io"] == 0
    cycles, tier_violations, _edges, errors = import_dag_guard.validate(REPO_ROOT)
    assert cycles == [], f"Unexpected DAG cycles: {cycles}"
    assert tier_violations == [], f"Unexpected tier violations: {tier_violations}"
    assert errors == [], f"Unexpected DAG errors: {errors}"

    verts, faces = make_unit_cube_mesh()
    gltf_path = write_mesh_gltf_pair(tmp_path / "unit_cube.gltf", verts, faces)
    assert gltf_path.is_file()
    bin_path = gltf_path.with_suffix(".bin")
    assert bin_path.is_file()
    doc = json.loads(gltf_path.read_text(encoding="utf-8"))
    assert doc["asset"]["version"] == "2.0"
    assert doc["buffers"][0]["byteLength"] == bin_path.stat().st_size

    # Synthetic perceptual judge importing SoftwareRasterizer MUST be caught by check_plan0239_ast_redlines
    fake_judge = tmp_path / "python" / "synapse" / "inspect" / "jev_critic.py"
    fake_judge.parent.mkdir(parents=True, exist_ok=True)
    fake_judge.write_text(
        "from synapse.render_core.rasterizer import SoftwareRasterizer\n",
        encoding="utf-8",
    )
    redline_errs = import_dag_guard.check_plan0239_ast_redlines(tmp_path)
    assert any(
        "jev_critic.py" in e and ("SoftwareRasterizer" in e or "render_core.rasterizer" in e)
        for e in redline_errs
    )


def test_neg_m105_04_topic04_worker_loads_zero_topic08_packages(tmp_path: Path) -> None:
    """NEG-M105-04: JobBundleWorker & get_registered_stages import 0 synapse.{training,rl,rsi} modules."""
    import os

    import import_dag_guard

    script = (
        "import sys\n"
        "class _BlockTopic08:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname.split('.')[:2] in (['synapse','training'],['synapse','rl'],['synapse','rsi']):\n"
        "            raise ImportError(f'Blocked Topic 08 import: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _BlockTopic08())\n"
        "from synapse.pipeline.bundle_worker import JobBundleWorker, get_registered_stages\n"
        "stages = get_registered_stages()\n"
        "assert len(stages) >= 40, f'Expected >=40 stages, got {len(stages)}'\n"
        "for bad in ('synapse.training', 'synapse.rl', 'synapse.rsi'):\n"
        "    assert not any(m == bad or m.startswith(bad + '.') for m in sys.modules), f'Leaked {bad}'\n"
        "assert JobBundleWorker is not None\n"
        "print('OK', len(stages))\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "python")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "OK " in proc.stdout

    # Also verify AST guard catches importlib.import_module("synapse.training...") inside Tier-2 production module
    bad_prod = tmp_path / "python" / "synapse" / "recon" / "leak.py"
    bad_prod.parent.mkdir(parents=True, exist_ok=True)
    bad_prod.write_text(
        'import importlib\nimportlib.import_module("synapse.training.trainer")\n',
        encoding="utf-8",
    )
    errs = import_dag_guard.check_plan0239_ast_redlines(tmp_path)
    assert any("synapse.training.trainer" in e for e in errs)
