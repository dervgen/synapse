# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Domain-consolidated anti-cheat, RFC cross-repo contracts, decontam & release signoff gates.

Consolidates benchmark honesty, SYN-RFC-0077/0078 wire contracts, decontamination
lock integrity, Tier-G anti-forgery, and v8.1 release signoff from:
  - PR-M97-04 (anti-cheat & honest benchmarks: NEG-M97-04)
  - PR-M98-01 (SYN-RFC-0077 3-repo wire alignment: NEG-M98-01)
  - PR-M98-02 (SYN-RFC-0078 4-repo contract closure: NEG-M98-02)
  - PR-M101-02 (7-benchmark decontam lock & Tier-G baseline integrity: NEG-M101-02)
  - PR-M101-03 (synapse v8.1+ / dervgen-serving v1.1.0 release signoff)
"""

from __future__ import annotations

import argparse
import json
import os
import stat
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import get_args

import dervgen_serving
import numpy as np
import pytest
import synapse
from dervgen_serving.server import _DEFAULT_SERVING_VERSION, ServingEngine
from pydantic import ValidationError
from synapse.bench.blueprint_bench import run_blueprint_bench_ablation
from synapse.bench.wgp_roundtrip_bench import run_wgp_roundtrip_pilot_suite
from synapse.bridge.aether_geo_worker_client import AetherGeoWorkerClient
from synapse.cli._recon_wgp_geo import (
    _cmd_wgp_geo_compile,
    _cmd_wgp_geo_decompose,
    _cmd_wgp_geo_verify,
)
from synapse.errors import AssetNotFoundError, ExitCode
from synapse.metrics.recon_fidelity import compute_geometry_simhash64
from synapse.models._decontam_ext import REQUIRED_SEVEN_BENCHMARKS
from synapse.models.decontam import load_decontam_lock
from synapse.recon.blueprint.schema import (
    AssemblyBlueprintV1,
    AssemblyConnectionSpec,
    AssemblyPartRef,
    BlueprintGrowthEngine,
    BlueprintPartManifestV1,
    InterfaceSocketSpec,
    TopologyGuideBundleV1,
    TopologyGuideCurve3D,
)
from synapse.recon.wgp_geo import (
    GeoPart,
    PrimOp,
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    format_wgp_geo_dsl,
    parse_wgp_geo_dsl,
)
from synapse.recon.wgp_geo.schema import verify_with_wgp_if_available
from synapse.rl.wgp_geo_reward import (
    WgpGeoPhysicalReward,
    _rewards_to_bench_report,
)

from scripts.verify_decontam_lock import verify_decontam_lock
from tests._helpers import REPO_ROOT, capture_synapse_cli, load_cross_repo_verifier
from tools.architecture_hygiene_guard import run_hygiene_guard

DECONTAM_LOCK = REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"


# ---------------------------------------------------------------------------
# Anti-cheat & honest benchmark gates (NEG-M97-04 / R-GOV-03)
# ---------------------------------------------------------------------------


def test_neg_m97_04_unwired_cli_bench_suites_fail_closed_exit_50() -> None:
    """R-GOV-03: unwired CLI benchmark suites must return Exit 50, never fake-green Exit 0."""
    for argv in (
        ["bench", "face", "--suite", "v2"],
        ["bench", "face", "--suite", "all"],
        ["bench", "motion", "--suite", "motion_v1"],
        ["bench", "motion", "--suite", "hymotion"],
        ["bench", "quality", "--suite", "rsi"],
        ["bench", "quality", "--suite", "morph"],
    ):
        rc, stdout, _ = capture_synapse_cli(["--json", *argv])
        payload = json.loads(stdout) if stdout.strip() else {}
        assert rc == 50, f"Expected exit 50 for {argv}, got {rc}: {payload}"
        assert "ERR_BENCH_RUNNER_NOT_WIRED" in str(payload.get("message", ""))


def test_neg_m97_04_blueprint_bench_no_hardcoded_metrics_and_curated_fail_closed(
    tmp_path: Path,
) -> None:
    """BlueprintBench R3 must not fabricate 1.0 IoU/finger_sep and curated mode must not run mock."""
    fast_rep = run_blueprint_bench_ablation(mode="fast", output_dir=tmp_path / "fast")
    by_id = {r.recipe_id: r for r in fast_rep.recipes}
    assert by_id["R3_quad_loft_and_assembly"].slice_section_iou == 0.0
    assert by_id["R3_quad_loft_and_assembly"].finger_separation_score == 0.0

    with pytest.raises(AssetNotFoundError):
        run_blueprint_bench_ablation(mode="curated", output_dir=tmp_path / "curated")


def test_neg_m97_04_wgp_roundtrip_discloses_tier_s_honestly(tmp_path: Path) -> None:
    """WGP-RoundTrip pilot suite must disclose provenance_tier=Tier-S in JSON and HTML."""
    rep = run_wgp_roundtrip_pilot_suite(output_dir=tmp_path / "rt")
    d = rep.to_dict()
    assert d["provenance_tier"] == "Tier-S"
    assert d["tautological_self_check"] is True
    assert rep.report_html_path is not None
    html_text = rep.report_html_path.read_text(encoding="utf-8")
    assert "Tier-S" in html_text
    assert "Tautological Self-Check" in html_text


def test_neg_m97_04_grpo_reward_preserves_negative_compile_penalty() -> None:
    """_rewards_to_bench_report must strictly distinguish compile failure (-1.0) from valid 0.0."""
    fail_r = WgpGeoPhysicalReward(
        scenario_id="s1",
        compile_valid=False,
        all_manifold=False,
        voxel_iou_3d=0.0,
        f1_at_2mm=0.0,
        ortho_view_iou=0.0,
        part_graph_f1=0.0,
        total_reward=-1.0,
    )
    zero_r = WgpGeoPhysicalReward(
        scenario_id="s1",
        compile_valid=True,
        all_manifold=True,
        voxel_iou_3d=0.0,
        f1_at_2mm=0.0,
        ortho_view_iou=0.0,
        part_graph_f1=0.0,
        total_reward=0.0,
    )
    rep_fail = _rewards_to_bench_report([fail_r])
    rep_zero = _rewards_to_bench_report([zero_r])
    assert rep_fail.overall_score < rep_zero.overall_score
    assert rep_fail.overall_score == pytest.approx(0.0)
    assert rep_zero.overall_score == pytest.approx(0.5)


def test_neg_m97_04_proxy_adapters_labeled_experimental_proxy(tmp_path: Path) -> None:
    """The 4 heuristic/proxy face adapters must advertise runtime_tier='experimental_proxy'."""
    engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=True)
    try:
        by_name = {m["service_name"]: m for m in engine.list_models()["models"]}
        for svc in ("face_flame_fit", "face_parsing", "face_delight_iclight", "face_morph_edit"):
            assert by_name[svc]["runtime_tier"] == "experimental_proxy"
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# SYN-RFC-0077 3-repo wire alignment (NEG-M98-01)
# ---------------------------------------------------------------------------


def test_neg_m98_01_guides_schema_version_locked_to_blueprint_guides_v1() -> None:
    """Reject legacy 'topology_guide_bundle.v1' and enforce canonical 'blueprint_guides.v1'."""
    bundle = TopologyGuideBundleV1(part_id="torso")
    assert bundle.schema_version == "blueprint_guides.v1"

    with pytest.raises(ValidationError):
        TopologyGuideBundleV1.model_validate(
            {"schema_version": "topology_guide_bundle.v1", "part_id": "torso", "curves": []}
        )


def test_neg_m98_01_growth_engine_5_enum_and_defaults_match_aether_forgekit() -> None:
    """Align BlueprintGrowthEngine (5 members), ring_vertex_count=24, domain_category='generic_rigid'."""
    assert get_args(BlueprintGrowthEngine) == (
        "slice_sdf_512",
        "slice_triplanar_512",
        "quad_loft",
        "hair_groom_pack",
        "mirror_clone",
    )
    with pytest.raises(ValidationError):
        BlueprintPartManifestV1.model_validate(
            {"part_id": "p", "growth_engine": "multi_part_assembly"}
        )

    sock = InterfaceSocketSpec(socket_name="socket_wrist")
    assert sock.ring_vertex_count == 24
    conn = AssemblyConnectionSpec(
        connector_id="c1",
        parent_part_id="torso",
        parent_socket="socket_shoulder_l",
        child_part_id="arm_l",
        child_socket="socket_arm_top_l",
    )
    assert conn.ring_vertex_count == 24
    part_ref = AssemblyPartRef(part_id="p1", manifest_relpath="p1/part_manifest.v1.json")
    assert part_ref.domain_category == "generic_rigid"


def test_neg_m98_01_duplicate_connector_id_and_flat_training_allowed_rejected() -> None:
    """Reject duplicate connector_id and flat training_allowed=True (NEG-BP03)."""
    p1 = AssemblyPartRef(part_id="torso", manifest_relpath="torso/part_manifest.v1.json")
    p2 = AssemblyPartRef(part_id="arm_l", manifest_relpath="arm_l/part_manifest.v1.json")
    c1 = AssemblyConnectionSpec(
        connector_id="dup_conn",
        parent_part_id="torso",
        parent_socket="socket_shoulder_l",
        child_part_id="arm_l",
        child_socket="socket_arm_top_l",
    )
    c2 = AssemblyConnectionSpec(
        connector_id="dup_conn",
        parent_part_id="torso",
        parent_socket="socket_neck",
        child_part_id="arm_l",
        child_socket="socket_wrist_l",
    )
    with pytest.raises(ValidationError, match="Duplicate connector_id"):
        AssemblyBlueprintV1(assembly_id="a1", parts=[p1, p2], connections=[c1, c2])

    with pytest.raises(ValidationError, match="NEG-BP03"):
        AssemblyBlueprintV1(assembly_id="a2", training_allowed=True, parts=[p1])

    with pytest.raises(ValidationError, match="NEG-BP03"):
        BlueprintPartManifestV1(part_id="p_bad", training_allowed=True)


def test_neg_m98_01_curve_closed_and_is_closed_parity() -> None:
    """Accept both 'closed' and 'is_closed' on TopologyGuideCurve3D."""
    c_from_is_closed = TopologyGuideCurve3D.model_validate(
        {
            "curve_id": "c1",
            "channel": "sharp_crease",
            "source_view_id": "front",
            "points_xyz": [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]],
            "is_closed": True,
        }
    )
    assert c_from_is_closed.closed is True
    assert c_from_is_closed.is_closed is True


def test_neg_m98_01_cross_repo_contract_verifier_passes_when_siblings_present() -> None:
    """Run scripts/verify_cross_repo_contracts.py live against sibling aether & forgekit if present."""
    mod = load_cross_repo_verifier("_verify_cross_repo_m98_01")
    siblings = mod._default_siblings_root()
    has_siblings = (siblings / "aether").is_dir() and (siblings / "forgekit").is_dir()
    code, report = mod.run_verification(siblings_root=siblings, require_siblings=has_siblings)
    assert code == 0, f"Cross-repo contract verification failed: {report}"
    chk = next(c for c in report["checks"] if c["check_id"] == "rfc0077_blueprint_3repo")
    if has_siblings:
        assert chk["status"] == "passed"


# ---------------------------------------------------------------------------
# SYN-RFC-0078 4-repo contract closure (NEG-M98-02)
# ---------------------------------------------------------------------------


def test_neg_m98_02_cli_json_matches_asset_forge_response_interfaces(tmp_path: Path) -> None:
    """Verify WgpCompile/WgpVerify/WgpDecompose JSON outputs expose every grand-studio workshop-asset TS field."""
    bp = WgpGeoBlueprint(
        wgp_version="2.1",
        blueprint_id="af_parity_cube",
        category="calibration.prop",
        metric_bbox_m=(0.1, 0.1, 0.1),
        parts=[GeoPart(part_id="box0", operator=PrimOp(kind="box", size_m=(0.06, 0.06, 0.06)))],
    )
    wgp_file = tmp_path / "af_parity_cube.wgp"
    wgp_file.write_text(format_wgp_geo_dsl(bp), encoding="utf-8")

    v_res = _cmd_wgp_geo_verify(argparse.Namespace(blueprint_path=str(wgp_file), param=[]))
    assert v_res["status"] == "ok"
    assert v_res["valid"] is True
    assert v_res["blueprint_id"] == "af_parity_cube"
    assert v_res["violations"] == []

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
        assert key in c_res, f"Missing grand-studio WgpCompileResponse key: {key}"
    assert c_res["vertex_count"] == c_res["total_vertices"] > 0
    assert c_res["face_count"] == c_res["total_faces"] > 0
    assert c_res["mesh_sha256"] == c_res["geometry_sha256"]
    assert c_res["manifest_path"] == c_res["summary_json"]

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
        assert key in d_res, f"Missing grand-studio WgpDecomposeResponse key: {key}"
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

    mod = load_cross_repo_verifier("_verify_cross_repo_m98_02")
    siblings = mod._default_siblings_root()
    has_all = all((siblings / r).is_dir() for r in ("wgp", "aether", "forgekit", "grand-studio"))
    code, report = mod.run_verification(siblings_root=siblings, require_siblings=has_all)
    assert code == 0, f"Cross-repo verification failed: {report}"
    chk = next(c for c in report["checks"] if c["check_id"] == "rfc0078_wgp_4repo")
    if has_all:
        assert chk["status"] == "passed"


# ---------------------------------------------------------------------------
# 7-benchmark decontamination lock & Tier-G integrity (NEG-M101-02)
# ---------------------------------------------------------------------------


def test_verify_decontam_lock_covers_all_seven_benchmarks() -> None:
    """PR-M101-02: decontam_simhash.lock.json locks and verifies all 7 canonical suites."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")}
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "verify_decontam_lock.py"),
            "--require-2d-space",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == int(ExitCode.OK), proc.stderr + proc.stdout
    report = json.loads(proc.stdout)
    assert report["ok"] is True
    assert report["entry_count"] == 124
    expected_counts = {
        "recon-bench-v1": 24,
        "face-tex-bench-v2": 28,
        "face-tex-track-a-plus-v1": 24,
        "web-nb3-v1": 4,
        "blueprint-bench-v1": 10,
        "wgp-roundtrip-bench-v1": 24,
        "wgp-calib-v1": 10,
    }
    assert set(expected_counts.keys()) == set(REQUIRED_SEVEN_BENCHMARKS)
    for bench, count in expected_counts.items():
        assert report["benchmarks"].get(bench) == count, f"Unexpected count for {bench}"
    assert report["hash_spaces"]["geometry_3d"] == 110
    assert report["hash_spaces"]["image_perceptual_2d"] == 14


def test_wgp_calib_v1_lock_matches_compiled_canonical_geometry_simhash64() -> None:
    """All 10 WC01..WC10.wgp files compile to the exact locked 3D geometry SimHash64."""
    lock = load_decontam_lock(DECONTAM_LOCK)
    wc_entries = {e.task_id: e for e in lock.entries if e.benchmark == "wgp-calib-v1"}
    wgp_files = sorted((REPO_ROOT / "benchmarks" / "wgp_calib_v1").glob("WC*.wgp"))
    assert len(wgp_files) == 10
    for wgp_path in wgp_files:
        assert wgp_path.stem in wc_entries
        bp = parse_wgp_geo_dsl(wgp_path.read_text(encoding="utf-8"))
        comp = compile_wgp_geo_blueprint(bp)
        actual_sim = f"0x{compute_geometry_simhash64(comp.merged_vertices, comp.merged_faces):016x}"
        assert wc_entries[wgp_path.stem].geometry_simhash64.lower() == actual_sim


def test_verify_decontam_lock_rejects_tampering_in_new_suites(tmp_path: Path) -> None:
    """NEG-M101-02: mutating blueprint/wgp-roundtrip/wgp-calib lock entries fails Exit 10."""
    raw = json.loads(DECONTAM_LOCK.read_text(encoding="utf-8"))

    mutated = json.loads(json.dumps(raw))
    for entry in mutated["entries"]:
        if entry["benchmark"] == "wgp-calib-v1":
            entry["sha256"] = "0" * 64
            break
    bad_wc = tmp_path / "bad_wc.lock.json"
    bad_wc.write_text(json.dumps(mutated, indent=2), encoding="utf-8")
    code, report = verify_decontam_lock(lock_path=bad_wc)
    assert code == int(ExitCode.CONTRACT_ERROR)
    assert any("wgp-calib-v1/" in err and "sha256 mismatch" in err for err in report["errors"])

    mutated_bp = json.loads(json.dumps(raw))
    mutated_bp["entries"] = [
        e
        for e in mutated_bp["entries"]
        if not (
            e["benchmark"] == "blueprint-bench-v1" and e["task_id"] == "BP01_ceramic_mug_hollow"
        )
    ]
    bad_bp = tmp_path / "bad_bp.lock.json"
    bad_bp.write_text(json.dumps(mutated_bp, indent=2), encoding="utf-8")
    code_bp, report_bp = verify_decontam_lock(lock_path=bad_bp)
    assert code_bp == int(ExitCode.CONTRACT_ERROR)
    assert any("BP01_ceramic_mug_hollow" in err for err in report_bp["errors"])

    mutated_rt = json.loads(json.dumps(raw))
    for entry in mutated_rt["entries"]:
        if entry["benchmark"] == "wgp-roundtrip-bench-v1":
            entry["sha256"] = "f" * 64
            break
    bad_rt = tmp_path / "bad_rt.lock.json"
    bad_rt.write_text(json.dumps(mutated_rt, indent=2), encoding="utf-8")
    code_rt, report_rt = verify_decontam_lock(lock_path=bad_rt)
    assert code_rt == int(ExitCode.CONTRACT_ERROR)
    assert any("wgp-roundtrip-bench-v1/" in err for err in report_rt["errors"])


def test_hygiene_guard_rejects_synthetic_tier_g_baseline(tmp_path: Path) -> None:
    """NEG-M101-02: Tier-G baseline with is_synthetic_fixture=true is rejected."""
    baselines_dir = tmp_path / "data" / "baselines"
    baselines_dir.mkdir(parents=True)
    (baselines_dir / "forged_tier_g.json").write_text(
        json.dumps(
            {
                "provenance_tier": "Tier-G",
                "is_synthetic_fixture": True,
                "benchmark": "recon-bench-v1",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (baselines_dir / "missing_tier.json").write_text(
        json.dumps({"benchmark": "wgp-calib-v1"}, indent=2),
        encoding="utf-8",
    )

    code, payload = run_hygiene_guard(repo_root=tmp_path)
    assert code == int(ExitCode.CONTRACT_ERROR)
    rule_ids = {v["rule_id"] for v in payload["violations"]}
    assert "BASELINE-TIER-G-SYNTHETIC" in rule_ids
    assert "BASELINE-PROVENANCE-TIER" in rule_ids


# ---------------------------------------------------------------------------
# Release v8.1+ / dervgen-serving v1.1.0 signoff parity (PR-M101-03)
# ---------------------------------------------------------------------------


def test_v8_1_0_and_serving_v1_1_0_version_parity() -> None:
    """pyproject.toml, python/pyproject.toml, and runtime __version__ constants match >= v8.1.0 / v1.1.0."""
    root_py = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    serving_py = tomllib.loads(
        (REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8")
    )

    root_ver = root_py["project"]["version"]
    assert synapse.__version__ == root_ver
    assert tuple(int(p) for p in root_ver.split(".")[:3]) >= (8, 1, 0)

    serving_ver = serving_py["project"]["version"]
    assert dervgen_serving.__version__ == serving_ver
    assert serving_ver == _DEFAULT_SERVING_VERSION
    assert tuple(int(p) for p in serving_ver.split(".")[:3]) >= (1, 1, 0)
    assert any(
        dep in ("synapse>=8.1.0", "synapse>=9.0.0") for dep in serving_py["project"]["dependencies"]
    )


def test_v8_1_signoff_report_is_honest_and_passes_hygiene_guard() -> None:
    """data/baselines/v8_1_signoff_report.json is strict RFC-8259, honest Tier-C, and passes hygiene guard."""
    report_path = REPO_ROOT / "data" / "baselines" / "v8_1_signoff_report.json"
    assert report_path.is_file()
    data = json.loads(report_path.read_text(encoding="utf-8"))

    assert data["release_version"] == "8.1.0"
    assert data["serving_version"] == "1.1.0"
    assert data["provenance_tier"] == "Tier-C"
    assert data["is_synthetic_fixture"] is False
    assert data["readiness_level_verified"] == "L2"

    gates = data["gates_verified_pass"]
    for required_gate in (
        "ruff_check",
        "ruff_format_check",
        "mypy_strict",
        "import_dag_guard",
        "architecture_hygiene_guard",
        "wire_guard",
        "cross_repo_contracts",
        "decontam_lock",
        "doc_links",
        "uv_lock_check",
    ):
        assert gates[required_gate]["status"] == "passed"
        assert gates[required_gate]["exit_code"] == 0

    assert data["gpu_tier_g_replay"]["status"] == "pending_gpu_runtime"
    assert len(data["gpu_tier_g_replay"]["commands_to_run_on_colab_gpu"]) >= 4

    code, payload = run_hygiene_guard(repo_root=REPO_ROOT)
    assert code == 0, payload["violations"]


def test_changelog_announces_v8_1_0() -> None:
    """CHANGELOG.md records Release [8.1.0] and compare links."""
    text = (REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [8.1.0]" in text
    assert "[8.1.0]: https://github.com/dervgen/synapse/compare/v8.0.0...v8.1.0" in text
