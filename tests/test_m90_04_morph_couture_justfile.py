# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Comprehensive tests for PLAN-M90 PR-M90-04.

Covers:
1. ``synapse.morph.benchmarks`` live PR #413 ``LiveForgeKitMcpExecutor`` wiring:
   - ``simulate=False`` without ``forgekit-mcp`` fails closed with ``BackendUnavailableError`` (Exit 30)
   - Real mock-stdio JSON-RPC 2.0 MCP subprocess executes real ``.glb`` + ``.png`` fixtures and
     tags ``"execution_mode": "live_mcp"`` across ``run_slice0_pilots`` & ``run_benchmark_suite``
   - ``simulate=True`` tags ``"execution_mode": "simulated"``
   - ``synapse morph --slice0/--benchmark --live`` CLI flag wiring and fail-closed Exit 30
2. ``Couture-Bench`` (``SYN-RFC-0073`` ``G-CHS-01 .. G-CHS-06``):
   - ``benchmarks/couture_bench/manifest_v1.json`` passes 7/7 assets & 6/6 gates (Exit 0)
   - ``NEG-M90-04``: flat constant roughness grid triggers ``G-CHS-02`` failure with Exit 40
   - ``G-CHS-06``: ``CC-BY-NC-4.0`` license triggers commercial SPDX rejection with Exit 10
   - ``G-CHS-03`` / ``G-CHS-04`` / ``G-CHS-05`` / SHA-256 tamper Exit 20 checks
   - ``scripts/run_couture_bench.py`` CLI fast/replay modes & deterministic exit codes
3. Lowercase ``justfile`` 9-suite parser test verifying all 9 benchmark suite groups exist
   and every referenced script & manifest file exists on disk.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from io import StringIO
from pathlib import Path

import numpy as np
import pytest
from synapse.cli import main_synapse
from synapse.couture import (
    COUTURE_BENCH_GATE_IDS,
    COUTURE_CATEGORIES,
    CoutureBenchManifest,
    run_couture_bench,
)
from synapse.errors import AssetNotFoundError, BackendUnavailableError, ExitCode
from synapse.morph.benchmarks import (
    run_benchmark_suite,
    run_slice0_pilots,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COUTURE_MANIFEST = REPO_ROOT / "benchmarks" / "couture_bench" / "manifest_v1.json"
JUSTFILE_PATH = REPO_ROOT / "justfile"


def _capture_cli(args: list[str]) -> tuple[int, str, str]:
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout = buf_out = StringIO()
    sys.stderr = buf_err = StringIO()
    try:
        code = main_synapse(args)
    except SystemExit as exc:
        code = int(exc.code) if exc.code is not None else 0
    finally:
        sys.stdout, sys.stderr = old_out, old_err
    return code, buf_out.getvalue(), buf_err.getvalue()


def _run_script(script_rel: str, args: list[str]) -> subprocess.CompletedProcess[str]:
    script_path = REPO_ROOT / script_rel
    return subprocess.run(
        [sys.executable, str(script_path), *args],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")},
        capture_output=True,
        text=True,
        check=False,
    )


def _write_mock_stdio_mcp_server(script_path: Path) -> Path:
    """Create a real stdio JSON-RPC 2.0 MCP server process that imports/exports real .glb files."""
    code = textwrap.dedent(
        """\
        #!/usr/bin/env python3
        import json
        import shutil
        import sys
        from pathlib import Path

        imported_meshes = {}

        def _reply(req_id, result):
            msg = {"jsonrpc": "2.0", "id": req_id, "result": result}
            sys.stdout.write(json.dumps(msg) + "\\n")
            sys.stdout.flush()

        def _tool_ok(payload):
            return {
                "isError": False,
                "content": [{"type": "text", "text": json.dumps(payload)}],
            }

        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req = json.loads(line)
            method = req.get("method", "")
            req_id = req.get("id")
            if req_id is None:
                continue
            if method == "initialize":
                _reply(
                    req_id,
                    {
                        "protocolVersion": "2024-11-05",
                        "serverInfo": {"name": "mock-forgekit-mcp", "version": "1.0.0"},
                        "capabilities": {"tools": {}},
                    },
                )
            elif method == "tools/list":
                _reply(
                    req_id,
                    {
                        "tools": [
                            {"name": "forge_activate_skill"},
                            {"name": "forge_call_profile_tool"},
                            {"name": "tx_open_group"},
                            {"name": "tx_commit_group"},
                            {"name": "tx_rollback_group"},
                            {"name": "mesh_modifier_stack_edit"},
                            {"name": "mesh_validate"},
                            {"name": "asset_rig_test_pose"},
                        ]
                    },
                )
            elif method == "tools/call":
                params = req.get("params") or {}
                name = params.get("name", "")
                args = params.get("arguments") or {}
                if name == "forge_call_profile_tool":
                    sub_tool = args.get("tool", "")
                    sub_args = args.get("arguments") or {}
                    if sub_tool == "asset_import":
                        imported_meshes[sub_args["import_as"]] = Path(sub_args["source_path"])
                        _reply(req_id, _tool_ok({"ok": True, "mesh_id": sub_args["import_as"]}))
                    elif sub_tool == "asset_export":
                        mesh_id = sub_args["mesh_id"]
                        out_p = Path(sub_args["output_path"])
                        out_p.parent.mkdir(parents=True, exist_ok=True)
                        src_p = imported_meshes.get(mesh_id)
                        if src_p is None and imported_meshes:
                            src_p = next(iter(imported_meshes.values()))
                        if src_p is None:
                            raise KeyError(f"Unknown mesh_id: {mesh_id}")
                        shutil.copy2(src_p, out_p)
                        _reply(req_id, _tool_ok({"ok": True, "output_path": str(out_p)}))
                    elif sub_tool == "mesh_validate":
                        _reply(req_id, _tool_ok({"is_manifold": True, "degenerate_faces": 0}))
                    else:
                        new_mesh_id = sub_args.get("output_mesh_id") or sub_args.get("mesh_id")
                        if new_mesh_id and new_mesh_id not in imported_meshes and imported_meshes:
                            imported_meshes[str(new_mesh_id)] = next(iter(imported_meshes.values()))
                        _reply(req_id, _tool_ok({"ok": True}))
                elif name == "mesh_validate":
                    _reply(req_id, _tool_ok({"is_manifold": True, "degenerate_faces": 0}))
                else:
                    _reply(req_id, _tool_ok({"ok": True}))
            else:
                _reply(req_id, {})
        """
    )
    script_path.write_text(code, encoding="utf-8")
    return script_path


# ---------------------------------------------------------------------------
# 1. OmniMorph Benchmarks: LiveForgeKitMcpExecutor Wiring & Execution Mode
# ---------------------------------------------------------------------------


class TestOmniMorphLiveBenchmarkWiring:
    """Verify PR #413 LiveForgeKitMcpExecutor integration in morph/benchmarks.py & cli.py."""

    def test_simulated_mode_tags_execution_mode_simulated(self) -> None:
        s0 = run_slice0_pilots(simulate=True)
        assert s0.execution_mode == "simulated"
        assert s0.to_dict()["execution_mode"] == "simulated"
        assert s0.all_passed is True

        bench = run_benchmark_suite(suites=("Glassware-Morph-Bench",), simulate=True)
        assert bench.execution_mode == "simulated"
        bench_dict = bench.to_dict()
        assert bench_dict["execution_mode"] == "simulated"
        assert bench_dict["suites"]["Glassware-Morph-Bench"]["execution_mode"] == "simulated"
        assert all(c["execution_mode"] == "simulated" for c in bench_dict["cases"])

    def test_live_mode_without_forgekit_mcp_raises_backend_unavailable_30(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("FORGEKIT_MCP_CLI", raising=False)
        missing_cmd = ["/nonexistent/path/to/forgekit-mcp"]

        with pytest.raises(BackendUnavailableError) as exc_s0:
            run_slice0_pilots(simulate=False, mcp_command=missing_cmd)
        assert exc_s0.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

        with pytest.raises(BackendUnavailableError) as exc_bench:
            run_benchmark_suite(
                suites=("Glassware-Morph-Bench",),
                simulate=False,
                mcp_command=missing_cmd,
            )
        assert exc_bench.value.exit_code == ExitCode.BACKEND_UNAVAILABLE

    def test_live_mode_executes_real_glb_fixtures_via_stdio_mcp_server(
        self,
        tmp_path: Path,
    ) -> None:
        mock_srv = _write_mock_stdio_mcp_server(tmp_path / "mock_forgekit_mcp.py")
        cmd = [sys.executable, str(mock_srv)]

        s0 = run_slice0_pilots(
            simulate=False,
            mcp_command=cmd,
            work_dir=tmp_path / "slice0_live",
            render_size=64,
        )
        assert s0.execution_mode == "live_mcp"
        s0_dict = s0.to_dict()
        assert s0_dict["execution_mode"] == "live_mcp"
        assert s0.pilot_a_result.selected_initial_route == "M1-A"
        assert s0.pilot_a_result.final_route in ("M1-A", "M2")
        assert s0.pilot_b_result.selected_initial_route == "M1-C"
        assert s0.pilot_b_result.final_route == "M1-C"
        assert len(s0.pilot_a_result.iterations) >= 1
        assert len(s0.pilot_b_result.iterations) >= 1
        # Verify real staged and exported .glb files were produced on disk
        assert (tmp_path / "slice0_live" / "pilot_a" / "base_input.glb").is_file()
        assert (tmp_path / "slice0_live" / "pilot_b" / "base_input.glb").is_file()

        bench = run_benchmark_suite(
            suites=("Glassware-Morph-Bench",),
            case_ids=("glass_02_bordeaux_to_champagne_flute",),
            simulate=False,
            mcp_command=cmd,
            work_dir=tmp_path / "bench_live",
            render_size=64,
        )
        assert bench.execution_mode == "live_mcp"
        bench_dict = bench.to_dict()
        assert bench_dict["execution_mode"] == "live_mcp"
        assert bench.total_cases == 1
        assert bench_dict["suites"]["Glassware-Morph-Bench"]["execution_mode"] == "live_mcp"
        assert bench_dict["cases"][0]["execution_mode"] == "live_mcp"
        assert (
            tmp_path / "bench_live" / "glass_02_bordeaux_to_champagne_flute" / "base_input.glb"
        ).is_file()

    def test_cli_morph_live_and_simulate_flags(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("FORGEKIT_MCP_CLI", raising=False)

        # --live with unavailable forgekit-mcp must exit 30 cleanly with JSON error
        rc30, out30, _ = _capture_cli(
            [
                "--json",
                "morph",
                "--benchmark",
                "--suite",
                "glassware",
                "--live",
                "--forgekit-mcp-cmd",
                "/nonexistent/forgekit-mcp",
            ]
        )
        assert rc30 == int(ExitCode.BACKEND_UNAVAILABLE)
        payload30 = json.loads(out30)
        assert payload30["exit_code"] == 30

        # --live + --simulate together must exit 10
        rc10, out10, _ = _capture_cli(["--json", "morph", "--slice0", "--live", "--simulate"])
        assert rc10 == int(ExitCode.CONTRACT_ERROR)
        assert json.loads(out10)["exit_code"] == 10

        # --simulate explicitly stamps execution_mode == "simulated"
        out_file = tmp_path / "morph_sim.json"
        rc0, out0, _ = _capture_cli(
            [
                "--json",
                "morph",
                "--benchmark",
                "--suite",
                "glassware",
                "--simulate",
                "--out",
                str(out_file),
            ]
        )
        assert rc0 == 0
        payload0 = json.loads(out0)
        assert payload0["execution_mode"] == "simulated"
        assert payload0["all_passed"] is True
        assert out_file.is_file()


# ---------------------------------------------------------------------------
# 2. Couture-Bench (SYN-RFC-0073 G-CHS-01 .. G-CHS-06) & NEG-M90-04
# ---------------------------------------------------------------------------


class TestCoutureBenchGates:
    """Verify Couture-Bench batch evaluator, manifest_v1.json, CLI, and negative traps."""

    def test_manifest_v1_covers_all_7_categories_and_passes_all_6_gates(
        self,
        tmp_path: Path,
    ) -> None:
        manifest = CoutureBenchManifest.from_json(COUTURE_MANIFEST)
        assert len(manifest.assets) == 7
        assert {a.category for a in manifest.assets} == set(COUTURE_CATEGORIES)

        report = run_couture_bench(
            COUTURE_MANIFEST,
            mode="replay",
            commercial_only=True,
            output_dir=tmp_path / "couture_out",
        )
        assert report.passed is True
        assert report.exit_code == 0
        assert report.total_assets == 7
        assert report.passed_assets == 7
        assert report.failed_gate_ids == ()
        for gid in COUTURE_BENCH_GATE_IDS:
            assert report.gate_pass_counts[gid] == 7
        assert (tmp_path / "couture_out" / "couture_bench_scorecard.json").is_file()

    def test_cli_run_couture_bench_fast_and_replay_exit_0(self, tmp_path: Path) -> None:
        out_fast = tmp_path / "fast"
        proc_fast = _run_script(
            "scripts/run_couture_bench.py",
            [
                "--manifest",
                str(COUTURE_MANIFEST),
                "--mode",
                "fast",
                "--commercial-only",
                "--output-dir",
                str(out_fast),
                "--json",
            ],
        )
        assert proc_fast.returncode == 0, proc_fast.stderr + proc_fast.stdout
        fast_payload = json.loads(proc_fast.stdout)
        assert fast_payload["passed"] is True
        assert fast_payload["total_assets"] == 3
        assert (out_fast / "couture_bench_scorecard.json").is_file()

        proc_replay = _run_script(
            "scripts/run_couture_bench.py",
            [
                "--manifest",
                str(COUTURE_MANIFEST),
                "--mode",
                "replay",
                "--commercial-only",
                "--json",
            ],
        )
        assert proc_replay.returncode == 0, proc_replay.stderr + proc_replay.stdout
        replay_payload = json.loads(proc_replay.stdout)
        assert replay_payload["passed"] is True
        assert replay_payload["total_assets"] == 7

    def test_neg_m90_04_flat_constant_roughness_grid_triggers_g_chs_02_exit_40(
        self,
        tmp_path: Path,
    ) -> None:
        flat_grid = [[0.55] * 64 for _ in range(64)]

        # 1) Python API override
        report = run_couture_bench(
            COUTURE_MANIFEST,
            mode="replay",
            commercial_only=True,
            categories=("blouse",),
            roughness_overrides={"blouse": {"silk_blouse_shell": flat_grid}},
        )
        assert report.passed is False
        assert report.exit_code == 40
        assert "G-CHS-02" in report.failed_gate_ids
        assert report.asset_results[0].gate_results["G-CHS-02"].passed is False

        # 2) End-to-end CLI with a real flat .npy file on disk -> Exit 40
        tampered_dir = tmp_path / "flat_fixture"
        tampered_dir.mkdir(parents=True)
        flat_npy = tampered_dir / "flat_roughness.npy"
        np.save(flat_npy, np.full((64, 64), 0.55, dtype=np.float32))
        raw_manifest = json.loads(COUTURE_MANIFEST.read_text(encoding="utf-8"))
        blouse_entry = next(a for a in raw_manifest["assets"] if a["category"] == "blouse")
        blouse_entry["mesh_relpath"] = str(
            (REPO_ROOT / "data/fixtures/couture_v1" / blouse_entry["mesh_relpath"]).resolve()
        )
        blouse_entry["part_roughness_npy"]["silk_blouse_shell"] = str(flat_npy.resolve())
        blouse_entry["part_roughness_npy"]["placket_buttons_hardware"] = str(
            (
                REPO_ROOT
                / "data/fixtures/couture_v1"
                / blouse_entry["part_roughness_npy"]["placket_buttons_hardware"]
            ).resolve()
        )
        blouse_entry["part_roughness_sha256"] = {}
        raw_manifest["fixtures_root"] = str(tampered_dir.resolve())
        raw_manifest["assets"] = [blouse_entry]
        bad_manifest = tampered_dir / "manifest_flat.json"
        bad_manifest.write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")

        proc = _run_script(
            "scripts/run_couture_bench.py",
            [
                "--manifest",
                str(bad_manifest),
                "--mode",
                "replay",
                "--commercial-only",
                "--skip-sha256",
                "--json",
            ],
        )
        assert proc.returncode == 40, proc.stderr + proc.stdout
        payload = json.loads(proc.stdout)
        assert payload["exit_code"] == 40
        assert "G-CHS-02" in payload["failed_gate_ids"]

    def test_g_chs_06_non_commercial_spdx_triggers_exit_10(self, tmp_path: Path) -> None:
        # 1) Python API override
        report = run_couture_bench(
            COUTURE_MANIFEST,
            mode="replay",
            commercial_only=True,
            categories=("footwear",),
            spdx_overrides={"footwear": "CC-BY-NC-4.0"},
        )
        assert report.passed is False
        assert report.exit_code == 10
        assert "G-CHS-06" in report.failed_gate_ids
        assert report.asset_results[0].gate_results["G-CHS-06"].passed is False

        # 2) End-to-end CLI with NC license in manifest -> Exit 10
        raw_manifest = json.loads(COUTURE_MANIFEST.read_text(encoding="utf-8"))
        raw_manifest["fixtures_root"] = str((REPO_ROOT / "data/fixtures/couture_v1").resolve())
        raw_manifest["assets"][0]["spdx_license"] = "CC-BY-NC-SA-4.0"
        nc_manifest = tmp_path / "manifest_nc.json"
        nc_manifest.write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")

        proc = _run_script(
            "scripts/run_couture_bench.py",
            [
                "--manifest",
                str(nc_manifest),
                "--mode",
                "fast",
                "--commercial-only",
                "--json",
            ],
        )
        assert proc.returncode == 10, proc.stderr + proc.stdout
        payload = json.loads(proc.stdout)
        assert payload["exit_code"] == 10
        assert "G-CHS-06" in payload["failed_gate_ids"]

    def test_g_chs_03_04_05_and_sha256_mismatch_exit_20(self, tmp_path: Path) -> None:
        # G-CHS-03: clipped white albedo > 0.90 -> Exit 40
        rep_alb = run_couture_bench(
            COUTURE_MANIFEST,
            categories=("skirt",),
            albedo_overrides={"skirt": (0.10, 0.99)},
        )
        assert rep_alb.exit_code == 40
        assert "G-CHS-03" in rep_alb.failed_gate_ids

        # G-CHS-04: MikkTSpace flag False -> Exit 40
        rep_mikk = run_couture_bench(
            COUTURE_MANIFEST,
            categories=("skirt",),
            mikk_t_space_overrides={"skirt": False},
        )
        assert rep_mikk.exit_code == 40
        assert "G-CHS-04" in rep_mikk.failed_gate_ids

        # G-CHS-05: low UV mask coverage (<50%) -> Exit 40
        sparse_mask = [[(x < 16 and y < 16) for x in range(64)] for y in range(64)]
        rep_uv = run_couture_bench(
            COUTURE_MANIFEST,
            categories=("skirt",),
            uv_mask_overrides={"skirt": {"slit_pencil_skirt_shell": sparse_mask}},
        )
        assert rep_uv.exit_code == 40
        assert "G-CHS-05" in rep_uv.failed_gate_ids

        # SHA-256 mismatch -> AssetNotFoundError (Exit 20)
        raw_manifest = json.loads(COUTURE_MANIFEST.read_text(encoding="utf-8"))
        raw_manifest["fixtures_root"] = str((REPO_ROOT / "data/fixtures/couture_v1").resolve())
        raw_manifest["assets"][0]["mesh_sha256"] = "0" * 64
        bad_sha_manifest = tmp_path / "manifest_bad_sha.json"
        bad_sha_manifest.write_text(json.dumps(raw_manifest, indent=2), encoding="utf-8")
        with pytest.raises(AssetNotFoundError) as exc_sha:
            run_couture_bench(bad_sha_manifest, categories=("footwear",))
        assert exc_sha.value.exit_code == ExitCode.RESOURCE_MISSING


# ---------------------------------------------------------------------------
# 3. Lowercase justfile All 9 Benchmark Suites Parser Verification
# ---------------------------------------------------------------------------


def _parse_justfile_recipes(text: str) -> dict[str, list[str]]:
    """Parse top-level recipe names and their indented command bodies from a justfile."""
    recipes: dict[str, list[str]] = {}
    current: str | None = None
    recipe_header = re.compile(r"^([a-z][a-z0-9_-]*)(?:\s+[^:#]*)?:(.*)$")
    for line in text.splitlines():
        if line.startswith((" ", "\t")):
            if current is not None and line.strip():
                recipes[current].append(line.strip())
            continue
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(("set ", "import")):
            current = None
            continue
        m = recipe_header.match(stripped)
        if m:
            current = m.group(1)
            recipes[current] = []
        else:
            current = None
    return recipes


class TestJustfileNineBenchmarkSuites:
    """Verify lowercase justfile covers all 9 benchmark suite families and valid scripts."""

    def test_all_9_benchmark_suite_groups_exist_and_reference_valid_scripts(self) -> None:
        assert JUSTFILE_PATH.is_file(), "Missing root lowercase justfile"
        recipes = _parse_justfile_recipes(JUSTFILE_PATH.read_text(encoding="utf-8"))

        expected_9_suites: dict[str, tuple[str, ...]] = {
            "MotionBench": (
                "motion-bench-fast",
                "motion-bench-replay",
                "motion-bench-weekly",
                "motion-bench-stage-open",
            ),
            "ReconBench": (
                "recon-bench-fast",
                "recon-bench-replay",
                "recon-bench-weekly",
            ),
            "FaceTexBench": (
                "face-tex-bench-fast",
                "face-tex-bench-replay",
                "face-tex-bench-weekly",
                "face-tex-bench-v2-fast",
                "face-tex-bench-v2-replay",
                "face-tex-bench-v2-weekly",
                "face-tex-bench-v2-gnm",
            ),
            "Synapse-Bench": (
                "synapse-bench-fast",
                "synapse-bench-replay",
                "synapse-bench-weekly",
            ),
            "DomainRecon": (
                "domain-recon-bench-fast",
                "domain-recon-bench-replay",
                "domain-recon-bench-weekly",
            ),
            "Jev-Eval-Bench": ("jev-eval-bench",),
            "Recon-E2E": ("recon-e2e-eval",),
            "Couture-Bench": (
                "couture-bench-fast",
                "couture-bench-replay",
            ),
            "OmniMorph": (
                "morph-bench-sim",
                "morph-bench-live",
            ),
        }
        assert len(expected_9_suites) == 9

        # Existing core recipes remain intact
        for core_target in ("default", "py-lint", "py-test", "build-native"):
            assert core_target in recipes, f"Core justfile target missing: {core_target}"

        script_pat = re.compile(r"\b(scripts/[A-Za-z0-9_./-]+\.py)\b")
        bench_file_pat = re.compile(r"\b(benchmarks/[A-Za-z0-9_./-]+\.json)\b")

        for suite_name, target_names in expected_9_suites.items():
            for target in target_names:
                assert target in recipes, (
                    f"Missing justfile target '{target}' for suite {suite_name}"
                )
                body = "\n".join(recipes[target])
                assert body, f"Empty justfile recipe body for '{target}'"

                # Every referenced script or benchmark JSON file MUST exist on disk
                for script_rel in script_pat.findall(body):
                    assert (REPO_ROOT / script_rel).is_file(), (
                        f"justfile target '{target}' references nonexistent script: {script_rel}"
                    )
                for bench_rel in bench_file_pat.findall(body):
                    assert (REPO_ROOT / bench_rel).is_file(), (
                        f"justfile target '{target}' references nonexistent manifest/bundle: {bench_rel}"
                    )

        # Spot-check key wiring contracts
        assert "benchmarks/jev_eval_bench/blind_eval_bundle_v1.json" in "\n".join(
            recipes["jev-eval-bench"]
        )
        assert "scripts/run_couture_bench.py" in "\n".join(recipes["couture-bench-fast"])
        assert "benchmarks/couture_bench/manifest_v1.json" in "\n".join(
            recipes["couture-bench-replay"]
        )
        assert "--simulate" in "\n".join(recipes["morph-bench-sim"])
        assert "--live" in "\n".join(recipes["morph-bench-live"])
