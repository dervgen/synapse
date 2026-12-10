"""Regression & negative tests for PR-M101-02 (NEG-M101-02).

Verifies:
1. ``scripts/verify_decontam_lock.py --require-2d-space --json`` covers all 7 canonical
   benchmarks (124 entries: 110 ``geometry_3d`` + 14 ``image_perceptual_2d``).
2. ``wgp-calib-v1`` lock entries match live compiled 3D ``compute_geometry_simhash64``
   and on-disk ``.wgp`` SHA-256 digests.
3. Tampering with ``blueprint-bench-v1``, ``wgp-roundtrip-bench-v1``, or ``wgp-calib-v1``
   entries fails ``verify_decontam_lock`` with ExitCode 10.
4. ``tools/architecture_hygiene_guard.py`` rejects any ``Tier-G`` baseline claiming
   ``is_synthetic_fixture=true`` (``BASELINE-TIER-G-SYNTHETIC``) and rejects missing
   or invalid ``provenance_tier`` (``BASELINE-PROVENANCE-TIER``).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from synapse.errors import ExitCode
from synapse.metrics.recon_fidelity import compute_geometry_simhash64
from synapse.models._decontam_ext import REQUIRED_SEVEN_BENCHMARKS
from synapse.models.decontam import load_decontam_lock
from synapse.recon.wgp_geo import compile_wgp_geo_blueprint, parse_wgp_geo_dsl

from scripts.verify_decontam_lock import verify_decontam_lock
from tools.architecture_hygiene_guard import run_hygiene_guard

REPO_ROOT = Path(__file__).resolve().parent.parent
DECONTAM_LOCK = REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"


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

    # 1. Corrupt wgp-calib-v1 sha256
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

    # 2. Drop a blueprint-bench-v1 slot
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

    # 3. Corrupt wgp-roundtrip-bench-v1 sha256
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
