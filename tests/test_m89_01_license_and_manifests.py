"""Regression and NEG-M89-01 compliance tests for PR-M89-01.

Verifies:
1. MotionBench-v1 manifest explicit ``commercial_allowed`` flags, corrected
   Bandai/LAFAN1/SFU/GVHMR/Mixamo licenses, and ``select_clips(commercial_only=True)``.
2. Removal of Mixamo from public HF ``assets/assets_manifest.json`` and 100%
   SHA-256 reconciliation with ``data/manifests/benchmark_assets_manifest.json``.
3. Commercial-safe recipe lanes for all 4 domains in
   ``benchmarks/recon_bench/domains/recipes_domains_v1.yaml``.
4. Non-recon exclusion (``wan4_open``, ``vdm_upscaler_8k``) in
   ``jev_defect_factory.py`` and NC model bans in ``quadforge_tracks.py``.
5. Repository-level ``data/manifests/decontam_simhash.lock.json`` loading and
   end-to-end anti-contamination collision quarantine in both
   ``jev_defect_factory`` (NEG-106-03) and ``quad_corpus_ingestor`` (NEG-105-06).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from synapse.bench.motion_bench import (
    MotionBenchClip,
    MotionBenchManifest,
    is_commercial_motion_license,
    is_mixamo_character_rig,
)
from synapse.errors import ContractValidationError
from synapse.training.jev_defect_factory import (
    _NON_RECON_STUDIO_SERVICES,
    COMMERCIAL_RECON_MODEL_IDS,
    JevCorpusCompileConfig,
    JevDefectSample,
    compile_jev_defect_corpus,
    is_commercial_recon_model,
)
from synapse.training.quad_corpus_ingestor import (
    FMeshV2Data,
    QuadCorpusIngestConfig,
    RawQuadAssetInput,
    ingest_and_package_quad_corpus,
    load_decontam_lock,
    write_fmesh_v2,
)
from synapse.training.quadforge_tracks import (
    TIER_C_FORBIDDEN_BASE_MODELS,
    QuadForgeTrackTrainer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
MOTION_MANIFEST_PATH = REPO_ROOT / "benchmarks" / "motion_bench" / "manifest_v1.json"
ASSETS_MANIFEST_PATH = REPO_ROOT / "assets" / "assets_manifest.json"
BENCHMARK_ASSETS_MANIFEST_PATH = REPO_ROOT / "data" / "manifests" / "benchmark_assets_manifest.json"
DOMAIN_RECIPES_PATH = (
    REPO_ROOT / "benchmarks" / "recon_bench" / "domains" / "recipes_domains_v1.yaml"
)
RECON_MANIFEST_PATH = REPO_ROOT / "benchmarks" / "recon_bench" / "manifest_v1.json"
DECONTAM_LOCK_PATH = REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"

_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


# ---------------------------------------------------------------------------
# 1. MotionBench-v1 License Audit & commercial_only Filtering (NEG-M89-01)
# ---------------------------------------------------------------------------


def test_motion_bench_manifest_fixes_nc_clips_and_filters_commercial_only() -> None:
    raw = json.loads(MOTION_MANIFEST_PATH.read_text(encoding="utf-8"))
    assert len(raw["clips"]) == 22
    for entry in raw["clips"]:
        assert isinstance(entry.get("commercial_allowed"), bool), (
            f"Clip {entry['clip_id']} must explicitly set boolean commercial_allowed"
        )
        assert isinstance(entry.get("license"), str) and entry["license"].strip()

    manifest = MotionBenchManifest.from_json(MOTION_MANIFEST_PATH)
    by_id = {c.clip_id: c for c in manifest.clips}

    # Exact upstream NC/Academic licenses for the 7 previously mislabeled clips.
    expected_nc_licenses = {
        "A06": "SFU-Academic",
        "C01": "CC-BY-NC-ND-4.0",
        "C02": "SFU-Academic",
        "C03": "CC-BY-NC-ND-4.0",
        "E01": "CC-BY-NC-ND-4.0",
        "E02": "SFU-Academic",
        "E03": "SFU-Academic",
    }
    for cid, expected_lic in expected_nc_licenses.items():
        clip = by_id[cid]
        assert clip.license == expected_lic
        assert clip.license_spdx == expected_lic
        assert clip.commercial_allowed is False

    # B01 (gvhmr_demo) & ALL Soldier/Michelle Mixamo-origin clips (incl. D01, F01-F03) must not be commercial_allowed.
    mixamo_clip_ids = (
        "A01",
        "A02",
        "A03",
        "A04",
        "A05",
        "C04",
        "D01",
        "D02",
        "F01",
        "F02",
        "F03",
    )
    for cid in mixamo_clip_ids:
        assert by_id[cid].license == "Adobe-Mixamo-ToS", (
            f"Mixamo rig clip {cid} must declare license='Adobe-Mixamo-ToS'"
        )
        assert by_id[cid].commercial_allowed is False, (
            f"Mixamo rig clip {cid} must have commercial_allowed=False"
        )
    assert by_id["B01"].commercial_allowed is False

    # NEG-M89-01: select_clips(commercial_only=True) returns zero Bandai/LAFAN1/SFU/Mixamo clips.
    commercial_all = manifest.select_clips(commercial_only=True)
    assert commercial_all == []
    assert all(not is_mixamo_character_rig(c.character_rig) for c in commercial_all)

    fast_commercial = manifest.select_clips("fast", commercial_only=True)
    assert fast_commercial == []

    # Mixed manifest with a genuine procedural humanoid_53 Apache-2.0 clip keeps ONLY commercial non-Mixamo clips.
    procedural_clip = MotionBenchClip(
        clip_id="P01",
        name="procedural_humanoid53_walk",
        tier="tier_d_adversarial",
        source_type="adversarial",
        character_rig="humanoid_53",
        camera_mode="static",
        frame_count=30,
        fps=30.0,
        modality="skeleton_only",
        suites=("fast", "cpu-replay", "gpu-weekly-all"),
        license="Apache-2.0",
        commercial_allowed=True,
    )
    mixed_manifest = MotionBenchManifest(
        version=manifest.version,
        drive_root=manifest.drive_root,
        default_renderer=manifest.default_renderer,
        clips=(*manifest.clips, procedural_clip),
    )
    mixed_comm = mixed_manifest.select_clips(commercial_only=True)
    assert [c.clip_id for c in mixed_comm] == ["P01"]
    assert all(
        c.commercial_allowed
        and is_commercial_motion_license(c.license)
        and not is_mixamo_character_rig(c.character_rig)
        for c in mixed_comm
    )


def test_motion_bench_clip_rejects_commercial_flag_with_nc_license() -> None:
    with pytest.raises(ContractValidationError, match="NEG-M89-01"):
        MotionBenchClip(
            clip_id="BAD_NC",
            name="bad_lafan1",
            tier="tier_c_mocap_gt",
            source_type="classic_mocap_gt",
            character_rig="Soldier.glb",
            camera_mode="static",
            frame_count=60,
            fps=30.0,
            license="CC-BY-NC-ND-4.0",
            commercial_allowed=True,
        )

    with pytest.raises(ContractValidationError, match="NEG-M89-01"):
        MotionBenchClip.from_dict(
            {
                "clip_id": "BAD_SFU",
                "name": "bad_sfu",
                "tier": "tier_e_complex",
                "source_type": "classic_mocap_gt",
                "license": "SFU-Academic",
                "commercial_allowed": True,
            }
        )

    # Mixamo rig (Soldier.glb / Michelle.glb) MUST be rejected even with Apache-2.0 license.
    for mixamo_rig in ("Soldier.glb", "Michelle.glb", "Soldier.glb+Michelle.glb"):
        with pytest.raises(ContractValidationError, match="NEG-M89-01"):
            MotionBenchClip(
                clip_id="BAD_MIXAMO_RIG",
                name="bad_mixamo_rig",
                tier="tier_f_multi_person",
                source_type="classic_mocap_gt",
                character_rig=mixamo_rig,
                camera_mode="static",
                frame_count=60,
                fps=30.0,
                license="Apache-2.0",
                commercial_allowed=True,
            )

    # Omitted commercial_allowed defaults fail-closed to False without crashing legacy callers.
    legacy = MotionBenchClip.from_dict(
        {
            "clip_id": "LEG01",
            "name": "legacy_entry",
            "tier": "tier_g_open_real_gt",
            "source_type": "open_benchmark_gt",
            "license": "Non-Commercial Academic Research",
        }
    )
    assert legacy.commercial_allowed is False


# ---------------------------------------------------------------------------
# 2. Public HF Manifest & SHA-256 Reconciliation (NEG-M89-01)
# ---------------------------------------------------------------------------


def test_assets_manifest_excludes_mixamo_and_reconciles_sha256_with_benchmark_manifest() -> None:
    l_asset = json.loads(ASSETS_MANIFEST_PATH.read_text(encoding="utf-8"))
    bench_manifest = json.loads(BENCHMARK_ASSETS_MANIFEST_PATH.read_text(encoding="utf-8"))

    packages = l_asset["packages"]
    assert "mixamo_dynamics" not in packages
    for pkg_name, pkg in packages.items():
        blob = json.dumps(pkg).lower()
        assert "mixamo" not in pkg_name.lower()
        assert "mixamo" not in blob

    by_rel_path = {a["relative_path"]: a for a in bench_manifest["assets"]}

    # Every public L-Asset package must reconcile archive sha256 == vital_file sha256 == benchmark_assets_manifest sha256.
    for pkg_name in ("gso_starter", "objaverse_eval", "vbench_prompts"):
        pkg = packages[pkg_name]
        vital = pkg["vital_file"]
        assert pkg["sha256"] == vital["sha256"], f"{pkg_name} package vs vital_file sha256 conflict"
        rel_path = f"{pkg['install_dir']}/{vital['name']}"
        assert rel_path in by_rel_path, (
            f"{rel_path} missing from data/manifests/benchmark_assets_manifest.json"
        )
        assert by_rel_path[rel_path]["sha256"] == vital["sha256"], (
            f"SHA-256 mismatch between assets_manifest.json and benchmark_assets_manifest.json for {rel_path}"
        )

    # Verify vbench_prompts hash matches live CANONICAL_VBENCH_PROMPTS generator output.
    sys.path.insert(0, str(REPO_ROOT))
    from scripts.prepare_benchmark_assets import CANONICAL_VBENCH_PROMPTS

    expected_vbench_bytes = json.dumps(
        CANONICAL_VBENCH_PROMPTS, indent=2, ensure_ascii=False
    ).encode("utf-8")
    expected_vbench_sha = hashlib.sha256(expected_vbench_bytes).hexdigest()
    assert packages["vbench_prompts"]["vital_file"]["sha256"] == expected_vbench_sha
    assert (
        by_rel_path["data/benchmarks/vbench_prompts/prompts_per_dimension.json"]["sha256"]
        == expected_vbench_sha
    )

    # Verify Mixamo Drive-only note reconciles SHA-256 and carries no public HF URL.
    restricted = l_asset.get("restricted_packages_moved_to_drive", {})
    assert "mixamo_dynamics" in restricted
    mix_note = restricted["mixamo_dynamics"]
    assert "hf_repo" not in mix_note and "hf_filename" not in mix_note
    assert mix_note["spdx_tier"] == "non_commercial_drive_only"
    assert (
        mix_note["vital_file"]["sha256"]
        == by_rel_path["data/benchmarks/mixamo_dynamics/Action_Idle_To_Standing_Idle.fbx"]["sha256"]
    )
    mixamo_entries = [
        a
        for a in bench_manifest["assets"]
        if a["relative_path"].startswith("data/benchmarks/mixamo_dynamics/")
    ]
    assert len(mixamo_entries) == 10
    for entry in mixamo_entries:
        assert entry.get("commercial_allowed") is False
        assert entry.get("public_hf_allowed") is False
        assert entry.get("spdx_tier") == "non_commercial_drive_only"


# ---------------------------------------------------------------------------
# 3. Domain Recon Recipes Commercial-Safe Lanes
# ---------------------------------------------------------------------------


def test_domain_recipes_have_explicit_commercial_flags_and_four_commercial_lanes() -> None:
    data = json.loads(DOMAIN_RECIPES_PATH.read_text(encoding="utf-8"))
    recipes = data["recipes"]
    nc_models = {"hairstep_strand_v1", "hunyuan3d_part", "diffusion_renderer_cosmos_7b"}

    commercial_domains: set[str] = set()
    nc_domains: set[str] = set()
    for recipe in recipes:
        assert isinstance(recipe.get("commercial_allowed"), bool), (
            f"Recipe {recipe['recipe_id']} missing boolean commercial_allowed"
        )
        referenced_models = {
            str(recipe.get(k, ""))
            for k in ("primary_model", "part_refiner", "delighter", "strand_solver")
            if recipe.get(k)
        }
        uses_nc = bool(referenced_models & nc_models)
        if uses_nc:
            assert recipe["commercial_allowed"] is False, (
                f"Recipe {recipe['recipe_id']} uses NC models {referenced_models & nc_models} "
                "but declares commercial_allowed=True"
            )
            nc_domains.add(recipe["domain"])
        if recipe["commercial_allowed"]:
            assert not uses_nc
            commercial_domains.add(recipe["domain"])

    expected_domains = {"hair_groom", "apparel", "footwear", "jewelry"}
    assert commercial_domains == expected_domains
    assert nc_domains == expected_domains


# ---------------------------------------------------------------------------
# 4. Training Model Gates (jev_defect_factory & quadforge_tracks)
# ---------------------------------------------------------------------------


def test_jev_defect_factory_excludes_wan4_and_vdm_and_quadforge_forbids_nc_models() -> None:
    assert {"wan4_open", "vdm_upscaler_8k"} <= _NON_RECON_STUDIO_SERVICES
    assert not is_commercial_recon_model("wan4_open")
    assert not is_commercial_recon_model("vdm_upscaler_8k")
    assert (
        frozenset({"instantmesh", "triposg", "trellis", "trellis2"}) == COMMERCIAL_RECON_MODEL_IDS
    )

    required_forbidden = {
        "diffusion_renderer",
        "gvhmr_motion",
        "hairstep_strand_v1",
        "hunyuan3d_part",
    }
    assert required_forbidden <= TIER_C_FORBIDDEN_BASE_MODELS

    trainer = QuadForgeTrackTrainer()
    for bad_model in sorted(required_forbidden):
        with pytest.raises(ContractValidationError, match="NEG-105-01"):
            trainer.prepare_run_plan(
                "a1",
                anchor_count=40,
                synthetic_count=60,
                target_tier="Tier-C",
                base_model_override=bad_model,
            )


# ---------------------------------------------------------------------------
# 5. Real data/manifests/decontam_simhash.lock.json & NEG-106-03 / NEG-105-06
# ---------------------------------------------------------------------------


def test_repo_decontam_simhash_lock_loads_and_triggers_collision_quarantine(
    tmp_path: Path,
) -> None:
    assert DECONTAM_LOCK_PATH.is_file(), f"Missing {DECONTAM_LOCK_PATH}"
    lock = load_decontam_lock(DECONTAM_LOCK_PATH)
    recon_manifest = json.loads(RECON_MANIFEST_PATH.read_text(encoding="utf-8"))

    assert lock.schema_version == "decontam_simhash_lock_v1"
    assert lock.hamming_threshold == 6
    assert "recon-bench-v1" in lock.locked_benchmarks
    recon_entries = [e for e in lock.entries if e.benchmark == "recon-bench-v1"]
    assert len(recon_entries) == len(recon_manifest["assets"]) == 24
    assert len(lock.entries) >= 24

    by_task = {e.task_id: e for e in recon_entries}
    for asset in recon_manifest["assets"]:
        tid = f"{asset['asset_id']}_{asset['name']}"
        assert tid in by_task
        entry = by_task[tid]
        assert entry.sha256 == asset["gt_mesh_sha256"]
        assert entry.geometry_simhash64 == f"0x{int(asset['simhash64']):016x}"

    # Direct collision checks: exact SimHash, Hamming=3 (<6), exact SHA-256, and distant clean hash.
    r01 = by_task["R01_chamfer_cube"]
    r01_int = int(r01.geometry_simhash64, 16)
    near_hex = f"0x{(r01_int ^ 0x7):016x}"  # Hamming distance 3 < 6

    hit_exact = lock.find_collision(geometry_simhash64=r01.geometry_simhash64)
    assert hit_exact is not None and hit_exact[0].task_id == "R01_chamfer_cube"

    hit_near = lock.find_collision(geometry_simhash64=near_hex)
    assert hit_near is not None and "simhash_hamming_lt_6" in hit_near[1]

    # Pick a clean hash guaranteed Hamming >= 6 from every lock entry (complement of R01).
    clean_hex = f"0x{(r01_int ^ 0xFFFFFFFFFFFFFFFF):016x}"
    assert lock.find_collision(geometry_simhash64=clean_hex) is None

    hit_sha = lock.find_collision(geometry_simhash64=clean_hex, sha256=r01.sha256)
    assert hit_sha is not None and hit_sha[1] == "sha256_exact_collision"

    # End-to-end NEG-106-03 check in jev_defect_factory with the real repo lock file.
    jev_res = compile_jev_defect_corpus(
        [
            JevDefectSample(
                sample_id="s_collide",
                canonical_asset_id="asset_leaked",
                engine="E1",
                source_recon_model_id="trellis2",
                spdx_license="MIT",
                geometry_simhash64=near_hex,
                prompt_text="Inspect this multi-view 3D render for floating debris.",
                probe_severities={"floating_debris": 0.5},
                view_payloads={"global_4view": _TINY_PNG},
            ),
            JevDefectSample(
                sample_id="s_clean",
                canonical_asset_id="asset_clean",
                engine="E1",
                source_recon_model_id="trellis2",
                spdx_license="MIT",
                geometry_simhash64=clean_hex,
                prompt_text="Inspect this multi-view 3D render for floating debris.",
                probe_severities={"floating_debris": 0.2},
                view_payloads={"global_4view": _TINY_PNG},
            ),
        ],
        JevCorpusCompileConfig(
            output_dir=tmp_path / "jev_out",
            decontam_lock_path=DECONTAM_LOCK_PATH,
            target_tier="Tier-C",
            target_shard_bytes=2048,
            allow_small_test_shards=True,
        ),
    )
    assert jev_res.quarantined_decontam_count == 1
    assert sum(jev_res.split_counts.values()) == 1

    # End-to-end NEG-105-06 check in quad_corpus_ingestor with the real repo lock file.
    quad_mesh = FMeshV2Data(
        vertices=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        face_counts=(4,),
        poly_indices=(0, 1, 2, 3),
    )
    fmesh_path = tmp_path / "quad.fmesh.bin"
    fmesh_path.write_bytes(write_fmesh_v2(quad_mesh))
    quad_res = ingest_and_package_quad_corpus(
        [
            RawQuadAssetInput(
                sample_id="q_collide",
                canonical_asset_id="q_leaked",
                source_path=fmesh_path,
                spdx_license="CC0-1.0",
                geometry_simhash64=near_hex,
                quad_score=0.95,
            ),
            RawQuadAssetInput(
                sample_id="q_clean",
                canonical_asset_id="q_clean_asset",
                source_path=fmesh_path,
                spdx_license="CC0-1.0",
                geometry_simhash64=clean_hex,
                quad_score=0.95,
            ),
        ],
        QuadCorpusIngestConfig(
            output_dir=tmp_path / "quad_out",
            decontam_lock_path=DECONTAM_LOCK_PATH,
            target_tier="Tier-C",
            target_shard_bytes=2048,
            allow_small_test_shards=True,
        ),
    )
    assert quad_res.quarantined_decontam_count == 1
    assert [r.sample_id for r in quad_res.accepted_records] == ["q_clean"]


def test_verify_decontam_lock_cli_pass_and_negative_gates(tmp_path: Path) -> None:
    """Standalone scripts/verify_decontam_lock.py verifies schema, hex64, dummy hashes, and parity."""
    script = REPO_ROOT / "scripts" / "verify_decontam_lock.py"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")}

    # 1. Clean repo lock -> Exit 0
    proc_ok = subprocess.run(
        [sys.executable, str(script), "--json"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0, proc_ok.stderr + proc_ok.stdout
    ok_payload = json.loads(proc_ok.stdout)
    assert ok_payload["ok"] is True
    assert ok_payload["exit_code"] == 0
    assert ok_payload["benchmarks"]["recon-bench-v1"] == 24
    assert ok_payload["benchmarks"]["face-tex-bench-v2"] == 28

    # 2. Missing lock file -> Exit 20
    proc_missing = subprocess.run(
        [sys.executable, str(script), "--lock-path", str(tmp_path / "missing.lock.json"), "--json"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_missing.returncode == 20
    missing_payload = json.loads(proc_missing.stdout)
    assert missing_payload["exit_code"] == 20
    assert missing_payload["agent_fix_hint"]

    # 3. Sequential dummy hashes + bad hex format + parity mismatch -> Exit 10
    raw_lock = json.loads(DECONTAM_LOCK_PATH.read_text(encoding="utf-8"))
    raw_lock["entries"][0]["geometry_simhash64"] = "0x0000000000000001"
    raw_lock["entries"][1]["geometry_simhash64"] = "0x0000000000000002"
    raw_lock["entries"][2]["geometry_simhash64"] = "0x0000000000000003"
    raw_lock["entries"][3]["geometry_simhash64"] = "not-a-hex64"
    bad_lock = tmp_path / "bad_decontam.lock.json"
    bad_lock.write_text(json.dumps(raw_lock, indent=2), encoding="utf-8")

    proc_bad = subprocess.run(
        [sys.executable, str(script), "--lock-path", str(bad_lock), "--json"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_bad.returncode == 10
    bad_payload = json.loads(proc_bad.stdout)
    assert bad_payload["ok"] is False
    assert bad_payload["exit_code"] == 10
    assert bad_payload["agent_fix_hint"]
    joined = "\n".join(bad_payload["errors"])
    assert "placeholder" in joined or "sequential" in joined
    assert "must match 0x[0-9a-f]{16}" in joined
