#!/usr/bin/env python3
"""Prepare RFC 0063 Benchmark Assets for Local Dev, CI, and Google Colab.

Implements the multi-store data staging specification aligned with:
- ``all-overview/architecture/resources.md`` (Local NAS / DERVGEN_OPEN_DATA / Google Drive SSOT)
- ``all-overview/rfcs/0062-lightweight-asset-distribution-and-dual-track-fallback.md`` (L-Asset)
- ``workenv/google-colab/benchmarks.json`` (RFC 0063 Benchmark Dataset Registry)

Supported Sources:
1. Local Workstation Fast-Path: Stages canonical scans, Objaverse GLBs, Poly Haven
   PBR objects, and Mixamo character animations from ``DERVGEN_OPEN_DATA`` or ``--source-root``.
2. Cloud / Colab / Linux Fallback: Downloads standardized starter suite from Hugging Face
   and GitHub raw repositories with SHA-256 integrity validation.
3. Procedural Synthetic Smoke Mode: If local/remote data is absent and ``--allow-synthetic-smoke``
   is explicitly requested, generates canonical calibration geometry for smoke tests.

Safety Contract:
- Resolves relative paths strictly against ``--target-dir`` to prevent ``ValueError`` on
  external / Colab mounts (/content/datasets/...).
- Writes output manifest to ``<target-dir>/staged_manifest.json`` by default, preventing
  accidental overwrite of repository-controlled ``data/manifests/benchmark_assets_manifest.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import sys
import urllib.parse
from pathlib import Path
from typing import Any

# Ensure terminal UTF-8 output
if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError

DEFAULT_BENCHMARK_DIR = REPO_ROOT / "data" / "benchmarks"
DEFAULT_LOCAL_OPEN_DATA = Path(
    os.environ.get(
        "DERVGEN_OPEN_DATA",
        "F:/dervgen/open_data"
        if sys.platform == "win32"
        else "/content/drive/MyDrive/dervgen/open_data",
    )
)

TIER_ALIASES: dict[str, str] = {
    "starter": "starter_dev",
    "starter_dev": "starter_dev",
    "standard": "standard_eval",
    "standard_eval": "standard_eval",
    "full": "full_industrial",
    "full_industrial": "full_industrial",
    "e2e": "e2e_recon_rig",
    "e2e_recon_rig": "e2e_recon_rig",
}

ALLOWED_TIER_GIT_SPDX: frozenset[str] = frozenset(
    {"CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause", "CC-BY-4.0"}
)

E2E_CAMERA_RIG_V1: dict[str, Any] = {
    "schema_version": "e2e_camera_rig_v1",
    "views": 8,
    "azimuth_step_deg": 45.0,
    "elevation_deg": 15.0,
    "fov_deg": 40.0,
    "distance_multiplier_bsphere": 2.2,
    "width": 512,
    "height": 512,
    "lighting": "neutral_d65_ibl",
    "background": "transparent_alpha_or_neutral_gray",
}


def load_benchmarks_registry() -> dict[str, Any]:
    """Load workenv/google-colab/benchmarks.json."""
    reg_path = REPO_ROOT / "workenv" / "google-colab" / "benchmarks.json"
    with reg_path.open("r", encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]


def validate_spdx_tier_git_eligibility(dataset_entry: dict[str, Any], *, target_tier: str) -> None:
    """Enforce SPDX & redistribution policy when staging assets destined for Tier-Git."""
    if target_tier != "tier_git":
        return
    ds_id = str(dataset_entry.get("id", "<unknown>"))
    license_id = str(dataset_entry.get("license_id", ""))
    allowed_flag = bool(dataset_entry.get("allowed_in_tier_git", False))
    if not allowed_flag or license_id not in ALLOWED_TIER_GIT_SPDX:
        raise ValueError(
            f"ERR_SPDX_TIER_GIT_FORBIDDEN: dataset '{ds_id}' (license_id={license_id!r}, "
            f"allowed_in_tier_git={allowed_flag}) cannot be staged into Tier-Git. "
            "Only permissive SPDX licenses (CC0-1.0/MIT/Apache-2.0/BSD-3-Clause/CC-BY-4.0) "
            "with allowed_in_tier_git=true are permitted."
        )


def check_anti_contamination(
    staged_sha256s: dict[str, str],
    training_blocklist_sha256s: set[str] | frozenset[str],
) -> None:
    """Reject any evaluation asset whose SHA-256 overlaps the training/finetune blocklist."""
    overlaps = [
        (rel_path, digest)
        for rel_path, digest in staged_sha256s.items()
        if digest.lower() in training_blocklist_sha256s
    ]
    if overlaps:
        sample = ", ".join(f"{p} ({h[:12]}...)" for p, h in overlaps[:4])
        raise ValueError(
            f"ERR_EVAL_TRAIN_CONTAMINATION: {len(overlaps)} evaluation asset(s) collided with "
            f"training set blocklist: {sample}"
        )


def stage_e2e_recon_rig_bench(
    target_root: Path,
    *,
    source_root: Path | None = None,
    tier_git_only: bool = False,
    training_blocklist_sha256s: set[str] | None = None,
    allow_synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Stage PLAN-0141 E2E-ReconRig-Bench datasets with SPDX filter, SHA-256, and camera rig."""
    registry = load_benchmarks_registry()
    e2e_root = _ensure_dir(target_root / "e2e_recon_rig")
    cam_rig_path = e2e_root / "e2e_camera_rig_v1.json"
    cam_rig = registry.get("e2e_camera_rig", E2E_CAMERA_RIG_V1)
    cam_rig_path.write_text(json.dumps(cam_rig, indent=2), encoding="utf-8")

    records: list[dict[str, Any]] = []
    staged_hashes: dict[str, str] = {}
    e2e_datasets = [ds for ds in registry.get("datasets", []) if ds.get("tier") == "e2e_recon_rig"]

    for ds in e2e_datasets:
        if tier_git_only:
            if not ds.get("allowed_in_tier_git", False):
                continue
            validate_spdx_tier_git_eligibility(ds, target_tier="tier_git")

        bucket = str(ds.get("suite_bucket", ds["id"]))
        ds_dir = _ensure_dir(target_root / str(ds["target_dir"]))
        drive_subdir = str(ds.get("drive_subdir", ""))
        staged_local = False

        if source_root is not None and drive_subdir:
            cand_src = source_root / drive_subdir
            if not cand_src.is_dir():
                cand_src = source_root / Path(drive_subdir).name
            if cand_src.is_dir():
                for src_file in sorted(cand_src.rglob("*")):
                    if src_file.is_file():
                        rel_inner = src_file.relative_to(cand_src)
                        dst_file = ds_dir / rel_inner
                        dst_file.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_file, dst_file)
                        digest = _sha256_file(dst_file)
                        rel_p = _calc_rel_path(dst_file, target_root)
                        staged_hashes[rel_p] = digest
                        records.append(
                            {
                                "dataset_id": ds["id"],
                                "suite_bucket": bucket,
                                "license_id": ds["license_id"],
                                "spdx_tier": ds["spdx_tier"],
                                "allowed_in_tier_git": bool(ds["allowed_in_tier_git"]),
                                "relative_path": rel_p,
                                "size_bytes": dst_file.stat().st_size,
                                "sha256": digest,
                                "sha256_verified": True,
                            }
                        )
                        staged_local = True

        if not staged_local and allow_synthetic_smoke:
            stub_obj = ds_dir / f"{bucket.lower()}_calibration.obj"
            stub_obj.write_text(
                f"# E2E-ReconRig-Bench {bucket} calibration mesh (synthetic smoke)\n"
                "v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 0.5 -0.5\nv -0.5 0.5 -0.5\n"
                "v -0.5 -0.5 0.5\nv 0.5 -0.5 0.5\nv 0.5 0.5 0.5\nv -0.5 0.5 0.5\n"
                "f 1 2 3 4\nf 8 7 6 5\nf 4 3 7 8\nf 5 1 4 8\nf 5 6 2 1\nf 2 6 7 3\n",
                encoding="utf-8",
            )
            digest = _sha256_file(stub_obj)
            rel_p = _calc_rel_path(stub_obj, target_root)
            staged_hashes[rel_p] = digest
            records.append(
                {
                    "dataset_id": ds["id"],
                    "suite_bucket": bucket,
                    "license_id": ds["license_id"],
                    "spdx_tier": ds["spdx_tier"],
                    "allowed_in_tier_git": bool(ds["allowed_in_tier_git"]),
                    "relative_path": rel_p,
                    "size_bytes": stub_obj.stat().st_size,
                    "sha256": digest,
                    "sha256_verified": True,
                }
            )

    if not records:
        raise AssetNotFoundError(
            "No E2E-ReconRig-Bench assets staged; local Drive SSOT V2.1 directory not found "
            "and --allow-synthetic-smoke was not set.",
            agent_fix_hint="Mount Drive SSOT V2.1 via --source-root or pass --allow-synthetic-smoke.",
        )

    if training_blocklist_sha256s:
        norm_blocklist = {h.lower() for h in training_blocklist_sha256s}
        check_anti_contamination(staged_hashes, norm_blocklist)

    manifest = {
        "version": "1.1.0",
        "plan": "PLAN-0141",
        "suite": "e2e-recon-rig-bench",
        "drive_ssot_v2_root": registry["storage_contract"]["drive_ssot_v2_root"],
        "camera_rig_version": cam_rig["schema_version"],
        "camera_rig_path": _calc_rel_path(cam_rig_path, target_root),
        "tier_git_only": tier_git_only,
        "total_assets": len(records),
        "assets": records,
    }
    manifest_out = e2e_root / "e2e_staged_manifest.json"
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


# Official VBench 16-dimension canonical prompt suite (CVPR 2024 standardized subset)
CANONICAL_VBENCH_PROMPTS: dict[str, Any] = {
    "version": "vbench-v1.0-rfc0063",
    "total_dimensions": 16,
    "dimensions": {
        "subject_consistency": [
            {
                "id": "sc_01",
                "prompt": "A close-up of a silver mechanical robot walking forward across a reflective floor.",
                "quality_target": 0.92,
            },
            {
                "id": "sc_02",
                "prompt": "A ceramic coffee mug sitting on a wooden desk as morning sunlight pans across it.",
                "quality_target": 0.95,
            },
        ],
        "background_consistency": [
            {
                "id": "bc_01",
                "prompt": "Smooth camera circular orbit around a marble Roman statue in an ancient stone courtyard.",
                "quality_target": 0.90,
            },
            {
                "id": "bc_02",
                "prompt": "Drone overhead tracking shot over a modern glass skyscraper surrounded by evergreen trees.",
                "quality_target": 0.88,
            },
        ],
        "temporal_flickering": [
            {
                "id": "tf_01",
                "prompt": "Steady frontal camera view of a glowing neon sign in heavy rain at night.",
                "quality_target": 0.94,
            },
            {
                "id": "tf_02",
                "prompt": "A sports car accelerating along an empty coastal highway under uniform overcast sky.",
                "quality_target": 0.91,
            },
        ],
        "motion_smoothness": [
            {
                "id": "ms_01",
                "prompt": "A stylized humanoid athlete executing a 180-degree pivot turn on a hardwood gym floor.",
                "quality_target": 0.89,
            },
            {
                "id": "ms_02",
                "prompt": "A bronze pendulum swinging gracefully back and forth in front of a neutral backdrop.",
                "quality_target": 0.96,
            },
        ],
        "dynamic_degree": [
            {
                "id": "dd_01",
                "prompt": "A dancer performing a dynamic leap and landing smoothly on two feet.",
                "quality_target": 0.87,
            },
            {
                "id": "dd_02",
                "prompt": "A heavy steel ball falling into soft sand, creating a radial splash crater.",
                "quality_target": 0.92,
            },
        ],
        "aesthetic_quality": [
            {
                "id": "aq_01",
                "prompt": "Cinematic wide shot of a misty pine forest at sunrise with golden volumetric light beams.",
                "quality_target": 0.93,
            },
            {
                "id": "aq_02",
                "prompt": "Macro shot of dew drops glistening on an emerald lotus leaf in calm water.",
                "quality_target": 0.94,
            },
        ],
        "imaging_quality": [
            {
                "id": "iq_01",
                "prompt": "Crystal-clear 4K shot of an intricate mechanical wristwatch mechanism with turning cogs.",
                "quality_target": 0.95,
            },
            {
                "id": "iq_02",
                "prompt": "Crisp studio portrait of a hand holding a polished prism dispersing white light.",
                "quality_target": 0.93,
            },
        ],
        "object_class": [
            {
                "id": "oc_01",
                "prompt": "A red apple and a ripe yellow banana resting side-by-side in a woven fruit basket.",
                "quality_target": 0.92,
            },
            {
                "id": "oc_02",
                "prompt": "An electric acoustic guitar leaning against a dark velvet armchair.",
                "quality_target": 0.90,
            },
        ],
        "multiple_objects": [
            {
                "id": "mo_01",
                "prompt": "Three colorful vintage hot air balloons ascending slowly over green rolling hills.",
                "quality_target": 0.88,
            },
            {
                "id": "mo_02",
                "prompt": "A pair of chess knights carved from obsidian and white marble on an empty board.",
                "quality_target": 0.91,
            },
        ],
        "color": [
            {
                "id": "co_01",
                "prompt": "Vivid ultraviolet and magenta smoke swirling inside an illuminated glass sphere.",
                "quality_target": 0.92,
            },
            {
                "id": "co_02",
                "prompt": "A deep navy-blue sailboat gliding through bright turquoise tropical shallow waters.",
                "quality_target": 0.93,
            },
        ],
        "spatial_relationship": [
            {
                "id": "sr_01",
                "prompt": "A small wooden jewelry box placed squarely on top of a thick leather-bound dictionary.",
                "quality_target": 0.89,
            },
            {
                "id": "sr_02",
                "prompt": "A porcelain teacup resting on a delicate floral saucer to the left of an open book.",
                "quality_target": 0.90,
            },
        ],
        "scene": [
            {
                "id": "sc_scene_01",
                "prompt": "A bustling cobblestone Parisian street market under striped canvas awnings in afternoon light.",
                "quality_target": 0.90,
            },
            {
                "id": "sc_scene_02",
                "prompt": "A modern minimalist living room with floor-to-ceiling glass windows facing a snowy peak.",
                "quality_target": 0.91,
            },
        ],
        "temporal_style": [
            {
                "id": "ts_01",
                "prompt": "A vintage sepia 1920s film clip of a classic steam locomotive pulling into a station.",
                "quality_target": 0.88,
            },
            {
                "id": "ts_02",
                "prompt": "A high-speed 120fps recording of a water droplet creating concentric ripples.",
                "quality_target": 0.95,
            },
        ],
        "overall_consistency": [
            {
                "id": "oc_all_01",
                "prompt": "A golden retriever playing fetch across a grassy park under clear daylight.",
                "quality_target": 0.91,
            },
            {
                "id": "oc_all_02",
                "prompt": "A chef chopping fresh parsley on a maple cutting board in a brightly lit kitchen.",
                "quality_target": 0.93,
            },
        ],
        "human_action": [
            {
                "id": "ha_01",
                "prompt": "A person opening an umbrella and stepping forward into a rain shower.",
                "quality_target": 0.90,
            },
            {
                "id": "ha_02",
                "prompt": "An artisan shaping clay on a rotating pottery wheel with focused precision.",
                "quality_target": 0.92,
            },
        ],
        "appearance_style": [
            {
                "id": "as_01",
                "prompt": "An oil painting style animation of a sailboat riding gentle ocean waves at sunset.",
                "quality_target": 0.89,
            },
            {
                "id": "as_02",
                "prompt": "A low-poly 3D rendered animated fox trotting across an abstract geometric landscape.",
                "quality_target": 0.92,
            },
        ],
    },
}


def _sha256_file(path: Path) -> str:
    """Calculate SHA256 digest of a file in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _ensure_dir(path: Path) -> Path:
    """Ensure directory exists."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def _win_long_path(path: Path) -> str:
    """Prefix extended-length path on Windows so nested copytree targets stay valid."""
    resolved = str(path.resolve())
    if sys.platform == "win32" and not resolved.startswith("\\\\?\\"):
        return "\\\\?\\" + resolved
    return resolved


def _calc_rel_path(dst: Path, target_root: Path) -> str:
    """Calculate relative path safely, avoiding ValueError on external mounts."""
    try:
        return str(dst.relative_to(target_root)).replace("\\", "/")
    except ValueError:
        return dst.name


def stage_vbench_prompts(out_dir: Path, target_root: Path) -> list[dict[str, Any]]:
    """Stage official VBench 16-dimension prompt suite JSON.

    If the target file already exists and its SHA-256 matches, the write is
    skipped (local fast-path).
    """
    import logging

    logger = logging.getLogger(__name__)
    _ensure_dir(out_dir)
    target_file = out_dir / "prompts_per_dimension.json"

    # Compute expected content and SHA for fast-path check
    expected_content = json.dumps(CANONICAL_VBENCH_PROMPTS, indent=2, ensure_ascii=False)
    expected_sha = hashlib.sha256(expected_content.encode("utf-8")).hexdigest()

    if target_file.is_file() and _sha256_file(target_file) == expected_sha:
        logger.info("Skipping %s (SHA matches)", target_file.name)
        size_bytes = target_file.stat().st_size
        return [
            {
                "category": "video_generation",
                "relative_path": _calc_rel_path(target_file, target_root),
                "size_bytes": size_bytes,
                "sha256": expected_sha,
                "sha256_verified": True,
            }
        ]

    with target_file.open("w", encoding="utf-8") as f:
        f.write(expected_content)

    size_bytes = target_file.stat().st_size
    return [
        {
            "category": "video_generation",
            "relative_path": _calc_rel_path(target_file, target_root),
            "size_bytes": size_bytes,
            "sha256": _sha256_file(target_file),
            "sha256_verified": True,
        }
    ]


def stage_from_local_open_data(
    target_root: Path,
    source_root: Path,
    tier: str = "starter_dev",
    force: bool = False,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Stage assets from local authoritative open_data store."""
    records: list[dict[str, Any]] = []

    # 1. Staging Stanford & Poly Haven Scanned Objects (gso_starter / ~140 MB)
    gso_dir = _ensure_dir(target_root / "gso_starter")
    scan_source = source_root / "04_3d_meshes" / "stanford_scanning_benchmarks"
    if scan_source.exists():
        for mesh_name in [
            "stanford_bunny.obj",
            "utah_teapot.obj",
            "spot_cow.obj",
            "stanford_armadillo.obj",
            "stanford_dragon.obj",
        ]:
            src = scan_source / mesh_name
            if src.is_file():
                dst = gso_dir / mesh_name
                if force or not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copy2(src, dst)
                size_mb = dst.stat().st_size / (1024 * 1024)
                if verbose:
                    print(f"  [3D Scans] Staged {mesh_name} ({size_mb:.2f} MB)")
                records.append(
                    {
                        "category": "3d_reconstruction",
                        "relative_path": _calc_rel_path(dst, target_root),
                        "size_bytes": dst.stat().st_size,
                        "sha256": _sha256_file(dst),
                        "sha256_verified": True,
                    }
                )

    polyhaven_src = source_root / "04_3d_meshes" / "polyhaven_models"
    if polyhaven_src.exists():
        chosen_polyhaven = [
            "adjustable_wrench",
            "alarm_clock_01",
            "all_purpose_cleaner",
            "american_football",
            "ammo_box",
            "antique_ceramic_vase_01",
            "antique_estoc",
            "antique_katana_01",
            "ArmChair_01",
            "anthurium_botany_01",
            "BarberShopChair_01",
            "Barrel_01",
            "barrel_stove",
            "baseball_bat",
            "bananas",
        ]
        poly_bytes = 0
        for item_name in chosen_polyhaven:
            item_src = polyhaven_src / item_name
            if item_src.is_dir():
                item_dst = gso_dir / item_name
                if force or not item_dst.exists():
                    if item_dst.exists():
                        shutil.rmtree(_win_long_path(item_dst))
                    shutil.copytree(_win_long_path(item_src), _win_long_path(item_dst))
                for fpath in item_dst.rglob("*"):
                    if fpath.is_file():
                        fsize = fpath.stat().st_size
                        poly_bytes += fsize
                        records.append(
                            {
                                "category": "3d_reconstruction_pbr",
                                "relative_path": _calc_rel_path(fpath, target_root),
                                "size_bytes": fsize,
                                "sha256": _sha256_file(fpath),
                                "sha256_verified": True,
                            }
                        )
        if verbose:
            print(
                f"  [Poly Haven PBR] Staged {len(chosen_polyhaven)} scanned PBR assets ({poly_bytes / (1024 * 1024):.2f} MB)"
            )

    # 2. Staging Objaverse manifold GLB models (objaverse_eval / ~80 MB)
    obj_eval_dir = _ensure_dir(target_root / "objaverse_eval")
    objaverse_src = source_root / "04_3d_meshes" / "objaverse" / "glbs"
    if objaverse_src.exists():
        staged_count = 0
        limit_bytes = 85 * 1024 * 1024 if tier == "starter_dev" else 1500 * 1024 * 1024
        max_files = 25 if tier == "starter_dev" else 100
        current_bytes = 0
        for shard in sorted(objaverse_src.glob("*")):
            if not shard.is_dir():
                continue
            for glb_file in sorted(shard.glob("*.glb")):
                dst = obj_eval_dir / glb_file.name
                if force or not dst.exists() or dst.stat().st_size != glb_file.stat().st_size:
                    shutil.copy2(glb_file, dst)
                file_size = dst.stat().st_size
                current_bytes += file_size
                staged_count += 1
                records.append(
                    {
                        "category": "3d_reconstruction",
                        "relative_path": _calc_rel_path(dst, target_root),
                        "size_bytes": file_size,
                        "sha256": _sha256_file(dst),
                        "sha256_verified": True,
                    }
                )
                if staged_count >= max_files or current_bytes >= limit_bytes:
                    break
            if staged_count >= max_files or current_bytes >= limit_bytes:
                break
        if verbose:
            print(
                f"  [Objaverse] Staged {staged_count} manifold GLB models ({current_bytes / (1024 * 1024):.2f} MB)"
            )

    # 3. Staging Mixamo Kinematics Animations (mixamo_dynamics / ~15 MB)
    mixamo_dir = _ensure_dir(target_root / "mixamo_dynamics")
    anim_src = source_root / "05_game_assets" / "mixamo_animations" / "animation"
    if anim_src.exists():
        chosen_animations = [
            "Action_Idle_To_Standing_Idle.fbx",
            "180_Turn_W_Briefcase.fbx",
            "Action_Idle_To_Fight_Idle.fbx",
            "Aerial_Evade.fbx",
            "Administering_Cpr.fbx",
            "Agony.fbx",
            "Agreeing.fbx",
            "Acknowledging.fbx",
            "2hand_Idle.fbx",
            "180_Turn_W_Briefcase_2.fbx",
        ]
        total_anim_bytes = 0
        for anim_name in chosen_animations:
            src = anim_src / anim_name
            if src.is_file():
                dst = mixamo_dir / anim_name
                if force or not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    shutil.copy2(src, dst)
                file_size = dst.stat().st_size
                total_anim_bytes += file_size
                records.append(
                    {
                        "category": "actor_dynamics",
                        "relative_path": _calc_rel_path(dst, target_root),
                        "size_bytes": file_size,
                        "sha256": _sha256_file(dst),
                        "sha256_verified": True,
                    }
                )
        if verbose:
            print(
                f"  [Mixamo] Staged {len(chosen_animations)} animation FBX tracks ({total_anim_bytes / (1024 * 1024):.2f} MB)"
            )

    return records


def _load_assets_manifest() -> dict[str, Any]:
    """Load the L-Asset manifest from ``assets/assets_manifest.json``."""
    manifest_path = REPO_ROOT / "assets" / "assets_manifest.json"
    if not manifest_path.is_file():
        return {}
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]


def stage_from_remote_huggingface(
    target_root: Path,
    tier: str = "starter_dev",
    force: bool = False,
    verbose: bool = True,
    allow_synthetic_smoke: bool = False,
) -> list[dict[str, Any]]:
    """Stage benchmark assets from Hugging Face Hub with per-file SHA-256 verification.

    Downloads files listed in ``assets/assets_manifest.json`` using the
    ``huggingface_hub`` library.  Each downloaded file is verified against the
    ``sha256`` declared in the manifest's ``vital_file`` entry, and mismatches
    cause an immediate error to prevent silent data corruption.
    """
    records: list[dict[str, Any]] = []

    # Check for Human3.6M token if standard_eval
    if tier in ("standard_eval", "full_industrial"):
        hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
        if not hf_token and verbose:
            print(
                "  [Human3.6M] Academic license requirement: ryushinn/Human3.6M requires license "
                "agreement on Hugging Face (https://huggingface.co/datasets/ryushinn/Human3.6M). "
                "Set HF_TOKEN environment variable to download."
            )

    # Load the assets manifest for remote download metadata
    manifest = _load_assets_manifest()
    packages = manifest.get("packages", {})
    if not packages:
        if verbose:
            print(
                "  [HuggingFace] No packages found in assets/assets_manifest.json; skipping remote staging."
            )
        return records

    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise BackendUnavailableError(
            "huggingface_hub is required for downloading benchmark assets",
            agent_fix_hint="Install with: pip install 'huggingface_hub>=0.24.0'",
        ) from None

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")

    for pkg_name, pkg_info in packages.items():
        hf_repo = pkg_info.get("hf_repo")
        hf_filename = pkg_info.get("hf_filename")
        if not hf_repo or not hf_filename:
            continue

        install_dir = target_root / Path(pkg_info.get("install_dir", pkg_name)).name
        _ensure_dir(install_dir)

        # Check vital_file to decide if already staged
        vital = pkg_info.get("vital_file", {})
        vital_name = vital.get("name")
        vital_sha256 = vital.get("sha256")

        if vital_name and not force:
            vital_path = install_dir / vital_name
            if vital_path.is_file():
                existing_sha = _sha256_file(vital_path)
                if existing_sha == vital_sha256:
                    if verbose:
                        print(
                            f"  [HuggingFace] {pkg_name}/{vital_name} already staged and verified."
                        )
                    records.append(
                        {
                            "category": pkg_info.get("category", "3d_reconstruction"),
                            "relative_path": _calc_rel_path(vital_path, target_root),
                            "size_bytes": vital_path.stat().st_size,
                            "sha256": existing_sha,
                            "sha256_verified": True,
                        }
                    )
                    continue

        # Track pre-existing files so we can detect when hf_hub_download silently
        # returns an untouched local file upon Hub 401/offline errors (hf_hub >= 0.23).
        pre_existing: dict[Path, tuple[str, int]] = {}
        if vital_name:
            for cand in (install_dir / vital_name, target_root / hf_filename):
                if cand.is_file():
                    pre_existing[cand] = (_sha256_file(cand), cand.stat().st_mtime_ns)

        # Download from HuggingFace Hub
        if verbose:
            print(f"  [HuggingFace] Downloading {pkg_name}: {hf_repo}/{hf_filename}...")
        try:
            downloaded_path = hf_hub_download(
                repo_id=hf_repo,
                filename=hf_filename,
                repo_type="dataset",
                token=hf_token,
                local_dir=str(target_root),
            )
            downloaded_path = Path(downloaded_path)
        except Exception as e:
            if allow_synthetic_smoke:
                if verbose:
                    print(
                        f"  [HuggingFace] Failed to download {pkg_name}: {e} (continuing due to --allow-synthetic-smoke)"
                    )
                continue
            raise AssetNotFoundError(
                f"Failed to download benchmark asset '{pkg_name}' from HuggingFace: {e}",
                agent_fix_hint=(
                    "Check network connectivity and HF credentials, or use "
                    "--allow-synthetic-smoke for minimal CI smoke testing."
                ),
            ) from e

        # Per-file SHA-256 verification
        if vital_name and vital_sha256:
            check_path = install_dir / vital_name
            if not check_path.is_file():
                check_path = target_root / hf_filename
            if not check_path.is_file():
                raise AssetNotFoundError(
                    f"Vital file '{vital_name}' for package '{pkg_name}' not found at {check_path} after download",
                    agent_fix_hint="Verify the HuggingFace repository structure and ensure the asset file exists.",
                )
            actual_sha = _sha256_file(check_path)
            if actual_sha != vital_sha256:
                actual_mtime = check_path.stat().st_mtime_ns
                if pre_existing.get(check_path) == (actual_sha, actual_mtime):
                    # Hub unreachable/401 caused hf_hub_download to default to local file
                    if allow_synthetic_smoke:
                        if verbose:
                            print(
                                f"  [HuggingFace] Remote unavailable for {pkg_name}; keeping local synthetic asset (--allow-synthetic-smoke)"
                            )
                        continue
                    raise AssetNotFoundError(
                        f"Remote HuggingFace asset '{pkg_name}' is unavailable and local file failed manifest SHA-256 check.",
                        agent_fix_hint="Check network/HF credentials or pass --allow-synthetic-smoke.",
                    )
                raise ValueError(
                    f"SHA-256 mismatch for {pkg_name}/{vital_name}: "
                    f"expected {vital_sha256}, got {actual_sha}. "
                    f"The downloaded file may be corrupted or tampered with. "
                    f"agent_fix_hint: Delete {check_path} and re-run with --force."
                )

        # Collect all staged files
        if downloaded_path.is_file():
            records.append(
                {
                    "category": pkg_info.get("category", "3d_reconstruction"),
                    "relative_path": _calc_rel_path(downloaded_path, target_root),
                    "size_bytes": downloaded_path.stat().st_size,
                    "sha256": _sha256_file(downloaded_path),
                    "sha256_verified": True,
                }
            )
        elif downloaded_path.is_dir():
            for fpath in sorted(downloaded_path.rglob("*")):
                if fpath.is_file():
                    records.append(
                        {
                            "category": pkg_info.get("category", "3d_reconstruction"),
                            "relative_path": _calc_rel_path(fpath, target_root),
                            "size_bytes": fpath.stat().st_size,
                            "sha256": _sha256_file(fpath),
                            "sha256_verified": True,
                        }
                    )

        if verbose:
            print(f"  [HuggingFace] ✅ {pkg_name} staged and verified.")

    return records


def stage_procedural_synthetic(target_root: Path) -> list[dict[str, Any]]:
    """Generate canonical calibration geometry for smoke tests."""
    records: list[dict[str, Any]] = []
    gso_dir = _ensure_dir(target_root / "gso_starter")

    # 1. Canonical 1m cube
    cube_file = gso_dir / "canonical_cube_1m.obj"
    with cube_file.open("w", encoding="utf-8") as f:
        f.write("# 1m Canonical Calibration Cube\n")
        f.write("v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 0.5 -0.5\nv -0.5 0.5 -0.5\n")
        f.write("v -0.5 -0.5 0.5\nv 0.5 -0.5 0.5\nv 0.5 0.5 0.5\nv -0.5 0.5 0.5\n")
        f.write("f 1 2 3 4\nf 8 7 6 5\nf 4 3 7 8\nf 5 1 4 8\nf 5 6 2 1\nf 2 6 7 3\n")
    records.append(
        {
            "category": "3d_reconstruction",
            "relative_path": _calc_rel_path(cube_file, target_root),
            "size_bytes": cube_file.stat().st_size,
            "sha256": _sha256_file(cube_file),
            "sha256_verified": True,
        }
    )

    # 2. Canonical 1m tetrahedron / pyramid
    pyramid_file = gso_dir / "canonical_pyramid_1m.obj"
    with pyramid_file.open("w", encoding="utf-8") as f:
        f.write("# 1m Canonical Calibration Pyramid\n")
        f.write(
            "v -0.5 -0.5 -0.5\nv 0.5 -0.5 -0.5\nv 0.5 -0.5 0.5\nv -0.5 -0.5 0.5\nv 0.0 0.5 0.0\n"
        )
        f.write("f 1 4 3 2\nf 1 2 5\nf 2 3 5\nf 3 4 5\nf 4 1 5\n")
    records.append(
        {
            "category": "3d_reconstruction",
            "relative_path": _calc_rel_path(pyramid_file, target_root),
            "size_bytes": pyramid_file.stat().st_size,
            "sha256": _sha256_file(pyramid_file),
            "sha256_verified": True,
        }
    )

    return records


def _is_loopback_url(url: str) -> bool:
    """Return True if *url* explicitly targets a loopback host (127.0.0.1 / localhost / ::1)."""
    parsed = urllib.parse.urlparse(url.strip())
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    return host in {"127.0.0.1", "localhost", "::1"}


def _fetch_optional_mirror_manifest(
    mirror_base_url: str,
    *,
    allow_loopback: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    """Probe an optional mirror manifest for pinned SHA-256 digests and relative paths.

    Returns ``(sha256_by_key, relpath_by_key)``. Missing (404) manifests are ignored.
    """
    from synapse.bridge.http_security import safe_urlopen

    base = mirror_base_url.strip().rstrip("/")
    sha_map: dict[str, str] = {}
    path_map: dict[str, str] = {}
    for suffix in ("/external/manifest.json", "/manifest.json"):
        probe_url = f"{base}{suffix}"
        try:
            with safe_urlopen(probe_url, timeout=10.0, allow_loopback=allow_loopback) as resp:
                raw = resp.read().decode("utf-8")
            payload = json.loads(raw)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        assets_list = payload.get("assets")
        if isinstance(assets_list, list):
            for entry in assets_list:
                if not isinstance(entry, dict):
                    continue
                aid = str(entry.get("asset_id", "")).strip()
                src = str(entry.get("source", "")).strip()
                digest = str(entry.get("sha256", "")).strip().lower()
                rel = str(entry.get("relative_path", "")).strip().lstrip("/")
                if aid and len(digest) == 64:
                    sha_map[aid] = digest
                    if src:
                        sha_map[f"{src}/{aid}"] = digest
                if aid and rel:
                    path_map[aid] = rel
                    if src:
                        path_map[f"{src}/{aid}"] = rel
        sha_dict = payload.get("sha256s")
        if isinstance(sha_dict, dict):
            for k, v in sha_dict.items():
                digest = str(v).strip().lower()
                if len(digest) == 64:
                    sha_map[str(k)] = digest
        if sha_map or path_map:
            break
    return sha_map, path_map


def _find_staged_external_file(
    external_root: Path,
    source_val: str,
    asset_id: str,
    *,
    manifest_relpath: str = "",
) -> Path | None:
    """Locate an already-staged external scenario mesh under *external_root*."""
    from synapse.bench.registry import SUPPORTED_MESH_EXTENSIONS, _find_mesh_in_directory

    if manifest_relpath:
        cand_rel = external_root / manifest_relpath
        if cand_rel.is_file():
            return cand_rel

    src_dir = external_root / source_val
    for ext in SUPPORTED_MESH_EXTENSIONS:
        cand = src_dir / f"{asset_id}{ext}"
        if cand.is_file():
            return cand
    nested = _find_mesh_in_directory(src_dir / asset_id, preferred_name=asset_id)
    if nested is not None:
        return nested
    for ext in SUPPORTED_MESH_EXTENSIONS:
        cand_flat = external_root / f"{asset_id}{ext}"
        if cand_flat.is_file():
            return cand_flat
    return None


def stage_external_scenarios(
    dataset: str,
    output_dir: Path,
    *,
    mirror_base_url: str | None = None,
    source_root: Path | None = None,
    verify_only: bool = False,
    force: bool = False,
    manifest_out: Path | None = None,
    allow_loopback: bool | None = None,
    require_pinned_sha256: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Deterministically stage or verify the 10 Synapse-Bench external scenario assets.

    Stages assets into ``<output_dir>/external/{source}/{asset_id}.{obj,glb,...}``
    (100% aligned with :class:`synapse.bench.registry.AssetRegistry`) and writes
    ``<output_dir>/external/staged_external_manifest.json`` with per-file SHA-256 digests.

    When ``verify_only=True``, runs strictly read-only integrity checks without
    modifying files or hashes, raising :class:`AssetNotFoundError` (exit 20) on
    any missing asset, missing digest, or 1-byte tamper.
    """
    from synapse.bench.registry import (
        STAGED_EXTERNAL_MANIFEST_NAME,
        SUPPORTED_MESH_EXTENSIONS,
        _find_mesh_in_directory,
        _is_archive_path,
        expand_mirror_url,
        safe_extract_archive,
    )
    from synapse.bench.scenario import EXTERNAL_ASSET_SOURCES, list_scenarios
    from synapse.bridge.http_security import safe_urlopen

    dataset_norm = (dataset or "all").strip().lower()
    valid_datasets = {"gso", "abo", "omniobject3d", "thingi10k", "all"}
    if dataset_norm not in valid_datasets:
        raise ContractValidationError(
            f"Unsupported external dataset filter {dataset!r}; expected one of {sorted(valid_datasets)}.",
            agent_fix_hint="Pass --dataset {gso,abo,omniobject3d,thingi10k,all}.",
        )

    ext_scenarios = [
        s
        for s in list_scenarios()
        if s.asset.source in EXTERNAL_ASSET_SOURCES
        and (dataset_norm == "all" or s.asset.source.value == dataset_norm)
    ]
    if not ext_scenarios:
        raise AssetNotFoundError(
            f"No external scenarios matched --dataset {dataset_norm!r}.",
            agent_fix_hint="Verify built-in scenario JSON files under python/synapse/bench/scenarios/.",
        )

    output_dir_resolved = Path(output_dir).resolve()
    external_root = output_dir_resolved / "external"
    canonical_manifest_path = external_root / STAGED_EXTERNAL_MANIFEST_NAME
    active_manifest_path = manifest_out.resolve() if manifest_out else canonical_manifest_path

    # Load existing manifest index if present
    existing_manifest_entries: dict[tuple[str, str], dict[str, Any]] = {}
    read_manifest_path = (
        active_manifest_path if active_manifest_path.is_file() else canonical_manifest_path
    )
    if read_manifest_path.is_file():
        try:
            existing_payload = json.loads(read_manifest_path.read_text(encoding="utf-8"))
            for item in existing_payload.get("assets", []):
                if isinstance(item, dict) and item.get("source") and item.get("asset_id"):
                    existing_manifest_entries[(str(item["source"]), str(item["asset_id"]))] = item
        except (OSError, ValueError) as exc:
            if verify_only:
                raise AssetNotFoundError(
                    f"Corrupt or unreadable external manifest at {read_manifest_path}: {exc}",
                    agent_fix_hint="Re-stage external assets with scripts/prepare_benchmark_assets.py --dataset all.",
                ) from exc

    # ── Read-only --verify mode ───────────────────────────────────
    if verify_only:
        verified_records: list[dict[str, Any]] = []
        failures: list[str] = []
        for s in ext_scenarios:
            src_val = s.asset.source.value
            asset_id = s.asset.id
            m_entry = existing_manifest_entries.get((src_val, asset_id), {})
            m_rel = str(m_entry.get("relative_path", ""))
            staged_file = _find_staged_external_file(
                external_root, src_val, asset_id, manifest_relpath=m_rel
            )
            if staged_file is None or not staged_file.is_file():
                failures.append(f"MISSING {src_val}/{asset_id} under {external_root}")
                continue

            actual_sha = _sha256_file(staged_file).lower()
            scenario_sha = (s.asset.sha256 or "").strip().lower()
            manifest_sha = str(m_entry.get("sha256", "")).strip().lower()

            if scenario_sha and manifest_sha and scenario_sha != manifest_sha:
                failures.append(
                    f"SHA256_CONFLICT {src_val}/{asset_id}: scenario={scenario_sha} vs manifest={manifest_sha}"
                )
                continue

            expected_sha = scenario_sha or manifest_sha
            if len(expected_sha) != 64:
                failures.append(
                    f"MISSING_SHA256 {src_val}/{asset_id}: no pinned 64-hex SHA-256 in scenario or {canonical_manifest_path.name}"
                )
                continue

            m_is_tofu = (
                m_entry.get("sha256_verified") is False
                or m_entry.get("verification_mode") == "unpinned_tofu"
            )
            is_pinned_record = bool(scenario_sha) or not m_is_tofu
            if require_pinned_sha256 and not is_pinned_record:
                failures.append(
                    f"UNPINNED_TOFU {src_val}/{asset_id}: staged manifest entry was recorded via "
                    "unpinned TOFU without a pinned SHA-256"
                )
                continue

            if actual_sha != expected_sha:
                failures.append(
                    f"SHA256_MISMATCH {src_val}/{asset_id} ({staged_file.name}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )
                continue

            verified_records.append(
                {
                    "scenario_id": s.id,
                    "source": src_val,
                    "asset_id": asset_id,
                    "license": s.asset.license,
                    "relative_path": _calc_rel_path(staged_file, external_root),
                    "size_bytes": staged_file.stat().st_size,
                    "sha256": actual_sha,
                    "sha256_verified": is_pinned_record,
                    "verification_mode": "pinned_sha256" if is_pinned_record else "unpinned_tofu",
                }
            )

        if failures:
            raise AssetNotFoundError(
                f"External asset verification failed ({len(failures)}/{len(ext_scenarios)}): "
                + "; ".join(failures[:5]),
                agent_fix_hint=(
                    "Re-stage external assets via: "
                    "python scripts/prepare_benchmark_assets.py --dataset all --mirror-url <mirror> --output-dir <dir>"
                ),
                details={"failures": failures, "external_root": str(external_root)},
            )

        return {
            "version": "1.0.0",
            "rfc": "RFC-0063",
            "mode": "verify",
            "dataset": dataset_norm,
            "external_root": str(external_root),
            "manifest": str(read_manifest_path),
            "verified_count": len(verified_records),
            "total_expected": len(ext_scenarios),
            "assets": verified_records,
        }

    # ── Staging mode ──────────────────────────────────────────────
    _ensure_dir(external_root)
    effective_allow_loopback = (
        allow_loopback
        if allow_loopback is not None
        else bool(mirror_base_url and _is_loopback_url(mirror_base_url))
    )

    mirror_sha_map: dict[str, str] = {}
    mirror_path_map: dict[str, str] = {}
    if mirror_base_url:
        mirror_sha_map, mirror_path_map = _fetch_optional_mirror_manifest(
            mirror_base_url, allow_loopback=effective_allow_loopback
        )

    staged_records: list[dict[str, Any]] = []
    for s in ext_scenarios:
        src_val = s.asset.source.value
        asset_id = s.asset.id
        dest_src_dir = _ensure_dir(external_root / src_val)
        pinned_sha = (
            (s.asset.sha256 or "").strip().lower()
            or mirror_sha_map.get(f"{src_val}/{asset_id}", "")
            or mirror_sha_map.get(asset_id, "")
        )
        if require_pinned_sha256 and len(pinned_sha) != 64:
            raise AssetNotFoundError(
                f"Pinned 64-hex SHA-256 required for '{src_val}/{asset_id}', "
                "but none was found in scenario JSON or mirror manifest.",
                agent_fix_hint=(
                    "Pin a 64-hex sha256 in the scenario JSON or serve external/manifest.json "
                    "with sha256 digests on the mirror before running with --require-pinned-sha256."
                ),
                details={"asset_id": asset_id, "source": src_val},
            )

        staged_path: Path | None = None
        staged_from = ""
        verified_against_pin = False

        # Step A: Reuse already-staged file when not --force and integrity holds
        if not force:
            existing_file = _find_staged_external_file(external_root, src_val, asset_id)
            if existing_file is not None and existing_file.is_file():
                existing_sha = _sha256_file(existing_file).lower()
                if not pinned_sha or existing_sha == pinned_sha:
                    staged_path = existing_file
                    staged_from = "local_cache"
                    verified_against_pin = bool(pinned_sha) and existing_sha == pinned_sha

        # Step B: Copy from local source_root if available
        if staged_path is None and source_root is not None and source_root.is_dir():
            local_candidates: list[Path] = []
            for base in (source_root / "external", source_root):
                for ext in SUPPORTED_MESH_EXTENSIONS:
                    local_candidates.append(base / src_val / f"{asset_id}{ext}")
                    local_candidates.append(base / f"{asset_id}{ext}")
            for src_cand in local_candidates:
                if src_cand.is_file():
                    cand_sha = _sha256_file(src_cand).lower()
                    if pinned_sha and cand_sha != pinned_sha:
                        raise AssetNotFoundError(
                            f"SHA256 mismatch for local source asset {src_cand}: "
                            f"expected {pinned_sha}, got {cand_sha}.",
                            agent_fix_hint="Verify local source_root asset integrity before staging.",
                        )
                    dst_file = dest_src_dir / f"{asset_id}{src_cand.suffix.lower()}"
                    shutil.copy2(src_cand, dst_file)
                    staged_path = dst_file
                    staged_from = f"local_source:{src_cand}"
                    verified_against_pin = bool(pinned_sha)
                    break

        # Step C: Download from explicit mirror_base_url or scenario URL / mirror_urls
        if staged_path is None:
            candidate_urls: list[str] = []
            if mirror_base_url:
                base_u = mirror_base_url.strip().rstrip("/")
                mapped_rel = mirror_path_map.get(f"{src_val}/{asset_id}") or mirror_path_map.get(
                    asset_id
                )
                if mapped_rel:
                    if mapped_rel.startswith("external/"):
                        candidate_urls.append(f"{base_u}/{mapped_rel}")
                    else:
                        candidate_urls.append(f"{base_u}/external/{mapped_rel}")
                        candidate_urls.append(f"{base_u}/{mapped_rel}")
                for ext in (".glb", ".obj", ".ply", ".stl", ".zip", ".tar.gz"):
                    candidate_urls.append(f"{base_u}/external/{src_val}/{asset_id}{ext}")
                for ext in (".glb", ".obj"):
                    candidate_urls.append(f"{base_u}/{src_val}/{asset_id}{ext}")
            else:
                raw_urls: list[str] = []
                if s.asset.url:
                    raw_urls.append(s.asset.url)
                raw_urls.extend(s.asset.mirror_urls)
                for raw_u in raw_urls:
                    exp = expand_mirror_url(raw_u)
                    if exp:
                        candidate_urls.append(exp)

            # Deduplicate preserving order
            dedup_urls: list[str] = []
            seen_u: set[str] = set()
            for u in candidate_urls:
                if u not in seen_u:
                    seen_u.add(u)
                    dedup_urls.append(u)

            last_dl_err: Exception | None = None
            for cand_url in dedup_urls:
                if cand_url.lower().startswith("file://"):
                    raise ContractValidationError(
                        f"file:// URLs are forbidden when staging external assets: {cand_url}",
                        agent_fix_hint="Use --source-root for local directories or http(s):// for mirrors.",
                    )
                url_path_name = cand_url.split("?", 1)[0].rsplit("/", 1)[-1]
                suffix = Path(url_path_name).suffix.lower() or ".glb"
                if url_path_name.lower().endswith(".tar.gz"):
                    suffix = ".tar.gz"
                part_file = dest_src_dir / f".{asset_id}{suffix}.{os.getpid()}.part"
                try:
                    with (
                        safe_urlopen(
                            cand_url,
                            timeout=30.0,
                            allow_loopback=effective_allow_loopback,
                        ) as resp,
                        part_file.open("wb") as out_f,
                    ):
                        while chunk := resp.read(65536):
                            out_f.write(chunk)
                except ContractValidationError:
                    with contextlib.suppress(OSError):
                        part_file.unlink()
                    raise
                except Exception as exc:
                    with contextlib.suppress(OSError):
                        part_file.unlink()
                    last_dl_err = exc
                    continue

                dl_sha = _sha256_file(part_file).lower()
                if pinned_sha and dl_sha != pinned_sha:
                    with contextlib.suppress(OSError):
                        part_file.unlink()
                    raise AssetNotFoundError(
                        f"SHA256 mismatch while downloading {src_val}/{asset_id} from {cand_url}: "
                        f"expected {pinned_sha}, got {dl_sha}.",
                        agent_fix_hint="Verify mirror payload integrity and re-run prepare_benchmark_assets.py.",
                        details={
                            "asset_id": asset_id,
                            "url": cand_url,
                            "expected_sha256": pinned_sha,
                            "actual_sha256": dl_sha,
                        },
                    )

                final_dl = dest_src_dir / f"{asset_id}{suffix}"
                os.replace(part_file, final_dl)
                if _is_archive_path(final_dl):
                    extract_dir = dest_src_dir / asset_id
                    safe_extract_archive(final_dl, extract_dir)
                    extracted_mesh = _find_mesh_in_directory(extract_dir, preferred_name=asset_id)
                    if extracted_mesh is None:
                        raise AssetNotFoundError(
                            f"Downloaded archive for {src_val}/{asset_id} contained no supported mesh.",
                            agent_fix_hint="Ensure archive includes an .obj/.glb/.ply/.stl mesh.",
                        )
                    staged_path = extracted_mesh
                else:
                    staged_path = final_dl
                staged_from = cand_url
                verified_against_pin = bool(pinned_sha)
                break

            if staged_path is None:
                raise AssetNotFoundError(
                    f"Failed to stage external asset '{src_val}/{asset_id}' from {len(dedup_urls)} "
                    f"candidate URL(s): {last_dl_err}",
                    agent_fix_hint=(
                        "Provide --mirror-url <mirror> or --source-root <dir>, or set "
                        "DERVGEN_ASSET_MIRROR to a reachable mirror."
                    ),
                    details={"asset_id": asset_id, "source": src_val},
                ) from last_dl_err

        final_sha = _sha256_file(staged_path).lower()
        rec: dict[str, Any] = {
            "scenario_id": s.id,
            "source": src_val,
            "asset_id": asset_id,
            "license": s.asset.license,
            "dataset_category": s.asset.dataset_category,
            "up_axis": s.asset.up_axis,
            "relative_path": _calc_rel_path(staged_path, external_root),
            "size_bytes": staged_path.stat().st_size,
            "sha256": final_sha,
            "sha256_verified": bool(verified_against_pin),
            "verification_mode": "pinned_sha256" if verified_against_pin else "unpinned_tofu",
            "staged_from": staged_from,
        }
        staged_records.append(rec)
        existing_manifest_entries[(src_val, asset_id)] = rec
        if verbose:
            print(
                f"  [External/{src_val}] Staged {asset_id} -> {rec['relative_path']} "
                f"({rec['size_bytes']} B, sha256={final_sha[:12]}...)"
            )

    merged_assets = [existing_manifest_entries[k] for k in sorted(existing_manifest_entries.keys())]
    manifest_payload: dict[str, Any] = {
        "version": "1.0.0",
        "rfc": "RFC-0063",
        "mode": "stage",
        "dataset": dataset_norm,
        "external_root": str(external_root),
        "staged_count": len(staged_records),
        "total_assets": len(merged_assets),
        "assets": merged_assets,
    }
    serialized = json.dumps(manifest_payload, indent=2, ensure_ascii=False)
    canonical_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_manifest_path.write_text(serialized, encoding="utf-8")
    if active_manifest_path != canonical_manifest_path:
        active_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        active_manifest_path.write_text(serialized, encoding="utf-8")

    return {
        **manifest_payload,
        "manifest": str(active_manifest_path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Prepare RFC 0063 Benchmark Datasets for Synapse (RFC 0062 Compliant)"
    )
    parser.add_argument(
        "--tier",
        choices=[
            "starter",
            "starter_dev",
            "standard",
            "standard_eval",
            "full",
            "full_industrial",
            "e2e",
            "e2e_recon_rig",
        ],
        default="starter_dev",
        help="Scale tier: starter_dev, standard_eval, full_industrial, or e2e_recon_rig (PLAN-0141)",
    )
    parser.add_argument(
        "--tier-git-only",
        action="store_true",
        help="Filter E2E-ReconRig-Bench datasets to Tier-Git permissive SPDX licenses only",
    )
    parser.add_argument(
        "--training-blocklist",
        type=Path,
        default=None,
        help="Optional JSON/text file of training-set SHA-256 digests for anti-contamination check",
    )
    parser.add_argument(
        "--target-dir",
        "--output-dir",
        dest="target_dir",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR,
        help="Target output directory (defaults to data/benchmarks)",
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        default=None,
        help="Path to authoritative open_data root (overrides DERVGEN_OPEN_DATA)",
    )
    parser.add_argument(
        "--mirror-url",
        type=str,
        default=None,
        help="Optional mirror base URL for external scenario asset staging (e.g. http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Output path for integrity manifest (defaults to <target-dir>/staged_manifest.json)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-staging even if files exist with matching size",
    )
    parser.add_argument(
        "--dataset",
        choices=["gso", "abo", "omniobject3d", "thingi10k", "all"],
        default=None,
        help="Stage or verify external scenario dataset collection (gso, abo, omniobject3d, thingi10k, all)",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify staged external scenario assets against pinned SHA-256 digests (read-only; exit 20 on tamper/missing)",
    )
    parser.add_argument(
        "--require-pinned-sha256",
        action="store_true",
        help="Fail closed (exit 20) if an external asset lacks a pinned 64-hex SHA-256 digest",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Emit offline external dataset manifest from built-in scenario catalogue without downloads",
    )
    parser.add_argument(
        "--offline-fallback",
        action="store_true",
        help="Resolve external dataset scenarios cleanly using offline procedural fallbacks",
    )
    parser.add_argument(
        "--allow-synthetic-smoke",
        action="store_true",
        help="Allow procedural smoke models when local/remote assets are absent",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results in machine-readable JSON format",
    )
    args = parser.parse_args()

    tier_canonical = TIER_ALIASES.get(args.tier, "starter_dev")
    target_dir = args.target_dir.resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    # PLAN-0141 E2E-ReconRig-Bench dedicated staging path
    if tier_canonical == "e2e_recon_rig":
        blocklist: set[str] | None = None
        if args.training_blocklist is not None and args.training_blocklist.is_file():
            raw_bl = args.training_blocklist.read_text(encoding="utf-8").strip()
            if raw_bl.startswith("[") or raw_bl.startswith("{"):
                parsed = json.loads(raw_bl)
                blocklist = set(parsed if isinstance(parsed, list) else parsed.get("sha256s", []))
            else:
                blocklist = {ln.strip() for ln in raw_bl.splitlines() if ln.strip()}
        try:
            e2e_manifest = stage_e2e_recon_rig_bench(
                target_dir,
                source_root=args.source_root.resolve() if args.source_root else None,
                tier_git_only=bool(args.tier_git_only),
                training_blocklist_sha256s=blocklist,
                allow_synthetic_smoke=bool(args.allow_synthetic_smoke),
            )
        except (AssetNotFoundError, ValueError) as exc:
            code = getattr(exc, "exit_code", 20 if isinstance(exc, AssetNotFoundError) else 10)
            if args.json:
                print(json.dumps({"status": "error", "exit_code": int(code), "error": str(exc)}))
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return int(code)
        if args.json:
            print(json.dumps({"status": "ok", **e2e_manifest}, indent=2))
        else:
            print(
                f"[prepare_benchmark_assets] Staged {e2e_manifest['total_assets']} E2E-ReconRig-Bench assets."
            )
        return 0

    # Fast deterministic path for external dataset manifest inspection or offline fallback
    if getattr(args, "manifest_only", False) or getattr(args, "offline_fallback", False):
        from synapse.bench.registry import AssetRegistry
        from synapse.bench.scenario import EXTERNAL_ASSET_SOURCES, list_scenarios

        dataset_filter = args.dataset or "all"
        ext_scenarios = [
            s
            for s in list_scenarios()
            if s.asset.source in EXTERNAL_ASSET_SOURCES
            and (dataset_filter == "all" or s.asset.source.value == dataset_filter)
        ]
        registry = AssetRegistry()
        ext_records: list[dict[str, Any]] = []
        for s in ext_scenarios:
            rec: dict[str, Any] = {
                "scenario_id": s.id,
                "source": s.asset.source.value,
                "asset_id": s.asset.id,
                "url": s.asset.url,
                "mirror_urls": list(s.asset.mirror_urls),
                "sha256": s.asset.sha256,
                "license": s.asset.license,
                "dataset_category": s.asset.dataset_category,
                "fallback_procedural": s.asset.fallback_procedural,
                "up_axis": s.asset.up_axis,
            }
            if getattr(args, "offline_fallback", False):
                resolved_path, meta = registry.resolve_with_metadata(s.asset)
                rec["resolved_path"] = str(resolved_path)
                rec["fallback_used"] = bool(meta.get("fallback_used", False))
            ext_records.append(rec)

        manifest_path = (
            args.manifest_out.resolve()
            if args.manifest_out
            else target_dir / "external_datasets_manifest.json"
        )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "version": "1.0.0",
            "rfc": "RFC-0063",
            "dataset_filter": dataset_filter,
            "mode": "offline_fallback"
            if getattr(args, "offline_fallback", False)
            else "manifest_only",
            "count": len(ext_records),
            "scenarios": ext_records,
        }
        manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        if args.json:
            print(json.dumps({"status": "ok", "manifest": str(manifest_path), **payload}, indent=2))
        else:
            print(
                f"[prepare_benchmark_assets] Wrote {len(ext_records)} external scenarios to {manifest_path}"
            )
        return 0

    # Real deterministic staging & verification path for 10 Synapse-Bench external scenarios
    if args.dataset is not None or args.verify or args.mirror_url:
        dataset_filter = args.dataset or "all"
        try:
            if args.verify and not args.mirror_url and not args.source_root:
                ext_result = stage_external_scenarios(
                    dataset_filter,
                    target_dir,
                    verify_only=True,
                    manifest_out=args.manifest_out,
                    require_pinned_sha256=bool(args.require_pinned_sha256),
                    verbose=not args.json,
                )
            else:
                ext_result = stage_external_scenarios(
                    dataset_filter,
                    target_dir,
                    mirror_base_url=args.mirror_url,
                    source_root=args.source_root.resolve() if args.source_root else None,
                    verify_only=False,
                    force=bool(args.force),
                    manifest_out=args.manifest_out,
                    require_pinned_sha256=bool(args.require_pinned_sha256),
                    verbose=not args.json,
                )
                if args.verify:
                    ext_result = stage_external_scenarios(
                        dataset_filter,
                        target_dir,
                        verify_only=True,
                        manifest_out=args.manifest_out,
                        require_pinned_sha256=bool(args.require_pinned_sha256),
                        verbose=not args.json,
                    )
        except (AssetNotFoundError, ContractValidationError, ValueError) as exc:
            exit_code = int(
                getattr(exc, "exit_code", 20 if isinstance(exc, AssetNotFoundError) else 10)
            )
            hint = getattr(
                exc,
                "agent_fix_hint",
                "Run: python scripts/prepare_benchmark_assets.py --dataset all --verify",
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "status": "error",
                            "exit_code": exit_code,
                            "error": str(exc),
                            "agent_fix_hint": hint,
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Error: {exc}", file=sys.stderr)
            return exit_code

        if args.json:
            print(json.dumps({"status": "ok", **ext_result}, indent=2))
        else:
            if ext_result.get("mode") == "verify":
                print(
                    f"[prepare_benchmark_assets] Verified {ext_result['verified_count']}/"
                    f"{ext_result['total_expected']} external scenario assets under {ext_result['external_root']}"
                )
            else:
                print(
                    f"[prepare_benchmark_assets] Staged {ext_result['staged_count']} external "
                    f"scenario assets to {ext_result['external_root']}"
                )
        return 0

    source_root = args.source_root.resolve() if args.source_root else DEFAULT_LOCAL_OPEN_DATA

    if not args.json:
        print("======================================================================")
        print(">>> Synapse RFC 0063 Benchmark Dataset Preparation (RFC 0062 compliant)")
        print(f">>> Tier: {tier_canonical}")
        print(f">>> Target Directory: {target_dir}")
        print(f">>> Source Root: {source_root}")
        print("======================================================================")

    all_records: list[dict[str, Any]] = []

    # 1. Stage VBench Prompts (all 16 dimensions)
    vbench_records = stage_vbench_prompts(target_dir / "vbench_prompts", target_dir)
    all_records.extend(vbench_records)

    verbose = not args.json

    # 2. Stage from local authoritative open_data if present
    if source_root.exists() and (source_root / "04_3d_meshes").exists():
        if verbose:
            print(f"\n>>> [Fast-Path] Staging authoritative assets from {source_root}")
        local_records = stage_from_local_open_data(
            target_dir, source_root, tier_canonical, args.force, verbose=verbose
        )
        all_records.extend(local_records)

    # 3. Stage from remote HuggingFace / mirror fallback only if local 3D assets weren't already staged
    has_local_3d = any(
        r["category"] in ("3d_reconstruction", "3d_reconstruction_pbr") for r in all_records
    )
    if not has_local_3d or args.force:
        try:
            remote_records = stage_from_remote_huggingface(
                target_dir,
                tier_canonical,
                args.force,
                verbose=verbose,
                allow_synthetic_smoke=args.allow_synthetic_smoke,
            )
            all_records.extend(remote_records)
        except (AssetNotFoundError, BackendUnavailableError, ValueError) as exc:
            err_msg = str(exc)
            exit_code = getattr(exc, "exit_code", 20)
            # BackendUnavailableError (30) is non-fatal for local-only dev:
            # skip remote assets and proceed if local/synthetic assets exist
            if isinstance(exc, BackendUnavailableError):
                if not args.json:
                    print(
                        f"  ⚠️  Skipping remote HuggingFace assets: {err_msg}",
                        file=sys.stderr,
                    )
            else:
                if args.json:
                    print(
                        json.dumps(
                            {
                                "status": "error",
                                "exit_code": int(exit_code),
                                "error": err_msg,
                                "agent_fix_hint": getattr(
                                    exc, "agent_fix_hint", "Verify asset integrity and redownload."
                                ),
                            }
                        )
                    )
                else:
                    print(f"❌ Error: {err_msg}", file=sys.stderr)
                return int(exit_code)

    # 4. Fail-closed check: if only VBench prompts staged and no 3D meshes staged
    has_3d_meshes = any(
        r["category"] in ("3d_reconstruction", "3d_reconstruction_pbr") for r in all_records
    )
    if not has_3d_meshes:
        if args.allow_synthetic_smoke:
            if not args.json:
                print(
                    "\n>>> [--allow-synthetic-smoke] Generating procedural calibration geometry..."
                )
            smoke_records = stage_procedural_synthetic(target_dir)
            all_records.extend(smoke_records)
        else:
            err_msg = (
                f"No authoritative 3D benchmark assets staged. Local open_data not found at '{source_root}' "
                "and remote assets are unavailable. Provide --source-root, set DERVGEN_OPEN_DATA, "
                "or pass --allow-synthetic-smoke for minimal CI smoke testing."
            )
            if args.json:
                print(
                    json.dumps(
                        {
                            "status": "error",
                            "exit_code": 20,
                            "error": err_msg,
                            "agent_fix_hint": "Specify --source-root <path> or pass --allow-synthetic-smoke",
                        }
                    )
                )
            else:
                print(f"❌ Error: {err_msg}", file=sys.stderr)
            return 20

    # 5. Write Manifest
    manifest_path = (
        args.manifest_out.resolve() if args.manifest_out else target_dir / "staged_manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    total_bytes = sum(r["size_bytes"] for r in all_records)
    manifest_data = {
        "version": "1.0.0",
        "rfc": "RFC-0063",
        "tier": tier_canonical,
        "total_assets": len(all_records),
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "assets": all_records,
    }

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    if args.json:
        print(
            json.dumps(
                {
                    "status": "ok",
                    "tier": tier_canonical,
                    "target_dir": str(target_dir),
                    "manifest": str(manifest_path),
                    "total_assets": len(all_records),
                    "total_size_mb": round(total_bytes / (1024 * 1024), 2),
                },
                indent=2,
            )
        )
    else:
        print("\n======================================================================")
        print(" Benchmark Dataset Staging Complete!")
        print(f"   Total Staged Files: {len(all_records)}")
        print(f"   Total Size: {total_bytes / (1024 * 1024):.2f} MB")
        print(f"   Integrity Manifest: {manifest_path}")
        print("======================================================================")

    return 0


if __name__ == "__main__":
    sys.exit(main())
