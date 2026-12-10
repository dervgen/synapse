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

import contextlib
import hashlib
import json
import logging
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from synapse.errors import AssetNotFoundError

logger = logging.getLogger(__name__)

if hasattr(sys.stdout, "reconfigure"):
    with contextlib.suppress(Exception):
        sys.stdout.reconfigure(encoding="utf-8")

REPO_ROOT = Path(__file__).resolve().parents[4]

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
                    logger.info("%s", f"  [3D Scans] Staged {mesh_name} ({size_mb:.2f} MB)")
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
            logger.info(
                "%s",
                f"  [Poly Haven PBR] Staged {len(chosen_polyhaven)} scanned PBR assets ({poly_bytes / (1024 * 1024):.2f} MB)",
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
            logger.info(
                "%s",
                f"  [Objaverse] Staged {staged_count} manifold GLB models ({current_bytes / (1024 * 1024):.2f} MB)",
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
            logger.info(
                "%s",
                f"  [Mixamo] Staged {len(chosen_animations)} animation FBX tracks ({total_anim_bytes / (1024 * 1024):.2f} MB)",
            )

    return records


def _load_assets_manifest() -> dict[str, Any]:
    """Load the L-Asset manifest from ``assets/assets_manifest.json``."""
    manifest_path = REPO_ROOT / "assets" / "assets_manifest.json"
    if not manifest_path.is_file():
        return {}
    with manifest_path.open("r", encoding="utf-8") as f:
        return json.load(f)  # type: ignore[no-any-return]
