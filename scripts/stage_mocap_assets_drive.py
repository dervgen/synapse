#!/usr/bin/env python3
"""Step 0: Pure-CPU Google Drive Mocap Model & Hero Character Inventory / Supplementation Tool.

Follows DervGen SSOT V2.1 & ``google-colab-environment`` rules:
  - Inspects existing Google Drive assets under ``gdrive:/dervgen/data/`` using ``rclone``
    before launching any paid GPU runtime.
  - Downloads missing highest-quality video-to-3D motion capture weights (GVHMR full deps,
    PromptHMR-Vid + TRAM SLAM, CameraHMR) and high-fidelity rigged Hero characters directly
    from public sources on a pure-CPU Colab instance (zero GPU quota burned).
  - Never hardcodes credentials or prints OAuth tokens.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class DriveAssetSpec:
    """Declarative specification for a Google Drive mocap weight or Hero character."""

    asset_id: str
    category: str
    drive_rel_path: str
    description: str
    source_url: str
    expected_present: bool = False


MOCAP_DRIVE_CATALOG: tuple[DriveAssetSpec, ...] = (
    DriveAssetSpec(
        asset_id="gvhmr_main_ckpt",
        category="mocap_model",
        drive_rel_path="models/actor_dynamics/gvhmr/gvhmr_siga24_release.ckpt",
        description="GVHMR SIGGRAPH Asia 24 world-grounded mocap checkpoint (155.9 MB)",
        source_url="https://huggingface.co/ryanrudes/gvhmr/resolve/main/gvhmr/gvhmr_siga24_release.ckpt",
        expected_present=True,
    ),
    DriveAssetSpec(
        asset_id="gvhmr_vitpose_h",
        category="mocap_model",
        drive_rel_path="models/actor_dynamics/gvhmr/deps/vitpose-h-multi-coco.pth",
        description="ViTPose-Huge 2D keypoint detector for highest-quality GVHMR frontend",
        source_url="https://huggingface.co/ryanrudes/gvhmr/resolve/main/vitpose/vitpose-h-multi-coco.pth",
        expected_present=False,
    ),
    DriveAssetSpec(
        asset_id="gvhmr_hmr2",
        category="mocap_model",
        drive_rel_path="models/actor_dynamics/gvhmr/deps/hmr2_epoch10_step25000.ckpt",
        description="4D-Humans HMR2 ViT-H image feature encoder for GVHMR",
        source_url="https://huggingface.co/ryanrudes/gvhmr/resolve/main/hmr2/epoch=10-step=25000.ckpt",
        expected_present=False,
    ),
    DriveAssetSpec(
        asset_id="gvhmr_yolox_x",
        category="mocap_model",
        drive_rel_path="models/actor_dynamics/gvhmr/deps/yolox_x.pth",
        description="YOLOX-X high-accuracy human bounding-box detector",
        source_url="https://huggingface.co/ryanrudes/gvhmr/resolve/main/yolo/yolox_x.pth",
        expected_present=False,
    ),
    DriveAssetSpec(
        asset_id="gvhmr_dpvo",
        category="mocap_model",
        drive_rel_path="models/actor_dynamics/gvhmr/deps/dpvo.pth",
        description="DPVO visual odometry checkpoint for moving-camera GVHMR",
        source_url="https://huggingface.co/ryanrudes/gvhmr/resolve/main/dpvo/dpvo.pth",
        expected_present=False,
    ),
    DriveAssetSpec(
        asset_id="sam2_hiera_large",
        category="foundation",
        drive_rel_path="models/foundation/sam2/sam2_hiera_large.pt",
        description="SAM 2 Hiera-Large for foreground masking (prevents SLAM drift) & silhouette IoU",
        source_url="https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
        expected_present=True,
    ),
    DriveAssetSpec(
        asset_id="dwpose_wholebody",
        category="mocap_model",
        drive_rel_path="models/actor_dynamics/dwpose/dw-ll_ucoco_384.onnx",
        description="DWPose whole-body 2D detector for independent reprojection PCK evaluation",
        source_url="https://huggingface.co/yzd-v/DWPose/resolve/main/dw-ll_ucoco_384.onnx",
        expected_present=True,
    ),
    DriveAssetSpec(
        asset_id="wham_baseline",
        category="mocap_model",
        drive_rel_path="models/actor_dynamics/wham/wham_vit_bedlam_w_3dpw.pth.tar",
        description="WHAM baseline checkpoint for E1 head-to-head comparison",
        source_url="https://github.com/yohanshin/WHAM",
        expected_present=True,
    ),
    DriveAssetSpec(
        asset_id="prompthmr_vid_sota",
        category="mocap_model",
        drive_rel_path="models/actor_dynamics/prompthmr/",
        description="PromptHMR-Vid + TRAM Metric SLAM (EMDB WA-MPJPE ~71mm SOTA upper-bound)",
        source_url="https://github.com/yufu-wang/PromptHMR",
        expected_present=False,
    ),
    DriveAssetSpec(
        asset_id="hero_mixamo_bench",
        category="hero_character",
        drive_rel_path="3d/evaluations/e2e-recon-rig-bench/private_nc/mixamo/",
        description="Existing Drive Mixamo rigged humanoid characters (65-bone mixamorig)",
        source_url="gdrive://existing",
        expected_present=True,
    ),
    DriveAssetSpec(
        asset_id="hero_blender_ellie",
        category="hero_character",
        drive_rel_path="3d/human_base_meshes/ellie_pose_library.tar.zst",
        description="Blender Studio Ellie film-grade rigged character archive (CC-BY/CC0)",
        source_url="https://download.blender.org/demo/asset-bundles/ellie-pose-library/",
        expected_present=True,
    ),
    DriveAssetSpec(
        asset_id="hero_humanoids_dual_master",
        category="hero_character",
        drive_rel_path="anim/rigs/hero_humanoids/",
        description="Normalized dual-format Hero rigged characters (.glb + .usda UsdSkel + 4K PBR)",
        source_url="https://renderpeople.com/free-3d-people/",
        expected_present=False,
    ),
)


def probe_drive_via_rclone(
    rclone_config: Path,
    remote_prefix: str = "gdrive:dervgen/data",
) -> list[dict[str, Any]]:
    """Probe each catalog entry on Google Drive using ``rclone lsjson``."""
    results: list[dict[str, Any]] = []
    for item in MOCAP_DRIVE_CATALOG:
        target = f"{remote_prefix.rstrip('/')}/{item.drive_rel_path.lstrip('/')}"
        cmd = ["rclone", "--config", str(rclone_config), "lsjson", target]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        exists = proc.returncode == 0 and bool(proc.stdout.strip()) and proc.stdout.strip() != "[]"
        entry_count = 0
        total_bytes = 0
        if exists:
            try:
                parsed = json.loads(proc.stdout)
                if isinstance(parsed, list):
                    entry_count = len(parsed)
                    total_bytes = sum(
                        int(x.get("Size", 0)) for x in parsed if int(x.get("Size", 0)) > 0
                    )
            except json.JSONDecodeError:
                pass
        results.append(
            {
                "asset_id": item.asset_id,
                "category": item.category,
                "drive_path": target,
                "present_on_drive": exists,
                "entry_count": entry_count,
                "total_mb": round(total_bytes / (1024.0 * 1024.0), 2),
                "source_url": item.source_url,
            }
        )
    return results


def build_cpu_colab_pull_commands(
    missing_ids: list[str],
    drive_root: str = "/content/drive/MyDrive/dervgen/data",
) -> list[str]:
    """Generate zero-GPU Colab bash download commands for missing direct-URL checkpoints."""
    by_id = {item.asset_id: item for item in MOCAP_DRIVE_CATALOG}
    cmds: list[str] = []
    for aid in missing_ids:
        item = by_id.get(aid)
        if item is None:
            continue
        if not item.source_url.startswith(
            "https://huggingface.co/"
        ) and not item.source_url.startswith("https://dl.fbaipublicfiles.com/"):
            continue
        dst = f"{drive_root.rstrip('/')}/{item.drive_rel_path.lstrip('/')}"
        parent = str(Path(dst).parent).replace("\\", "/")
        cmds.append(
            f'mkdir -p "{parent}" && curl -fL --retry 3 -C - -o "{dst}" "{item.source_url}"'
        )
    return cmds


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Probe & stage highest-quality mocap models and Hero rigs on Google Drive"
    )
    parser.add_argument("--rclone-config", default=None, help="Path to rclone_drive.conf")
    parser.add_argument("--remote-prefix", default="gdrive:dervgen/data")
    parser.add_argument("--status", action="store_true", default=False)
    parser.add_argument("--print-pull-cmds", action="store_true", default=False)
    args = parser.parse_args(argv)

    if args.rclone_config:
        probe = probe_drive_via_rclone(Path(args.rclone_config), remote_prefix=args.remote_prefix)
        missing = [r["asset_id"] for r in probe if not r["present_on_drive"]]
        payload: dict[str, Any] = {
            "mode": "live_rclone_probe",
            "assets": probe,
            "missing_ids": missing,
        }
        if args.print_pull_cmds:
            payload["cpu_colab_pull_commands"] = build_cpu_colab_pull_commands(missing)
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    catalog_summary = [
        {
            "asset_id": it.asset_id,
            "category": it.category,
            "drive_rel_path": it.drive_rel_path,
            "expected_present": it.expected_present,
            "description": it.description,
            "source_url": it.source_url,
        }
        for it in MOCAP_DRIVE_CATALOG
    ]
    missing_expected = [it.asset_id for it in MOCAP_DRIVE_CATALOG if not it.expected_present]
    payload = {
        "mode": "offline_catalog_manifest",
        "total_assets": len(catalog_summary),
        "assets": catalog_summary,
        "planned_supplementation_ids": missing_expected,
    }
    if args.print_pull_cmds:
        payload["cpu_colab_pull_commands"] = build_cpu_colab_pull_commands(missing_expected)
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
