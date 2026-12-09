#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Materialize Track A 3D->2D FaceTexBench-v2 bundles & real SimHash64 fingerprints (Phase E1 / PR-M89-05)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, cast

_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_DIR = _REPO_ROOT / "python"
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from synapse.bench.face_tex_bench import (
    compute_face_asset_simhash64,
    face_tex_asset_seed,
    is_dummy_simhash64,
    simhash64_hamming_distance,
)
from synapse.bench.face_tex_rig import (
    EVAL_LIGHT_SUITES,
    FaceCameraRigPreset,
    FaceRendererBackend,
    build_face_camera_rig,
    build_gt_facial_head,
    compute_min_view_separation_deg,
    render_face_benchmark_bundle,
)
from synapse.errors import ContractValidationError, SynapseError

DEFAULT_MANIFEST_PATH = _REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"
DEFAULT_DECONTAM_LOCK_PATH = _REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"


def _canonical_bundle_meta_sha256(
    asset_id: str,
    skin_profile: str,
    input_rig: FaceCameraRigPreset,
    input_lights: tuple[str, ...],
    *,
    render_size: int = 128,
    orbit_frames: int = 8,
) -> str:
    """Compute exact SHA-256 of canonical ``bundle_meta.json`` produced by ``render_face_benchmark_bundle``."""
    in_views = build_face_camera_rig(
        input_rig, width=render_size, height=render_size, orbit_frames=orbit_frames
    )
    ev_views = build_face_camera_rig("rig_eval_novel_8v", width=render_size, height=render_size)
    min_sep = compute_min_view_separation_deg(in_views, ev_views)
    eval_lights = tuple(EVAL_LIGHT_SUITES.keys())
    payload = json.dumps(
        {
            "asset_id": asset_id,
            "skin_profile": skin_profile,
            "input_rig": input_rig,
            "input_lights": list(input_lights),
            "eval_lights": list(eval_lights),
            "min_view_separation_deg": round(min_sep, 3),
            "input_views": [v.to_dict() for v in in_views],
            "eval_views": [v.to_dict() for v in ev_views],
        },
        indent=2,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _canonical_first_input_view_name(input_rig: FaceCameraRigPreset) -> str:
    views = build_face_camera_rig(input_rig, width=128, height=128, orbit_frames=8)
    first = views[0]
    return f"{first.view_index:02d}_{first.name}.png"


def compute_asset_simhash64_from_item(
    item: dict[str, Any],
    *,
    uv_resolution: int = 128,
) -> str:
    """Synthesize canonical GT head fixture for *item* and compute its real 64-bit SimHash64."""
    aid = str(item["asset_id"])
    skin = str(item.get("skin_profile", "fitz_iii"))
    oily = float(item.get("oily_tzone_boost", 0.0))
    wrinkle = float(item.get("age_wrinkle_strength", 0.0))
    seed = face_tex_asset_seed(aid)
    gt = build_gt_facial_head(
        aid,
        skin_profile=skin,
        resolution=uv_resolution,
        seed=seed,
        oily_tzone_boost=oily,
        age_wrinkle_strength=wrinkle,
    )
    deformed_verts = gt.template.deform(id_coeffs=gt.id_coeffs)
    wrinkle_delta = gt.gt_pack.wrinkle_bank.normal_deltas.get("brow_raise")
    return compute_face_asset_simhash64(
        deformed_verts,
        gt.template.faces,
        base_vertices=gt.template.vertices,
        albedo=gt.gt_pack.albedo,
        roughness=gt.gt_pack.roughness,
        wrinkle_delta=wrinkle_delta,
    )


def default_capture_spec_for_item(item: dict[str, Any]) -> dict[str, Any]:
    """Return canonical Track A / Track B capture relpaths, SHA-256s, consent ID, and legal tier."""
    aid = str(item["asset_id"])
    track = str(item["track"])
    tier = str(item["tier"])
    if track == "track_b_real_capture":
        if tier == "tier_b2_holdout_video":
            relpaths = [
                f"captures/{aid}/holdout_orbit.mp4",
                f"captures/{aid}/capture_meta.json",
            ]
        elif tier == "tier_b3_real_occlusion":
            relpaths = [
                f"captures/{aid}/light_left.png",
                f"captures/{aid}/light_right.png",
                f"captures/{aid}/occlusion_mask.png",
            ]
        else:
            relpaths = [
                f"captures/{aid}/light_left.png",
                f"captures/{aid}/light_right.png",
            ]
        existing_relpaths = item.get("capture_relpaths")
        existing_shas = item.get("capture_sha256s")
        existing_consent = str(item.get("consent_release_id", "")).strip()
        return {
            "capture_relpaths": list(existing_relpaths) if existing_relpaths else relpaths,
            "capture_sha256s": dict(existing_shas) if isinstance(existing_shas, dict) else {},
            "consent_release_id": existing_consent or f"pending_studio_release_{aid}",
            "eval_only_nc": bool(item.get("eval_only_nc", True)),
            "commercial_allowed": bool(item.get("commercial_allowed", False)),
        }

    # Track A: deterministic 3D GT bundles materialized under track_a/<id>/
    input_rig = cast(FaceCameraRigPreset, item.get("input_rig", "rig_5v_arc"))
    input_lights = tuple(
        str(x) for x in item.get("input_lights", ("Light-LeftKey", "Light-RightKey"))
    )
    first_view = _canonical_first_input_view_name(input_rig)
    meta_rel = f"track_a/{aid}/bundle_meta.json"
    relpaths = [meta_rel] + [f"track_a/{aid}/views_input/{lt}/{first_view}" for lt in input_lights]
    meta_sha = _canonical_bundle_meta_sha256(
        aid,
        str(item.get("skin_profile", "fitz_iii")),
        input_rig,
        input_lights,
    )
    existing_shas = (
        dict(item.get("capture_sha256s", {}))
        if isinstance(item.get("capture_sha256s"), dict)
        else {}
    )
    existing_shas[meta_rel] = meta_sha
    return {
        "capture_relpaths": relpaths,
        "capture_sha256s": existing_shas,
        "consent_release_id": str(item.get("consent_release_id", "")),
        "eval_only_nc": bool(item.get("eval_only_nc", False)),
        "commercial_allowed": bool(item.get("commercial_allowed", True)),
    }


def update_manifest_and_decontam_lock(
    manifest_path: Path,
    *,
    decontam_lock_path: Path | None = None,
    uv_resolution: int = 128,
    min_hamming_bits: int = 6,
) -> dict[str, Any]:
    """Recompute real 64-bit geometric/perceptual SimHash64s for ``manifest_v2.json`` and sync lock."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    assets: list[dict[str, Any]] = list(raw.get("assets", []))
    computed_hashes: list[tuple[str, str, str]] = []  # (asset_id, simhash64, sha256)

    for item in assets:
        aid = str(item["asset_id"])
        sh = compute_asset_simhash64_from_item(item, uv_resolution=uv_resolution)
        if is_dummy_simhash64(sh):
            raise ContractValidationError(
                f"Computed SimHash64 '{sh}' for '{aid}' failed non-placeholder check."
            )
        item["simhash64"] = sh
        spec = default_capture_spec_for_item(item)
        item["capture_relpaths"] = spec["capture_relpaths"]
        item["capture_sha256s"] = spec["capture_sha256s"]
        item["consent_release_id"] = spec["consent_release_id"]
        item["eval_only_nc"] = spec["eval_only_nc"]
        item["commercial_allowed"] = spec["commercial_allowed"]

        meta_rel = f"track_a/{aid}/bundle_meta.json"
        lock_sha = str(spec["capture_sha256s"].get(meta_rel, ""))
        computed_hashes.append((aid, sh, lock_sha))

    # Verify pairwise Hamming separation across all distinct identities
    min_pair_dist = 64
    for i in range(len(computed_hashes)):
        for j in range(i + 1, len(computed_hashes)):
            dist = simhash64_hamming_distance(computed_hashes[i][1], computed_hashes[j][1])
            min_pair_dist = min(min_pair_dist, dist)
            if dist < min_hamming_bits:
                raise ContractValidationError(
                    f"Insufficient SimHash64 Hamming separation ({dist} < {min_hamming_bits}) "
                    f"between '{computed_hashes[i][0]}' ({computed_hashes[i][1]}) and "
                    f"'{computed_hashes[j][0]}' ({computed_hashes[j][1]})."
                )

    raw["assets"] = assets
    manifest_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    lock_updated = False
    total_lock_entries = 0
    if decontam_lock_path is not None and decontam_lock_path.is_file():
        lock_raw = json.loads(decontam_lock_path.read_text(encoding="utf-8"))
        preserved = [
            e for e in lock_raw.get("entries", []) if e.get("benchmark") != "face-tex-bench-v2"
        ]
        new_entries = [
            {
                "benchmark": "face-tex-bench-v2",
                "task_id": aid,
                "sha256": lock_sha,
                "geometry_simhash64": sh,
                "skeleton_hash": None,
            }
            for aid, sh, lock_sha in computed_hashes
        ]
        locked_benchmarks = list(lock_raw.get("locked_benchmarks", []))
        if "face-tex-bench-v2" not in locked_benchmarks:
            locked_benchmarks.append("face-tex-bench-v2")
        lock_raw["locked_benchmarks"] = locked_benchmarks
        lock_raw["entries"] = preserved + new_entries
        decontam_lock_path.write_text(json.dumps(lock_raw, indent=2) + "\n", encoding="utf-8")
        lock_updated = True
        total_lock_entries = len(lock_raw["entries"])

    return {
        "status": "ok",
        "manifest_path": str(manifest_path),
        "updated_assets": len(computed_hashes),
        "min_pairwise_hamming_bits": min_pair_dist,
        "decontam_lock_updated": lock_updated,
        "total_lock_entries": total_lock_entries,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build isolated Track A 3D->2D facial benchmark bundles (NEG-FT08) & SimHash64."
    )
    p.add_argument("--output-dir", default="", help="Root output directory for bundles.")
    p.add_argument("--assets", default="FT01:fitz_i,FT02:fitz_iii,FT03:fitz_iv,FT04:fitz_vi")
    p.add_argument(
        "--input-rig",
        choices=["rig_1v_front", "rig_5v_arc", "rig_orbit_60f_expr"],
        default="rig_5v_arc",
    )
    p.add_argument("--render-size", type=int, default=128)
    p.add_argument("--uv-resolution", type=int, default=128)
    p.add_argument("--renderer", choices=["preview_sw", "fulgur", "caelum"], default="preview_sw")
    p.add_argument(
        "--manifest",
        default=str(DEFAULT_MANIFEST_PATH),
        help="Path to FaceTexBench-v2 manifest_v2.json.",
    )
    p.add_argument(
        "--decontam-lock",
        default=str(DEFAULT_DECONTAM_LOCK_PATH),
        help="Path to data/manifests/decontam_simhash.lock.json.",
    )
    p.add_argument(
        "--update-manifest-simhash",
        action="store_true",
        help="Recompute real 64-bit SimHash64s for all manifest_v2.json assets and sync decontam lock.",
    )
    p.add_argument("--json", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.update_manifest_simhash:
            lock_p = Path(args.decontam_lock) if args.decontam_lock else None
            res = update_manifest_and_decontam_lock(
                Path(args.manifest),
                decontam_lock_path=lock_p,
                uv_resolution=args.uv_resolution,
            )
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                print(
                    f"Updated {res['updated_assets']} FaceTexBench-v2 SimHash64 entries "
                    f"(min pairwise Hamming={res['min_pairwise_hamming_bits']} bits)"
                )
            return 0

        if not args.output_dir:
            raise ContractValidationError(
                "--output-dir is required unless --update-manifest-simhash is specified.",
                agent_fix_hint="Pass '--output-dir <dir>' or '--update-manifest-simhash'.",
            )

        out_root = Path(args.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        rig = cast(FaceCameraRigPreset, args.input_rig)
        renderer = cast(FaceRendererBackend, args.renderer)

        summaries = []
        for token in args.assets.split(","):
            tok = token.strip()
            if not tok:
                continue
            if ":" in tok:
                aid, skin = tok.split(":", 1)
            else:
                aid, skin = tok, "fitz_iii"
            aid_clean = aid.strip()
            gt = build_gt_facial_head(
                aid_clean,
                skin_profile=skin.strip(),
                resolution=args.uv_resolution,
                seed=face_tex_asset_seed(aid_clean),
            )
            deformed_verts = gt.template.deform(id_coeffs=gt.id_coeffs)
            simhash64 = compute_face_asset_simhash64(
                deformed_verts,
                gt.template.faces,
                base_vertices=gt.template.vertices,
                albedo=gt.gt_pack.albedo,
                roughness=gt.gt_pack.roughness,
                wrinkle_delta=gt.gt_pack.wrinkle_bank.normal_deltas.get("brow_raise"),
            )
            bundle = render_face_benchmark_bundle(
                gt,
                input_rig=rig,
                render_size=args.render_size,
                output_root=out_root,
                renderer=renderer,
            )
            summaries.append(
                {
                    "asset_id": bundle.asset_id,
                    "skin_profile": gt.skin_profile,
                    "simhash64": simhash64,
                    "input_rig": bundle.input_rig,
                    "input_view_count": len(bundle.input_views),
                    "eval_view_count": len(bundle.eval_views),
                    "min_view_separation_deg": round(bundle.min_view_separation_deg, 3),
                    "input_dir": str(bundle.input_dir),
                    "eval_dir": str(bundle.eval_dir),
                }
            )

        payload = {"status": "ok", "bundle_count": len(summaries), "bundles": summaries}
        if args.json:
            print(json.dumps(payload, indent=2))
        else:
            print(f"Built {len(summaries)} isolated FaceTexBench-v2 bundles in {out_root}")
        return 0
    except SynapseError as exc:
        err = {
            "status": "error",
            "exit_code": int(exc.exit_code),
            "message": str(exc),
            "agent_fix_hint": exc.agent_fix_hint,
        }
        if args.json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    sys.exit(main())
