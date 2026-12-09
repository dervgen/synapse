#!/usr/bin/env python3
"""Deterministic Apache-2.0 training smoke corpora stager & verifier (PLAN-M89 PR-M89-06).

Stages and verifies minimal real contract-valid smoke corpora into ``--output-dir``:
  1. ``local_dpo/`` — Localized DPO chosen/rejected video pairs + Rule R8 ROI masks
     (via :func:`synapse.training.local_dpo.run_local_dpo_construct_job`).
  2. ``ui_distillation/`` — UI-Distillation v3.0 4-stream sanitized JSONL
     (``golden_sft.jsonl``, ``dpo_pairs.jsonl``, ``prm_steps.jsonl``, ``visual_critic.jsonl``)
     + ``manifest.json`` (via :class:`synapse.training.ui_causal_distillation.UiDistillationPackager`).
  3. ``lora_shards/`` — Pre-encoded WebDataset ``.tar`` smoke shards with valid 7ch Wan
     ``fgpp_cond`` + SO(3) camera matrices (via :class:`synapse.training.feature_store.FeatureStoreBuilder`).

All generated fixtures carry explicit ``Apache-2.0`` SPDX licensing and pass commercial
training gates (``commercial_only=True, require_license_metadata=True``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    format_structured_caption,
    iter_feature_shards,
)
from synapse.training.local_dpo import (
    run_local_dpo_construct_job,
    validate_roi_mask_coverage,
)
from synapse.training.ui_causal_distillation import (
    SCHEMA_VERSION_V3,
    CausalRationaleRecord,
    UiCausalGroupRecord,
    UiDistillationPackager,
)

LICENSE_SPDX = "Apache-2.0"
UI_STREAM_FILES: tuple[str, ...] = (
    "golden_sft.jsonl",
    "dpo_pairs.jsonl",
    "prm_steps.jsonl",
    "visual_critic.jsonl",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_valid_wan7_control(num_frames: int, height: int, width: int) -> np.ndarray:
    """Build a deterministic [7, T, H, W] Wan control tensor passing Gates 2w & 4w."""
    ctrl = np.zeros((7, num_frames, height, width), dtype=np.float32)
    # Channel 0: log-encoded depth in [0.15, 0.85] -> log_span = 0.70 >= 0.005
    grad_x = np.linspace(0.15, 0.85, width, dtype=np.float32)
    ctrl[0] = np.broadcast_to(grad_x[None, None, :], (num_frames, height, width))
    # Channels 1..3: unit-length world normals (0, 0, 1) -> norm == 1.0
    ctrl[3] = 1.0
    # Channels 4..6: low-amplitude directional flow / albedo cues
    ctrl[4] = 0.25
    ctrl[5] = 0.50
    ctrl[6] = 0.75
    return ctrl


def stage_local_dpo_smoke(output_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    """Generate two deterministic Local-DPO chosen/rejected pairs with Rule R8 ROI masks."""
    dpo_root = output_dir / "local_dpo"
    dpo_root.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []

    prompts = (
        "localized silhouette and silhouette-boundary geometry refinement",
        "localized specular highlight and surface smoothness restoration",
    )
    for idx, prompt in enumerate(prompts):
        sample_id = f"local_dpo_{idx:04d}"
        sample_dir = dpo_root / sample_id
        job = run_local_dpo_construct_job(
            strategy="procedural_artifact",
            num_frames=5,
            height=32,
            width=32,
            num_regions=2,
            seed=seed + idx,
            prompt=prompt,
            sample_id=sample_id,
            output_dir=sample_dir,
            license_spdx=LICENSE_SPDX,
            commercial_only=True,
            require_license_metadata=True,
        )
        file_hashes: dict[str, str] = {}
        for fname in ("chosen.npy", "rejected.npy", "union_mask.npy", "region_masks.npy"):
            fp = sample_dir / fname
            if fp.is_file():
                file_hashes[fname] = _sha256_file(fp)
        entries.append(
            {
                "sample_id": sample_id,
                "rel_dir": sample_id,
                "license_spdx": LICENSE_SPDX,
                "commercial_allowed": True,
                "roi_coverage": job["roi_coverage"],
                "chosen_shape": job["chosen_shape"],
                "files_sha256": file_hashes,
            }
        )

    manifest = {
        "schema_version": "local_dpo_smoke_v1",
        "license_spdx": LICENSE_SPDX,
        "commercial_allowed": True,
        "sample_count": len(entries),
        "samples": entries,
    }
    (dpo_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def stage_ui_distillation_smoke(output_dir: Path) -> dict[str, Any]:
    """Generate UI-Distillation v3.0 4-stream JSONL corpus + manifest."""
    ui_root = output_dir / "ui_distillation"
    groups = [
        UiCausalGroupRecord(
            group_id="smoke-ui-001",
            schema_version=SCHEMA_VERSION_V3,
            prompt="Create a chamfered studio pedestal and refine edge bevel to 2mm",
            mcp_calls=(
                {"tool": "mesh_create_box", "args": {"size_m": [0.4, 0.8, 0.4]}},
                {"tool": "mesh_bevel", "args": {"width_m": 0.002, "segments": 2}},
            ),
            rejected_undo_calls=({"tool": "mesh_bevel", "args": {"width_m": 0.06, "segments": 1}},),
            causal_rationale=CausalRationaleRecord(
                causal_trigger="undo_correction",
                purpose="Revert oversized 60mm bevel that collapsed top face and apply crisp 2mm chamfer",
                provenance="undo_prompt",
                confidence=0.98,
                observed_evidence={"metric": "min_edge_length_mm", "before": 0.1, "after": 2.0},
            ),
            perceptual_actions=(
                {"seq": 1, "kind": "orbit_camera", "payload": {"yawDeg": 35, "pitchDeg": 15}},
            ),
            step_annotations=(
                {"stepId": "step-001", "correctness": "+"},
                {"stepId": "step-002", "correctness": "+"},
            ),
            pre_action_screenshot_ref="cas://sha256/smoke_ui_001_pre.png",
            post_action_screenshot_ref="cas://sha256/smoke_ui_001_post.png",
            capture_fidelity="gpu",
            license_spdx=LICENSE_SPDX,
        ),
        UiCausalGroupRecord(
            group_id="smoke-ui-002",
            schema_version=SCHEMA_VERSION_V3,
            prompt="Recalculate inverted face normals on ceramic mug handle",
            mcp_calls=({"tool": "mesh_recalculate_normals", "args": {"target": "mug_handle"}},),
            causal_rationale=CausalRationaleRecord(
                causal_trigger="visual_defect_fix",
                purpose="Correct inside-out normals on handle inner arch detected in back-face diagnostic",
                provenance="user_explicit",
                confidence=0.99,
            ),
            perceptual_actions=(
                {"seq": 1, "kind": "toggle_overlay", "payload": {"mode": "face_orientation"}},
            ),
            step_annotations=({"stepId": "step-003", "correctness": "+"},),
            pre_action_screenshot_ref="cas://sha256/smoke_ui_002_pre.png",
            post_action_screenshot_ref="cas://sha256/smoke_ui_002_post.png",
            capture_fidelity="native",
            license_spdx=LICENSE_SPDX,
        ),
    ]
    packager = UiDistillationPackager(commercial_only=True, require_license_metadata=True)
    stats = packager.package_to_dir(groups, ui_root)
    return {
        "schema_version": SCHEMA_VERSION_V3,
        "license_spdx": LICENSE_SPDX,
        "commercial_allowed": True,
        "counts": {
            "total_groups": stats.total_groups,
            "golden_sft": stats.golden_sft_count,
            "dpo_pairs": stats.dpo_pair_count,
            "prm_steps": stats.prm_step_count,
            "visual_critic": stats.visual_critic_count,
        },
        "files_sha256": dict(stats.file_sha256),
    }


def stage_lora_smoke_shards(output_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    """Generate minimal valid LoRA WebDataset ``.tar`` smoke shards."""
    lora_root = output_dir / "lora_shards"
    lora_root.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    enc = LinearProjectionEncoder()
    txt = LinearProjectionTextEncoder()
    builder = FeatureStoreBuilder(
        enc,
        txt,
        commercial_only=True,
        require_license_metadata=True,
    )

    t_frames, h, w = 5, 32, 32
    fgpp_cond = _make_valid_wan7_control(t_frames, h, w)
    cam_mats = np.broadcast_to(np.eye(4, dtype=np.float32), (t_frames, 4, 4)).copy()

    sample_specs = (
        ("lora_smoke_0000", "matte ceramic tea bowl", "soft studio key light", "static tripod"),
        ("lora_smoke_0001", "brushed aluminum lamp", "neutral overcast dome", "slow 15deg orbit"),
    )
    for sample_id, subject, lighting, motion in sample_specs:
        frames = rng.integers(24, 232, size=(t_frames, h, w, 3), dtype=np.uint8)
        caption = format_structured_caption(
            trigger_token="sks",
            subject_desc=subject,
            lighting_env=lighting,
            camera_motion=motion,
            art_style_tag="physically based studio render",
        )
        src_sha = hashlib.sha256(frames.tobytes()).hexdigest()
        builder.add_sample(
            sample_id=sample_id,
            video_frames=frames,
            caption=caption,
            fgpp_cond=fgpp_cond,
            camera_matrices=cam_mats,
            source_sha256=src_sha,
            license_spdx=LICENSE_SPDX,
        )

    shard_paths = builder.build_shards(lora_root)
    shards_meta = [
        {
            "filename": sp.name,
            "bytes": sp.stat().st_size,
            "sha256": _sha256_file(sp),
        }
        for sp in shard_paths
    ]
    manifest = {
        "schema_version": "lora_smoke_shards_v1",
        "license_spdx": LICENSE_SPDX,
        "commercial_allowed": True,
        "sample_count": len(sample_specs),
        "rejected_count": builder.rejected_count,
        "shards": shards_meta,
    }
    (lora_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def stage_all_training_smoke_corpora(output_dir: Path, *, seed: int = 42) -> dict[str, Any]:
    """Stage Local-DPO, UI-Distillation v3.0, and LoRA smoke shards into *output_dir*."""
    output_dir.mkdir(parents=True, exist_ok=True)
    local_dpo = stage_local_dpo_smoke(output_dir, seed=seed)
    ui_distill = stage_ui_distillation_smoke(output_dir)
    lora_shards = stage_lora_smoke_shards(output_dir, seed=seed)

    top_manifest: dict[str, Any] = {
        "schema_version": "training_smoke_corpora_v1",
        "license_spdx": LICENSE_SPDX,
        "commercial_allowed": True,
        "seed": seed,
        "corpora": {
            "local_dpo": local_dpo,
            "ui_distillation": ui_distill,
            "lora_shards": lora_shards,
        },
    }
    (output_dir / "staging_manifest.json").write_text(
        json.dumps(top_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return top_manifest


def verify_training_smoke_corpora(output_dir: Path) -> list[str]:
    """Read back and validate SHA-256, schema, and tensor contracts for all 3 corpora."""
    errors: list[str] = []
    top_path = output_dir / "staging_manifest.json"
    if not top_path.is_file():
        return [f"Missing staging_manifest.json at '{top_path}'"]

    try:
        top = json.loads(top_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return [f"Invalid JSON in staging_manifest.json: {exc}"]

    if top.get("license_spdx") != LICENSE_SPDX or top.get("commercial_allowed") is not True:
        errors.append("Top-level staging_manifest.json must declare Apache-2.0 commercial_allowed.")

    # 1. Verify Local-DPO
    dpo_manifest_path = output_dir / "local_dpo" / "manifest.json"
    if not dpo_manifest_path.is_file():
        errors.append(f"Missing local_dpo manifest at '{dpo_manifest_path}'")
    else:
        dpo_m = json.loads(dpo_manifest_path.read_text(encoding="utf-8"))
        samples = dpo_m.get("samples", [])
        if not samples:
            errors.append("local_dpo manifest contains 0 samples")
        for s in samples:
            s_dir = output_dir / "local_dpo" / str(s["rel_dir"])
            for fname, expected_sha in dict(s.get("files_sha256", {})).items():
                fp = s_dir / fname
                if not fp.is_file():
                    errors.append(f"local_dpo missing file '{fp}'")
                elif _sha256_file(fp) != expected_sha:
                    errors.append(f"local_dpo sha256 mismatch on '{fp}'")
            chosen_p = s_dir / "chosen.npy"
            rejected_p = s_dir / "rejected.npy"
            mask_p = s_dir / "union_mask.npy"
            if chosen_p.is_file() and rejected_p.is_file() and mask_p.is_file():
                chosen = np.load(chosen_p, allow_pickle=False)
                rejected = np.load(rejected_p, allow_pickle=False)
                union_mask = np.load(mask_p, allow_pickle=False)
                if chosen.shape != rejected.shape:
                    errors.append(f"local_dpo {s['sample_id']}: chosen/rejected shape mismatch")
                if np.array_equal(chosen, rejected):
                    errors.append(f"local_dpo {s['sample_id']}: chosen == rejected (no corruption)")
                try:
                    validate_roi_mask_coverage(union_mask)
                except Exception as exc:
                    errors.append(f"local_dpo {s['sample_id']}: invalid ROI coverage ({exc})")

    # 2. Verify UI-Distillation v3.0 4-stream JSONL
    ui_dir = output_dir / "ui_distillation"
    ui_manifest_path = ui_dir / "manifest.json"
    if not ui_manifest_path.is_file():
        errors.append(f"Missing ui_distillation manifest at '{ui_manifest_path}'")
    else:
        ui_m = json.loads(ui_manifest_path.read_text(encoding="utf-8"))
        sha_map = dict(ui_m.get("files_sha256", {}))
        for fname in UI_STREAM_FILES:
            fp = ui_dir / fname
            if not fp.is_file():
                errors.append(f"ui_distillation missing stream '{fp}'")
                continue
            text = fp.read_text(encoding="utf-8")
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if not lines:
                errors.append(f"ui_distillation stream '{fname}' is empty")
                continue
            expected_sha = sha_map.get(fname)
            if expected_sha and _sha256_file(fp) != expected_sha:
                errors.append(f"ui_distillation sha256 mismatch on '{fname}'")
            for ln in lines:
                row = json.loads(ln)
                if row.get("schema_version") != SCHEMA_VERSION_V3:
                    errors.append(f"ui_distillation '{fname}' row has wrong schema_version")
                if row.get("path_sanitized") is not True:
                    errors.append(f"ui_distillation '{fname}' row missing path_sanitized=True")

    # 3. Verify LoRA .tar shards
    lora_dir = output_dir / "lora_shards"
    lora_manifest_path = lora_dir / "manifest.json"
    if not lora_manifest_path.is_file():
        errors.append(f"Missing lora_shards manifest at '{lora_manifest_path}'")
    else:
        lora_m = json.loads(lora_manifest_path.read_text(encoding="utf-8"))
        shard_metas = lora_m.get("shards", [])
        if not shard_metas:
            errors.append("lora_shards manifest lists 0 shards")
        shard_paths: list[Path] = []
        for sm in shard_metas:
            sp = lora_dir / str(sm["filename"])
            if not sp.is_file():
                errors.append(f"lora_shards missing shard '{sp}'")
                continue
            if _sha256_file(sp) != sm.get("sha256"):
                errors.append(f"lora_shards sha256 mismatch on '{sp}'")
            shard_paths.append(sp)
        if shard_paths:
            loaded = list(iter_feature_shards(shard_paths))
            if len(loaded) < int(lora_m.get("sample_count", 1)):
                errors.append(
                    f"lora_shards yielded {len(loaded)} samples, expected >= {lora_m.get('sample_count')}"
                )
            for item in loaded:
                if not bool(np.all(np.isfinite(item["latent"]))):
                    errors.append(
                        f"lora_shards sample {item.get('sample_id')} has non-finite latent"
                    )
                if not bool(np.all(np.isfinite(item["prompt"]))):
                    errors.append(
                        f"lora_shards sample {item.get('sample_id')} has non-finite prompt"
                    )

    return errors


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage and verify deterministic Apache-2.0 training smoke corpora."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for local_dpo/, ui_distillation/, and lora_shards/.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic RNG seed (default: 42).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify staged corpora after generation (readback + SHA-256 + schema gates).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing corpora in --output-dir without regenerating (exits 20 on error).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit pure JSON summary to stdout.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir: Path = args.output_dir

    staged_manifest: dict[str, Any] | None = None
    if not args.verify_only:
        staged_manifest = stage_all_training_smoke_corpora(out_dir, seed=int(args.seed))

    errors: list[str] = []
    verified = bool(args.verify or args.verify_only)
    if verified:
        errors = verify_training_smoke_corpora(out_dir)

    exit_code = 0 if not errors else 20
    payload: dict[str, Any] = {
        "status": "ok" if exit_code == 0 else "error",
        "exit_code": exit_code,
        "output_dir": str(out_dir),
        "verified": verified,
        "license_spdx": LICENSE_SPDX,
        "error_count": len(errors),
        "errors": errors,
    }
    if staged_manifest is not None:
        payload["corpora"] = staged_manifest["corpora"]
    if exit_code != 0:
        payload["agent_fix_hint"] = (
            f"Re-run scripts/stage_training_smoke_corpora.py --output-dir '{out_dir}' --verify "
            "to rebuild and verify all training smoke corpora."
        )

    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        if exit_code == 0:
            print(f"Training smoke corpora ready at {out_dir} (verified={verified}).")
        else:
            print(f"Training smoke corpora verification failed ({len(errors)} errors):")
            for err in errors:
                print(f"  - {err}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
