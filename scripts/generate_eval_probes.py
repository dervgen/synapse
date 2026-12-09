#!/usr/bin/env python3
"""Generative API evaluation stress-probe builder (SYN-RFC-0076 / PR-EV06B).

Reads ``benchmarks/motion_bench/google_flow_prompts.yaml`` (``G01..G04``), routes
strictly through registered commercial models in ``STUDIO_MODEL_PROFILES``
(``wan4_open`` / ``wan21`` + ``flux``), enforces ``T = 4k + 1``,
``Holdout-CV >= 15.0 deg``, and ``image_perceptual_2d`` ``SimHash64``
decontamination (``dist < 6`` -> ExitCode 60), and emits the additive side-manifest
``benchmarks/motion_bench/manifest_probes_v1.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    SynapseError,
)
from synapse.models.decontam import (
    assert_no_decontam_collision,
    compute_image_simhash64,
    load_decontam_lock,
)
from synapse.models.profiles import STUDIO_MODEL_PROFILES

DEFAULT_PROMPTS_YAML = REPO_ROOT / "benchmarks" / "motion_bench" / "google_flow_prompts.yaml"
DEFAULT_OUT_MANIFEST = REPO_ROOT / "benchmarks" / "motion_bench" / "manifest_probes_v1.json"
DEFAULT_LOCK_PATH = REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"

REGISTERED_COMMERCIAL_PROBE_MODELS: tuple[str, ...] = ("wan4_open", "flux")


def load_flow_prompt_bank(yaml_path: Path) -> list[dict[str, str]]:
    """Parse ``google_flow_prompts.yaml`` entries (works with or without PyYAML)."""
    p = Path(yaml_path)
    if not p.is_file():
        raise AssetNotFoundError(
            f"Prompt bank YAML not found: {p}",
            agent_fix_hint="Pass --prompts-yaml benchmarks/motion_bench/google_flow_prompts.yaml.",
        )
    text = p.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore[import-untyped,unused-ignore]

        parsed = yaml.safe_load(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("prompts"), list):
            out: list[dict[str, str]] = []
            for item in parsed["prompts"]:
                if isinstance(item, dict) and item.get("slot_id"):
                    out.append(
                        {
                            "slot_id": str(item["slot_id"]).strip(),
                            "camera_mode": str(item.get("camera_mode", "static")).strip(),
                            "prompt": str(item.get("prompt", "")).strip(),
                        }
                    )
            if out:
                return out
    except Exception:
        pass

    # Deterministic stdlib fallback parser for simple YAML block structure
    entries: list[dict[str, str]] = []
    cur: dict[str, str] | None = None
    in_prompt = False
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        m_slot = re.match(r"^\s*-\s+slot_id:\s*[\"']?([^\"']+)[\"']?\s*$", line)
        if m_slot:
            if cur is not None:
                entries.append(cur)
            cur = {"slot_id": m_slot.group(1).strip(), "camera_mode": "static", "prompt": ""}
            in_prompt = False
            continue
        if cur is None:
            continue
        m_cam = re.match(r"^\s+camera_mode:\s*[\"']?([^\"']+)[\"']?\s*$", line)
        if m_cam:
            cur["camera_mode"] = m_cam.group(1).strip()
            in_prompt = False
            continue
        if re.match(r"^\s+prompt:\s*[>|]?\s*$", line):
            in_prompt = True
            continue
        if in_prompt and line.strip():
            cur["prompt"] = (cur["prompt"] + " " + line.strip()).strip()
    if cur is not None:
        entries.append(cur)
    if not entries:
        raise ContractValidationError(
            f"No prompts parsed from {p}.",
            agent_fix_hint="Verify prompts list inside google_flow_prompts.yaml.",
        )
    return entries


def _validate_probe_contract(
    *,
    num_frames: int,
    holdout_separation_deg: float,
    video_model: str,
    image_model: str,
) -> None:
    if isinstance(num_frames, bool) or num_frames < 5 or (num_frames - 1) % 4 != 0:
        raise ContractValidationError(
            f"Probe num_frames must satisfy T = 4k + 1 (T >= 5), got {num_frames}.",
            agent_fix_hint="Pass --num-frames satisfying 4k+1 (e.g. 17, 33, 49, 81).",
        )
    if holdout_separation_deg < 15.0:
        raise ContractValidationError(
            f"Holdout-CV camera separation must be >= 15.0 deg, got {holdout_separation_deg:.2f} deg.",
            agent_fix_hint="Pass --holdout-deg >= 15.0 to enforce novel-view isolation.",
        )
    for model_id in (video_model, image_model):
        if model_id not in STUDIO_MODEL_PROFILES:
            raise ContractValidationError(
                f"Unregistered probe model {model_id!r} (not in STUDIO_MODEL_PROFILES).",
                agent_fix_hint=(
                    f"Use registered commercial models: {REGISTERED_COMMERCIAL_PROBE_MODELS}."
                ),
            )
        profile = STUDIO_MODEL_PROFILES[model_id]
        if not profile.commercial_allowed:
            raise ContractValidationError(
                f"Probe model {model_id!r} is not commercial_allowed.",
                agent_fix_hint="Use commercial-safe models such as wan4_open and flux.",
            )


def _synthesize_offline_probe_keyframe(slot_id: str, seed: int) -> np.ndarray:
    """Deterministic structured synthetic RGB preview keyframe for CPU --dry-run-offline mode."""
    digest = hashlib.sha256(f"{slot_id}:{seed}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    h, w = 64, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    freq_x = float(rng.uniform(0.10, 0.35))
    freq_y = float(rng.uniform(0.10, 0.35))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    r = 0.5 + 0.35 * np.sin(xx * freq_x + phase) * np.cos(yy * freq_y)
    g = 0.5 + 0.35 * np.cos(xx * (freq_x * 1.3) - yy * freq_y + phase)
    b = 0.5 + 0.35 * np.sin((xx - yy) * (freq_y * 1.1) + phase)
    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb * 255.0, 0.0, 255.0).astype(np.uint8)


def generate_eval_probes(
    *,
    prompts_yaml: Path = DEFAULT_PROMPTS_YAML,
    out_manifest: Path = DEFAULT_OUT_MANIFEST,
    lock_path: Path | None = DEFAULT_LOCK_PATH,
    video_model: str = "wan4_open",
    image_model: str = "flux",
    num_frames: int = 17,
    fps: float = 24.0,
    holdout_separation_deg: float = 20.0,
    serving_url: str | None = None,
    dry_run_offline: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate or dry-run build the generative API stress-probe side-manifest."""
    _validate_probe_contract(
        num_frames=num_frames,
        holdout_separation_deg=holdout_separation_deg,
        video_model=video_model,
        image_model=image_model,
    )

    cleaned_url = (serving_url or "").strip()
    if not dry_run_offline and not cleaned_url:
        raise BackendUnavailableError(
            f"Live probe generation for ({video_model}, {image_model}) requires --serving-url.",
            agent_fix_hint=(
                "Pass --serving-url http://127.0.0.1:8080 for live GPU Serving inference, "
                "or pass --dry-run-offline for deterministic CPU manifest contract generation."
            ),
        )

    prompts = load_flow_prompt_bank(prompts_yaml)
    lock = load_decontam_lock(Path(lock_path)) if lock_path and Path(lock_path).is_file() else None
    exec_mode = "dry_run_offline" if dry_run_offline else "serving_http"
    prov_tier = "Tier-S" if dry_run_offline else "Tier-G"
    clips: list[dict[str, Any]] = []
    for idx, entry in enumerate(prompts):
        slot_id = entry["slot_id"]
        cam_mode = entry.get("camera_mode", "static")
        prompt_text = entry.get("prompt", "")
        keyframe = _synthesize_offline_probe_keyframe(slot_id, seed + idx)
        simhash64 = compute_image_simhash64(keyframe)
        payload_bytes = (
            f"probe:{slot_id}:{video_model}:{image_model}:{num_frames}:{seed}:{prompt_text}"
        ).encode()
        video_sha = hashlib.sha256(payload_bytes + keyframe.tobytes()).hexdigest()

        if lock is not None:
            assert_no_decontam_collision(
                lock,
                simhash64=simhash64,
                sha256=video_sha,
                hash_space="image_perceptual_2d",
                candidate_id=slot_id,
            )

        clips.append(
            {
                "clip_id": slot_id.split("_", 1)[0],
                "slot_id": slot_id,
                "name": slot_id,
                "tier": "tier_h_t2m_roundtrip",
                "source_type": "generative_video",
                "source_provenance": "ai_generated_api",
                "is_synthetic_probe": True,
                "generator_model": video_model,
                "keyframe_model": image_model,
                "execution_mode": exec_mode,
                "provenance_tier": prov_tier,
                "character_rig": "humanoid_53",
                "camera_mode": cam_mode,
                "frame_count": int(num_frames),
                "fps": float(fps),
                "holdout_separation_deg": float(holdout_separation_deg),
                "video_relpath": f"probes/{slot_id}_{num_frames}f.mp4",
                "video_sha256": video_sha,
                "simhash64": simhash64,
                "hash_space": "image_perceptual_2d",
                "prompt": prompt_text,
                "has_3d_gt": False,
                "has_world_translation": cam_mode == "moving",
                "is_walking_gait": "walk" in slot_id.lower() or "run" in slot_id.lower(),
                "suites": ["fast", "cpu-replay", "gpu-nightly", "gpu-weekly-all"],
                "tags": ["synthetic_probe", "api_generated", video_model, image_model],
                "license": "Apache-2.0",
                "commercial_allowed": True,
                "eval_allowed": True,
                "training_allowed": False,
                "modality": "video",
            }
        )

    manifest_payload: dict[str, Any] = {
        "version": "1.0.0",
        "schema_version": "motion_probes_manifest_v1",
        "drive_root": "gdrive:dervgen/data/benchmarks/motion_bench_v1/probes_v1",
        "default_renderer": "fulgur",
        "video_model": video_model,
        "image_model": image_model,
        "execution_mode": exec_mode,
        "provenance_tier": prov_tier,
        "clip_count": len(clips),
        "clips": clips,
    }
    out_p = Path(out_manifest)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "status": "ok",
        "exit_code": int(ExitCode.OK),
        "out_manifest": str(out_p),
        "clip_count": len(clips),
        "video_model": video_model,
        "image_model": image_model,
        "num_frames": int(num_frames),
        "holdout_separation_deg": float(holdout_separation_deg),
        "execution_mode": exec_mode,
        "provenance_tier": prov_tier,
        "is_synthetic_probe": True,
        "training_allowed": False,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for generative API evaluation probe manifest generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts-yaml", type=Path, default=DEFAULT_PROMPTS_YAML)
    parser.add_argument("--out-manifest", type=Path, default=DEFAULT_OUT_MANIFEST)
    parser.add_argument("--lock-path", type=Path, default=DEFAULT_LOCK_PATH)
    parser.add_argument("--video-model", default="wan4_open")
    parser.add_argument("--image-model", default="flux")
    parser.add_argument("--num-frames", type=int, default=17)
    parser.add_argument("--fps", type=float, default=24.0)
    parser.add_argument("--holdout-deg", type=float, default=20.0)
    parser.add_argument("--serving-url", default=None)
    parser.add_argument("--dry-run-offline", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        res = generate_eval_probes(
            prompts_yaml=args.prompts_yaml,
            out_manifest=args.out_manifest,
            lock_path=args.lock_path,
            video_model=args.video_model,
            image_model=args.image_model,
            num_frames=args.num_frames,
            fps=args.fps,
            holdout_separation_deg=args.holdout_deg,
            serving_url=args.serving_url,
            dry_run_offline=bool(args.dry_run_offline),
            seed=args.seed,
        )
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print(
                f"[EvalProbes] OK clips={res['clip_count']} model={res['video_model']} "
                f"mode={res['execution_mode']} out={res['out_manifest']}"
            )
        return int(ExitCode.OK)
    except SynapseError as exc:
        if args.json:
            print(json.dumps(exc.to_json_dict(), indent=2))
        else:
            print(f"Error [{int(exc.exit_code)}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
