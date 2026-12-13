"""RFC 0106 (PLAN-0160 PR-160-09 / DESIGN-0106-01 & 02): 8-Engine Visual-JEV Defect Corpus Factory.

Compiles the 8-engine `Jev-3D-Defect-Corpus` (`E1-E8`) into zero-extract `.tar.zst`
WebDataset splits (`train`, `val_calib`, `test_blind`) with strict mechanical gates:
- `E1` commercial model filter via `STUDIO_MODEL_PROFILES[m].commercial_allowed is True`
  (`instantmesh`, `triposg`, `trellis`, `trellis2`), quarantining `dust3r_sam2`,
  `hunyuan3d`, and `composable_human` into `Tier-R` (`NEG-106-04`).
- `E2` 5-level degradation ladder generating C(5,2)=10 strict preference pairs.
- Single-view backface extrinsic-shape exemption (`INV-106-03`).
- `< 16px` projected defect macro visibility gating (`INV-106-04`, `E5`).
- Zero-numeric-shortcut VLM prompt guard (`NEG-106-05`, `INV-106-01`).
- `E7`/`E8` provenance (`INV-098-12`) & capture fidelity (`fidelity in {'gpu','native'}`,
  `NEG-106-06`) enforcement.
- `decontam_simhash.lock.json` (`Hamming >= 6`) + whole-group `canonical_asset_id`
  mutual exclusion across `train`, `val_calib`, and `test_blind` (`NEG-106-03`).
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import tarfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from synapse.errors import ContractValidationError
from synapse.inspect.jev_critic import PROBE_REGISTRY
from synapse.models.profiles import STUDIO_MODEL_PROFILES
from synapse.models.spdx import (
    assert_anti_distillation_policy,
    assert_asset_sidecar_training_allowed,
    assert_sidecar_training_allowed,
)
from synapse.training.quad_corpus_ingestor import (
    DEFAULT_SHARD_TARGET_BYTES,
    MAX_SHARD_BYTES,
    MIN_SHARD_BYTES,
    _add_tar_bytes,
    _compress_tar_bytes_zstd,
    is_commercial_spdx,
    load_decontam_lock,
)
from synapse.training.ui_causal_distillation import (
    HIGH_FIDELITY_CAPTURE_MODES,
    UiCausalGroupRecord,
    is_high_fidelity_visual_eligible,
)

__all__ = [
    "COMMERCIAL_RECON_MODEL_IDS",
    "ENGINE_TARGET_RATIOS",
    "EXTRINSIC_SHAPE_PROBES",
    "MACRO_MIN_PROJECTED_PX",
    "EngineId",
    "JevCorpusCompileConfig",
    "JevCorpusCompileResult",
    "JevDefectSample",
    "JevPreferencePair",
    "SplitName",
    "apply_macro_visibility_gate",
    "apply_single_view_backface_mask",
    "assert_zero_numeric_shortcut_prompt",
    "compile_jev_defect_corpus",
    "generate_ladder_preference_pairs",
    "is_commercial_recon_model",
    "sample_from_ui_causal_group",
]

EngineId = Literal["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]
SplitName = Literal["train", "val_calib", "test_blind"]

ENGINE_TARGET_RATIOS: dict[EngineId, float] = {
    "E1": 0.25,
    "E2": 0.15,
    "E3": 0.15,
    "E4": 0.12,
    "E5": 0.08,
    "E6": 0.05,
    "E7": 0.10,
    "E8": 0.10,
}

# Only 3D reconstruction models with commercial_allowed=True enter Tier-C Engine E1.
_NON_RECON_STUDIO_SERVICES: frozenset[str] = frozenset(
    {"flux", "unirig", "mv_adapter_iclight", "wan4_open", "vdm_upscaler_8k"}
)
COMMERCIAL_RECON_MODEL_IDS: frozenset[str] = frozenset(
    model_id
    for model_id, profile in STUDIO_MODEL_PROFILES.items()
    if profile.commercial_allowed and model_id not in _NON_RECON_STUDIO_SERVICES
)

# Extrinsic shape probes exempted on single-view unobserved backfaces (INV-106-03).
EXTRINSIC_SHAPE_PROBES: frozenset[str] = frozenset({"anatomical_distortion"})
MACRO_MIN_PROJECTED_PX: float = 16.0

_NUMERIC_SHORTCUT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:chamfer|hd95|hausdorff|quad_score|scaled_jacobian|warpage_deg)\b", re.I),
    re.compile(r"\b(?:silhouette_iou|simhash|l2_error|dual_diagonal_diff)\b", re.I),
    re.compile(r"\b(?:oracle_y|gt_severity|ground_truth_score)\s*[:=]\s*[0-9]", re.I),
)

_VALID_PROBE_NAMES: frozenset[str] = frozenset(PROBE_REGISTRY)


def is_commercial_recon_model(model_id: str) -> bool:
    """Return True iff `model_id` is a Tier-C commercial 3D reconstruction model (NEG-106-04)."""
    profile = STUDIO_MODEL_PROFILES.get(model_id)
    if profile is None:
        return False
    return bool(profile.commercial_allowed) and model_id not in _NON_RECON_STUDIO_SERVICES


def assert_zero_numeric_shortcut_prompt(prompt_text: str) -> None:
    """Reject any VLM training prompt leaking 3D oracle numeric metrics (NEG-106-05)."""
    for pattern in _NUMERIC_SHORTCUT_PATTERNS:
        if pattern.search(prompt_text):
            raise ContractValidationError(
                f"NEG-106-05 violation: VLM prompt leaks 3D oracle numeric metric "
                f"(matched {pattern.pattern!r})",
                agent_fix_hint=(
                    "Keep 3D oracle metrics strictly in backend supervision targets; VLM prompts "
                    "must be purely visual."
                ),
            )


def apply_single_view_backface_mask(
    probe_severities: dict[str, float],
    *,
    is_single_view: bool,
    is_backface_region: bool,
) -> dict[str, float]:
    """Exempt extrinsic shape probes on unobserved single-view backfaces (INV-106-03)."""
    masked = dict(probe_severities)
    if is_single_view and is_backface_region:
        for probe in EXTRINSIC_SHAPE_PROBES:
            if probe in masked:
                masked[probe] = 0.0
    return masked


class JevDefectSample(BaseModel):
    """Single multi-view Visual-JEV training/calibration/blind-test record."""

    sample_id: str
    canonical_asset_id: str
    engine: EngineId
    spdx_license: str
    geometry_simhash64: str
    prompt_text: str
    probe_severities: dict[str, float] = Field(default_factory=dict)
    view_scope: Literal["global", "macro_roi"] = "global"
    view_payloads: dict[str, bytes] = Field(default_factory=dict)
    source_recon_model_id: str | None = None
    capture_fidelity: Literal["gpu", "native", "preview", "placeholder"] = "gpu"
    provenance: str = "oracle_3d"
    purpose: str = "defect_supervision"
    is_single_view: bool = False
    is_backface_region: bool = False
    projected_defect_px: float | None = None
    ladder_level: int | None = None
    hdri_preset: str | None = None
    is_counterfactual_negative: bool = False
    asset_path: str | None = None
    view_paths: dict[str, str] = Field(default_factory=dict)
    sidecar_meta: dict[str, Any] | None = None


class JevPreferencePair(BaseModel):
    """Pairwise severity ranking pair `(worse, better)` generated from Engine E2 ladders."""

    canonical_asset_id: str
    worse_sample_id: str
    better_sample_id: str
    worse_level: int
    better_level: int
    severity_margin: float = Field(..., gt=0.0)


def apply_macro_visibility_gate(sample: JevDefectSample) -> JevDefectSample:
    """Enforce INV-106-04: defects projecting <16px must NOT carry positive global-view labels."""
    if (
        sample.view_scope == "global"
        and sample.projected_defect_px is not None
        and sample.projected_defect_px < MACRO_MIN_PROJECTED_PX
    ):
        zeroed = {k: 0.0 for k in sample.probe_severities}
        return sample.model_copy(update={"probe_severities": zeroed})
    return sample


def generate_ladder_preference_pairs(
    ladder_samples: Sequence[JevDefectSample],
) -> list[JevPreferencePair]:
    """Emit all C(N,2) strict ordering pairs `(worse, better)` per asset for Engine E2 ladders."""
    by_asset: dict[str, list[JevDefectSample]] = {}
    for s in ladder_samples:
        if s.engine == "E2" and s.ladder_level is not None:
            by_asset.setdefault(s.canonical_asset_id, []).append(s)

    pairs: list[JevPreferencePair] = []
    for asset_id, group in sorted(by_asset.items()):
        ordered = sorted(group, key=lambda x: x.ladder_level or 0)
        for i in range(len(ordered)):
            for j in range(i + 1, len(ordered)):
                better = ordered[i]
                worse = ordered[j]
                b_lvl = better.ladder_level or 0
                w_lvl = worse.ladder_level or 0
                if w_lvl <= b_lvl:
                    continue
                b_sev = max(better.probe_severities.values(), default=0.0)
                w_sev = max(worse.probe_severities.values(), default=0.0)
                margin = max(w_sev - b_sev, 0.05 * (w_lvl - b_lvl))
                pairs.append(
                    JevPreferencePair(
                        canonical_asset_id=asset_id,
                        worse_sample_id=worse.sample_id,
                        better_sample_id=better.sample_id,
                        worse_level=w_lvl,
                        better_level=b_lvl,
                        severity_margin=round(margin, 6),
                    )
                )
    return pairs


def sample_from_ui_causal_group(
    group: UiCausalGroupRecord,
    *,
    canonical_asset_id: str,
    spdx_license: str,
    geometry_simhash64: str,
    probe_severities: dict[str, float],
    view_payloads: dict[str, bytes],
    asset_path: Path | str | None = None,
    view_paths: dict[str, str] | None = None,
    sidecar_meta: dict[str, Any] | None = None,
) -> JevDefectSample:
    """Convert a Schema v3.0 `UiCausalGroupRecord` into an Engine E8 `JevDefectSample`."""
    ctx = f"sample_from_ui_causal_group({group.group_id})"
    if sidecar_meta is not None:
        assert_sidecar_training_allowed(sidecar_meta, context=ctx)
    if asset_path is not None:
        assert_asset_sidecar_training_allowed(asset_path, context=ctx)
    for v_path in (view_paths or {}).values():
        assert_asset_sidecar_training_allowed(v_path, context=ctx)
    if not is_high_fidelity_visual_eligible(group):
        fidelity = group.capture_fidelity or "missing"
        prov = group.causal_rationale.provenance if group.causal_rationale else "missing"
        raise ContractValidationError(
            f"Engine E8 rejected UiCausalGroupRecord '{group.group_id}': "
            f"capture_fidelity={fidelity!r}, provenance={prov!r} (NEG-106-06 / INV-098-12)",
            agent_fix_hint=(
                "Require capture_fidelity in {'gpu','native'} and verified causal rationale."
            ),
        )
    assert group.causal_rationale is not None
    fidelity_lit: Literal["gpu", "native"] = (
        "native" if group.capture_fidelity == "native" else "gpu"
    )
    return JevDefectSample(
        sample_id=f"e8_{group.group_id}",
        canonical_asset_id=canonical_asset_id,
        engine="E8",
        spdx_license=spdx_license,
        geometry_simhash64=geometry_simhash64,
        prompt_text="Inspect the rendered 3D viewport frame for geometry, topology, or UV defects.",
        probe_severities=dict(probe_severities),
        view_payloads=dict(view_payloads),
        capture_fidelity=fidelity_lit,
        provenance=group.causal_rationale.provenance,
        purpose=group.causal_rationale.purpose,
        asset_path=str(asset_path) if asset_path is not None else None,
        view_paths=dict(view_paths) if view_paths else {},
        sidecar_meta=dict(sidecar_meta) if sidecar_meta is not None else None,
    )


@dataclass(frozen=True)
class JevCorpusCompileConfig:
    """Configuration for compiling 8-engine `Jev-3D-Defect-Corpus` `.tar.zst` splits."""

    output_dir: Path
    decontam_lock_path: Path
    target_tier: Literal["Tier-C", "Tier-R"] = "Tier-C"
    split_ratios: tuple[float, float, float] = (0.70, 0.15, 0.15)
    target_shard_bytes: int = DEFAULT_SHARD_TARGET_BYTES
    allow_small_test_shards: bool = False


@dataclass(frozen=True)
class JevCorpusCompileResult:
    """Summary emitted by `compile_jev_defect_corpus`."""

    split_counts: dict[SplitName, int]
    split_asset_ids: dict[SplitName, frozenset[str]]
    shard_paths: dict[SplitName, tuple[Path, ...]]
    preference_pairs: tuple[JevPreferencePair, ...]
    quarantined_tier_r_count: int
    rejected_fidelity_count: int
    rejected_provenance_count: int
    quarantined_decontam_count: int
    manifest_path: Path
    sha256sums_path: Path


def _write_split_shards(
    *,
    split_key: SplitName,
    split_samples: Sequence[JevDefectSample],
    output_dir: Path,
    target_shard_bytes: int,
) -> tuple[tuple[Path, ...], list[dict[str, Any]], list[str]]:
    sp_dir = output_dir / split_key
    sp_dir.mkdir(parents=True, exist_ok=True)
    sp_shards: list[Path] = []
    sp_meta: list[dict[str, Any]] = []
    sha_lines: list[str] = []
    cur_members: list[tuple[str, bytes]] = []
    cur_ids: list[str] = []
    cur_bytes = 0

    def _flush() -> None:
        nonlocal cur_members, cur_ids, cur_bytes
        if not cur_ids:
            return
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:") as tf:
            for m_name, m_bytes in cur_members:
                _add_tar_bytes(tf, m_name, m_bytes)
        idx = len(sp_shards)
        s_path = sp_dir / f"{split_key}_{idx:05d}.tar.zst"
        _compress_tar_bytes_zstd(buf.getvalue(), s_path)
        s_sha = hashlib.sha256(s_path.read_bytes()).hexdigest()
        sp_shards.append(s_path)
        sp_meta.append(
            {
                "shard_rel_path": f"{split_key}/{s_path.name}",
                "sha256": s_sha,
                "bytes": s_path.stat().st_size,
                "sample_count": len(cur_ids),
            }
        )
        sha_lines.append(f"{s_sha}  {split_key}/{s_path.name}")
        cur_members = []
        cur_ids = []
        cur_bytes = 0

    for sample in split_samples:
        meta_dict = sample.model_dump(exclude={"view_payloads"})
        meta_dict["view_keys"] = sorted(sample.view_payloads.keys())
        meta_bytes = json.dumps(meta_dict, sort_keys=True, indent=2).encode("utf-8")
        sample_size = len(meta_bytes) + sum(len(v) for v in sample.view_payloads.values())
        if cur_ids and (cur_bytes + sample_size) > target_shard_bytes:
            _flush()
        for v_key, v_bytes in sorted(sample.view_payloads.items()):
            cur_members.append((f"{sample.sample_id}.{v_key}.png", v_bytes))
        cur_members.append((f"{sample.sample_id}.json", meta_bytes))
        cur_ids.append(sample.sample_id)
        cur_bytes += sample_size

    _flush()
    return tuple(sp_shards), sp_meta, sha_lines


def _assign_asset_split(
    canonical_asset_id: str,
    ratios: tuple[float, float, float],
) -> SplitName:
    """Deterministically map `canonical_asset_id` to exactly one split (zero cross-split leak)."""
    digest = hashlib.sha256(canonical_asset_id.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") / float(1 << 64)
    train_r, val_r, _test_r = ratios
    if bucket < train_r:
        return "train"
    if bucket < train_r + val_r:
        return "val_calib"
    return "test_blind"


def compile_jev_defect_corpus(
    samples: Sequence[JevDefectSample],
    config: JevCorpusCompileConfig,
) -> JevCorpusCompileResult:
    """Compile E1-E8 samples into decontaminated, commercially gated `.tar.zst` splits."""
    if not config.allow_small_test_shards and not (
        MIN_SHARD_BYTES <= config.target_shard_bytes <= MAX_SHARD_BYTES
    ):
        raise ContractValidationError(
            f"target_shard_bytes={config.target_shard_bytes} outside [64 MiB, 256 MiB]"
        )

    lock = load_decontam_lock(config.decontam_lock_path)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    quarantined_tier_r: list[dict[str, Any]] = []
    rejected_fidelity: list[dict[str, Any]] = []
    rejected_provenance: list[dict[str, Any]] = []
    quarantined_decontam: list[dict[str, Any]] = []

    # Step 1: Prompt zero-numeric-shortcut check (NEG-106-05) & probe-name check.
    for s in samples:
        assert_zero_numeric_shortcut_prompt(s.prompt_text)
        unknown_probes = [p for p in s.probe_severities if p not in _VALID_PROBE_NAMES]
        if unknown_probes:
            raise ContractValidationError(
                f"Unknown Visual-JEV probe(s) in sample '{s.sample_id}': {unknown_probes}"
            )

    # Step 2: Whole-group canonical_asset_id decontamination scan (NEG-106-03).
    quarantined_assets: dict[str, dict[str, Any]] = {}
    for s in samples:
        hit = lock.find_collision(geometry_simhash64=s.geometry_simhash64)
        if hit is not None:
            entry, reason = hit
            quarantined_assets[s.canonical_asset_id] = {
                "canonical_asset_id": s.canonical_asset_id,
                "trigger_sample_id": s.sample_id,
                "matched_benchmark": entry.benchmark,
                "matched_task_id": entry.task_id,
                "reason": reason,
            }

    # Step 3: Apply Engine E1-E8 mechanical gates and INV-106-03 / INV-106-04 transforms.
    accepted: list[JevDefectSample] = []
    for raw_sample in samples:
        ctx = f"compile_jev_defect_corpus({raw_sample.sample_id})"
        if raw_sample.sidecar_meta is not None:
            assert_sidecar_training_allowed(raw_sample.sidecar_meta, context=ctx)
        if raw_sample.asset_path is not None:
            assert_asset_sidecar_training_allowed(raw_sample.asset_path, context=ctx)
        for view_path in raw_sample.view_paths.values():
            assert_asset_sidecar_training_allowed(view_path, context=ctx)
        assert_anti_distillation_policy(
            license_spdx=raw_sample.spdx_license,
            source_model_id=raw_sample.source_recon_model_id or raw_sample.provenance,
            sidecar_meta=raw_sample.sidecar_meta,
            asset_path=raw_sample.asset_path,
            context=ctx,
        )
        if raw_sample.source_recon_model_id and raw_sample.provenance:
            assert_anti_distillation_policy(
                source_model_id=raw_sample.provenance,
                context=ctx,
            )
        # Decontamination quarantine (NEG-106-03).
        if raw_sample.canonical_asset_id in quarantined_assets:
            rec = dict(quarantined_assets[raw_sample.canonical_asset_id])
            rec["sample_id"] = raw_sample.sample_id
            quarantined_decontam.append(rec)
            continue

        # Tier-C SPDX & Engine E1 commercial_allowed gate (NEG-106-04).
        if config.target_tier == "Tier-C":
            if not is_commercial_spdx(raw_sample.spdx_license):
                quarantined_tier_r.append(
                    {
                        "sample_id": raw_sample.sample_id,
                        "engine": raw_sample.engine,
                        "reason": f"NEG-106-04:non_commercial_spdx:{raw_sample.spdx_license}",
                    }
                )
                continue
            if raw_sample.engine == "E1":
                model_id = raw_sample.source_recon_model_id or ""
                if not is_commercial_recon_model(model_id):
                    quarantined_tier_r.append(
                        {
                            "sample_id": raw_sample.sample_id,
                            "engine": "E1",
                            "source_recon_model_id": model_id,
                            "reason": f"NEG-106-04:non_commercial_recon_model:{model_id}",
                        }
                    )
                    continue

        # Engine E7/E8 provenance gate (INV-098-12).
        if raw_sample.engine in {"E7", "E8"} and (
            raw_sample.provenance == "vlm_backtranslated_unverified"
            or not raw_sample.purpose.strip()
        ):
            rejected_provenance.append(
                {
                    "sample_id": raw_sample.sample_id,
                    "engine": raw_sample.engine,
                    "provenance": raw_sample.provenance,
                    "reason": "INV-098-12:unverified_or_empty_rationale",
                }
            )
            continue

        # Engine E8 capture fidelity gate (NEG-106-06 / INV-106-08).
        if (
            raw_sample.engine == "E8"
            and raw_sample.capture_fidelity not in HIGH_FIDELITY_CAPTURE_MODES
        ):
            rejected_fidelity.append(
                {
                    "sample_id": raw_sample.sample_id,
                    "engine": "E8",
                    "capture_fidelity": raw_sample.capture_fidelity,
                    "reason": "NEG-106-06:insufficient_capture_fidelity",
                }
            )
            continue

        # Engine E4 counterfactual HDRI negatives MUST have zero defect severities.
        severities = dict(raw_sample.probe_severities)
        if raw_sample.engine == "E4" or raw_sample.is_counterfactual_negative:
            severities = {k: 0.0 for k in severities}

        # INV-106-03 single-view backface masking.
        severities = apply_single_view_backface_mask(
            severities,
            is_single_view=raw_sample.is_single_view,
            is_backface_region=raw_sample.is_backface_region,
        )
        processed = raw_sample.model_copy(update={"probe_severities": severities})
        # INV-106-04 < 16px macro visibility gate.
        processed = apply_macro_visibility_gate(processed)
        accepted.append(processed)

    # Step 4: Deterministic canonical_asset_id grouping into train / val_calib / test_blind.
    splits: dict[SplitName, list[JevDefectSample]] = {
        "train": [],
        "val_calib": [],
        "test_blind": [],
    }
    split_assets: dict[SplitName, set[str]] = {
        "train": set(),
        "val_calib": set(),
        "test_blind": set(),
    }
    for s in accepted:
        sp = _assign_asset_split(s.canonical_asset_id, config.split_ratios)
        splits[sp].append(s)
        split_assets[sp].add(s.canonical_asset_id)

    # Step 5: Emit E2 ladder pairwise preferences and write `.tar.zst` shards per split.
    pref_pairs = generate_ladder_preference_pairs(accepted)
    shard_paths_out: dict[SplitName, tuple[Path, ...]] = {}
    manifest_splits: dict[str, list[dict[str, Any]]] = {}
    sha_lines: list[str] = []

    for sp_name in ("train", "val_calib", "test_blind"):
        split_key: SplitName = sp_name
        sp_shards, sp_meta, sp_shas = _write_split_shards(
            split_key=split_key,
            split_samples=splits[split_key],
            output_dir=config.output_dir,
            target_shard_bytes=config.target_shard_bytes,
        )
        shard_paths_out[split_key] = sp_shards
        manifest_splits[split_key] = sp_meta
        sha_lines.extend(sp_shas)

    (config.output_dir / "quarantine_audit.json").write_text(
        json.dumps(
            {
                "tier_r_quarantined": quarantined_tier_r,
                "rejected_fidelity": rejected_fidelity,
                "rejected_provenance": rejected_provenance,
                "quarantined_decontam": quarantined_decontam,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    manifest = {
        "schema_version": "jev_defect_corpus_manifest_v1",
        "target_tier": config.target_tier,
        "engine_target_ratios": ENGINE_TARGET_RATIOS,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "preference_pair_count": len(pref_pairs),
        "quarantined_tier_r_count": len(quarantined_tier_r),
        "rejected_fidelity_count": len(rejected_fidelity),
        "rejected_provenance_count": len(rejected_provenance),
        "quarantined_decontam_count": len(quarantined_decontam),
        "splits": manifest_splits,
    }
    manifest_path = config.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    sha_lines.append(f"{hashlib.sha256(manifest_path.read_bytes()).hexdigest()}  manifest.json")
    sha256sums_path = config.output_dir / "SHA256SUMS"
    sha256sums_path.write_text("\n".join(sha_lines) + "\n", encoding="utf-8")

    return JevCorpusCompileResult(
        split_counts={k: len(v) for k, v in splits.items()},
        split_asset_ids={k: frozenset(v) for k, v in split_assets.items()},
        shard_paths=shard_paths_out,
        preference_pairs=tuple(pref_pairs),
        quarantined_tier_r_count=len(quarantined_tier_r),
        rejected_fidelity_count=len(rejected_fidelity),
        rejected_provenance_count=len(rejected_provenance),
        quarantined_decontam_count=len(quarantined_decontam),
        manifest_path=manifest_path,
        sha256sums_path=sha256sums_path,
    )
