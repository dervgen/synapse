"""RFC 0098 v1.1 (PR-135-19 / DESIGN-0098-05) — UI Causal Distillation Pipeline.

Implements:
- Offline VLM causal back-translation (always emits `vlm_backtranslated_unverified`)
- Human audit promotion gate (`vlm_backtranslated_unverified` -> `vlm_backtranslated_verified`, INV-098-12)
- Four-stream JSONL packager (`golden_sft.jsonl`, `dpo_pairs.jsonl`, `prm_steps.jsonl`,
  `visual_critic.jsonl`) with host-path/secret scrubbing and SHA-256 manifest targeting
  `/dervgen/data/3d/ui-distillation/`
- Strict NEG-098-10 gate rejecting empty `purpose` and unverified VLM candidates into
  `rejected_missing_rationale`
- Colab GPU compute (`/content/`) vs Drive storage (`/dervgen/data/3d/ui-distillation/`) plan builder
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synapse.training._license_guard import assert_commercial_training_license

SCHEMA_VERSION_V3 = "3.0"
DRIVE_UI_DISTILLATION_ROOT = "/dervgen/data/3d/ui-distillation"
COLAB_EPHEMERAL_WORKDIR = "/content/work/ui_distillation"
COLAB_RCLONE_TEMP_CONF = "/content/.rclone_drive.conf"

ALLOWED_CAUSAL_TRIGGERS: frozenset[str] = frozenset(
    {
        "initial_creation",
        "visual_defect_fix",
        "proportion_refinement",
        "topology_optimization",
        "assembly_alignment",
        "lookdev_tuning",
        "undo_correction",
        "diagnostic_capture",
        "user_request",
    }
)

ALLOWED_PROVENANCES: frozenset[str] = frozenset(
    {
        "user_explicit",
        "quick_chip",
        "undo_prompt",
        "args_explicit",
        "demo_script",
        "auto_inferred",
        "vlm_backtranslated_unverified",
        "vlm_backtranslated_verified",
    }
)

_SANITIZE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bsk-(?:ant-|proj-|live-|test-)?[A-Za-z0-9\-_]{16,}\b"),
    re.compile(r"\b(?:github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,})\b"),
    re.compile(r"\b[Bb]earer\s+[A-Za-z0-9\-_.~+/]+=*\b"),
    re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    re.compile(r"/(?:Users|Volumes|home|var|tmp|etc|opt|private)/[^\s,;'\"\)\]\}>]+"),
    re.compile(
        r"[A-Z]:\\(?:Users|Documents|AppData|Program Files)[^\s,;'\"\)\]\}>]*", re.IGNORECASE
    ),
)


def sanitize_distillation_text(text: str) -> str:
    """Scrubs host paths, emails, and credentials from free-text training fields."""
    out = text
    for pattern in _SANITIZE_PATTERNS:
        out = pattern.sub("[REDACTED]", out)
    return out


def _deep_sanitize(value: Any) -> Any:
    if isinstance(value, str):
        return sanitize_distillation_text(value)
    if isinstance(value, list):
        return [_deep_sanitize(v) for v in value]
    if isinstance(value, dict):
        return {k: _deep_sanitize(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class CausalRationaleRecord:
    causal_trigger: str
    purpose: str
    provenance: str
    confidence: float
    observed_evidence: Mapping[str, Any] | None = None
    expected_outcome: str | None = None

    def is_golden_sft_eligible(self) -> bool:
        if self.causal_trigger not in ALLOWED_CAUSAL_TRIGGERS:
            return False
        if self.provenance not in ALLOWED_PROVENANCES:
            return False
        if not self.purpose or not self.purpose.strip():
            return False
        return self.provenance != "vlm_backtranslated_unverified"


@dataclass(frozen=True)
class UiCausalGroupRecord:
    group_id: str
    schema_version: str
    mcp_calls: tuple[Mapping[str, Any], ...]
    causal_rationale: CausalRationaleRecord | None = None
    perceptual_actions: tuple[Mapping[str, Any], ...] = ()
    rejected_undo_calls: tuple[Mapping[str, Any], ...] = ()
    step_annotations: tuple[Mapping[str, Any], ...] = ()
    prompt: str | None = None
    pre_action_screenshot_ref: str | None = None
    post_action_screenshot_ref: str | None = None
    capture_fidelity: str | None = None
    license_spdx: str | None = None
    source_model_id: str | None = None


HIGH_FIDELITY_CAPTURE_MODES: frozenset[str] = frozenset({"gpu", "native"})


def is_high_fidelity_visual_eligible(group: UiCausalGroupRecord) -> bool:
    """Enforce INV-098-12 + INV-106-08 (NEG-106-06) for Engine E8 visual distillation."""
    rationale = group.causal_rationale
    if rationale is None or not rationale.is_golden_sft_eligible():
        return False
    return group.capture_fidelity in HIGH_FIDELITY_CAPTURE_MODES


@dataclass(frozen=True)
class HumanAuditDecision:
    group_id: str
    reviewer_id: str
    approved: bool
    edited_purpose: str | None = None
    edited_trigger: str | None = None


class VlmCausalBacktranslator:
    """Offline VLM back-translator enforcing INV-098-12 unverified labeling."""

    def __init__(
        self,
        infer_fn: Callable[[UiCausalGroupRecord], tuple[str, str, float]],
    ) -> None:
        self._infer_fn = infer_fn

    def backtranslate_unlabeled(
        self,
        groups: Sequence[UiCausalGroupRecord],
    ) -> list[UiCausalGroupRecord]:
        results: list[UiCausalGroupRecord] = []
        for group in groups:
            if group.causal_rationale is not None and group.causal_rationale.purpose.strip():
                results.append(group)
                continue
            trigger, purpose, confidence = self._infer_fn(group)
            safe_trigger = trigger if trigger in ALLOWED_CAUSAL_TRIGGERS else "user_request"
            rationale = CausalRationaleRecord(
                causal_trigger=safe_trigger,
                purpose=sanitize_distillation_text(purpose.strip()),
                # INV-098-12: VLM output MUST ALWAYS enter as unverified until human review
                provenance="vlm_backtranslated_unverified",
                confidence=max(0.0, min(1.0, float(confidence))),
                observed_evidence=(
                    {"preActionScreenshotRef": group.pre_action_screenshot_ref}
                    if group.pre_action_screenshot_ref
                    else None
                ),
            )
            results.append(
                UiCausalGroupRecord(
                    group_id=group.group_id,
                    schema_version=SCHEMA_VERSION_V3,
                    mcp_calls=group.mcp_calls,
                    causal_rationale=rationale,
                    perceptual_actions=group.perceptual_actions,
                    rejected_undo_calls=group.rejected_undo_calls,
                    step_annotations=group.step_annotations,
                    prompt=group.prompt,
                    pre_action_screenshot_ref=group.pre_action_screenshot_ref,
                    post_action_screenshot_ref=group.post_action_screenshot_ref,
                    capture_fidelity=group.capture_fidelity,
                    license_spdx=group.license_spdx,
                    source_model_id=group.source_model_id,
                )
            )
        return results


def apply_human_audit_promotions(
    groups: Sequence[UiCausalGroupRecord],
    decisions: Sequence[HumanAuditDecision],
) -> tuple[list[UiCausalGroupRecord], int]:
    """Promotes audited `vlm_backtranslated_unverified` entries to `vlm_backtranslated_verified`."""
    decision_map = {d.group_id: d for d in decisions}
    updated: list[UiCausalGroupRecord] = []
    promoted_count = 0

    for group in groups:
        decision = decision_map.get(group.group_id)
        rationale = group.causal_rationale
        if (
            decision is not None
            and decision.approved
            and rationale is not None
            and rationale.provenance == "vlm_backtranslated_unverified"
        ):
            new_purpose = (
                decision.edited_purpose.strip()
                if decision.edited_purpose and decision.edited_purpose.strip()
                else rationale.purpose
            )
            new_trigger = (
                decision.edited_trigger
                if decision.edited_trigger in ALLOWED_CAUSAL_TRIGGERS
                else rationale.causal_trigger
            )
            promoted_rationale = CausalRationaleRecord(
                causal_trigger=new_trigger,
                purpose=sanitize_distillation_text(new_purpose),
                provenance="vlm_backtranslated_verified",
                confidence=rationale.confidence,
                observed_evidence=rationale.observed_evidence,
                expected_outcome=rationale.expected_outcome,
            )
            updated.append(
                UiCausalGroupRecord(
                    group_id=group.group_id,
                    schema_version=SCHEMA_VERSION_V3,
                    mcp_calls=group.mcp_calls,
                    causal_rationale=promoted_rationale,
                    perceptual_actions=group.perceptual_actions,
                    rejected_undo_calls=group.rejected_undo_calls,
                    step_annotations=group.step_annotations,
                    prompt=group.prompt,
                    pre_action_screenshot_ref=group.pre_action_screenshot_ref,
                    post_action_screenshot_ref=group.post_action_screenshot_ref,
                    capture_fidelity=group.capture_fidelity,
                    license_spdx=group.license_spdx,
                    source_model_id=group.source_model_id,
                )
            )
            promoted_count += 1
        else:
            updated.append(group)

    return updated, promoted_count


@dataclass
class UiDistillationPackageStats:
    total_groups: int = 0
    golden_sft_count: int = 0
    dpo_pair_count: int = 0
    prm_step_count: int = 0
    visual_critic_count: int = 0
    rejected_missing_rationale: int = 0
    rejected_unverified_vlm: int = 0
    file_sha256: dict[str, str] = field(default_factory=dict)


class UiDistillationPackager:
    """Builds sanitized 4-stream JSONL distillation datasets + SHA-256 manifest."""

    def __init__(
        self,
        *,
        commercial_only: bool = True,
        require_license_metadata: bool = False,
    ) -> None:
        self._commercial_only = bool(commercial_only)
        self._require_license_metadata = bool(require_license_metadata)

    def package_to_dir(
        self,
        groups: Sequence[UiCausalGroupRecord],
        output_dir: Path,
        *,
        commercial_only: bool | None = None,
    ) -> UiDistillationPackageStats:
        effective_commercial = (
            self._commercial_only if commercial_only is None else bool(commercial_only)
        )
        for group in groups:
            assert_commercial_training_license(
                license_spdx=group.license_spdx,
                source_model_id=group.source_model_id,
                commercial_only=effective_commercial,
                require_license_metadata=self._require_license_metadata,
                context=f"UiDistillationPackager({group.group_id})",
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        stats = UiDistillationPackageStats(total_groups=len(groups))

        sft_lines: list[str] = []
        dpo_lines: list[str] = []
        prm_lines: list[str] = []
        critic_lines: list[str] = []

        for group in groups:
            rationale = group.causal_rationale
            if rationale is None or not rationale.is_golden_sft_eligible():
                stats.rejected_missing_rationale += 1
                if (
                    rationale is not None
                    and rationale.provenance == "vlm_backtranslated_unverified"
                ):
                    stats.rejected_unverified_vlm += 1
                continue

            safe_purpose = sanitize_distillation_text(rationale.purpose.strip())
            safe_evidence = (
                _deep_sanitize(dict(rationale.observed_evidence))
                if rationale.observed_evidence
                else None
            )
            safe_calls = _deep_sanitize([dict(c) for c in group.mcp_calls])
            safe_perceptual = _deep_sanitize([dict(p) for p in group.perceptual_actions])

            evidence_txt = (
                f" Evidence: {json.dumps(safe_evidence, sort_keys=True)}." if safe_evidence else ""
            )
            sft_row = {
                "schema_version": SCHEMA_VERSION_V3,
                "group_id": group.group_id,
                "path_sanitized": True,
                "thought": f"<think>[{rationale.causal_trigger}] {safe_purpose}{evidence_txt}</think>",
                "causal_trigger": rationale.causal_trigger,
                "provenance": rationale.provenance,
                "mcp_calls": safe_calls,
            }
            sft_lines.append(json.dumps(sft_row, ensure_ascii=False))
            stats.golden_sft_count += 1

            if rationale.causal_trigger == "undo_correction" and group.rejected_undo_calls:
                dpo_row = {
                    "schema_version": SCHEMA_VERSION_V3,
                    "group_id": group.group_id,
                    "path_sanitized": True,
                    "prompt": sanitize_distillation_text(group.prompt or safe_purpose),
                    "chosen": safe_calls,
                    "rejected": _deep_sanitize([dict(c) for c in group.rejected_undo_calls]),
                }
                dpo_lines.append(json.dumps(dpo_row, ensure_ascii=False))
                stats.dpo_pair_count += 1

            for ann in group.step_annotations:
                label = ann.get("correctness")
                reward = 1 if label == "+" else (-1 if label == "-" else 0)
                prm_row = {
                    "schema_version": SCHEMA_VERSION_V3,
                    "group_id": group.group_id,
                    "step_id": str(ann.get("stepId") or ann.get("commandId") or "unknown"),
                    "step_reward": reward,
                    "path_sanitized": True,
                }
                prm_lines.append(json.dumps(prm_row, ensure_ascii=False))
                stats.prm_step_count += 1

            if safe_perceptual or group.pre_action_screenshot_ref:
                critic_row = {
                    "schema_version": SCHEMA_VERSION_V3,
                    "group_id": group.group_id,
                    "path_sanitized": True,
                    "pre_action_screenshot_ref": (
                        sanitize_distillation_text(group.pre_action_screenshot_ref)
                        if group.pre_action_screenshot_ref
                        else None
                    ),
                    "perceptual_actions": safe_perceptual,
                    "diagnosis": safe_purpose,
                }
                critic_lines.append(json.dumps(critic_row, ensure_ascii=False))
                stats.visual_critic_count += 1

        files = {
            "golden_sft.jsonl": "\n".join(sft_lines) + ("\n" if sft_lines else ""),
            "dpo_pairs.jsonl": "\n".join(dpo_lines) + ("\n" if dpo_lines else ""),
            "prm_steps.jsonl": "\n".join(prm_lines) + ("\n" if prm_lines else ""),
            "visual_critic.jsonl": "\n".join(critic_lines) + ("\n" if critic_lines else ""),
        }
        for filename, content in files.items():
            file_path = output_dir / filename
            file_path.write_text(content, encoding="utf-8")
            stats.file_sha256[filename] = hashlib.sha256(content.encode("utf-8")).hexdigest()

        manifest = {
            "schema_version": SCHEMA_VERSION_V3,
            "drive_target_root": DRIVE_UI_DISTILLATION_ROOT,
            "counts": {
                "total_groups": stats.total_groups,
                "golden_sft": stats.golden_sft_count,
                "dpo_pairs": stats.dpo_pair_count,
                "prm_steps": stats.prm_step_count,
                "visual_critic": stats.visual_critic_count,
                "rejected_missing_rationale": stats.rejected_missing_rationale,
                "rejected_unverified_vlm": stats.rejected_unverified_vlm,
            },
            "files_sha256": stats.file_sha256,
        }
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return stats


def build_colab_distillation_plan(
    run_id: str,
    tracks: Sequence[str] = ("cot-sft", "dpo", "prm", "critic"),
) -> dict[str, Any]:
    """Constructs a Colab GPU training plan enforcing compute/storage separation."""
    return {
        "schema_version": SCHEMA_VERSION_V3,
        "run_id": run_id,
        "compute_workdir": f"{COLAB_EPHEMERAL_WORKDIR}/{run_id}",
        "drive_dataset_root": DRIVE_UI_DISTILLATION_ROOT,
        "drive_checkpoint_dir": f"{DRIVE_UI_DISTILLATION_ROOT}/checkpoints/{run_id}",
        "rclone_ephemeral_conf": COLAB_RCLONE_TEMP_CONF,
        "cleanup_rclone_conf_immediately": True,
        "tracks": list(tracks),
    }
