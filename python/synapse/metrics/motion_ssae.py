"""Clean-room SSAE (Structured Semantic Alignment Evaluation) Tier-1 pure metrics.

Strictly adheres to the 5-Tier import DAG (``tools/import_dag_guard.py``):
- Tier 1 (``synapse.metrics``): ZERO imports from ``recon``, ``bench``, ``pipeline``,
  ``dervgen_serving``, or network/HTTP libraries.
- Implements rule-based atomic Yes/No prompt decomposition across 6 motion categories
  (``daily``, ``fitness``, ``game``, ``locomotion``, ``social``, ``sports``), covering
  chirality (left/right), temporal ordering, gait direction, and posture.
- Enforces anti-fabrication (``NEG-HM06`` / ``R-GOV-03``): unmeasured evaluations MUST
  carry ``score_0_100 = None`` and ``is_measured = False`` (never a hardcoded placeholder
  such as ``85.0``).
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from synapse.errors import ContractValidationError

SSAE_CATEGORIES: tuple[str, ...] = (
    "daily",
    "fitness",
    "game",
    "locomotion",
    "social",
    "sports",
)

SsaeCategory = Literal["daily", "fitness", "game", "locomotion", "social", "sports"]
SsaeAspect = Literal["action", "chirality", "order", "gait_direction", "posture"]

_TEMPORAL_SPLIT_RE = re.compile(
    r"\b(?:and\s+then|then|followed\s+by|after\s+that|afterwards|before)\b|;",
    flags=re.IGNORECASE,
)
_CHIRALITY_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bleft\s+(?:hand|arm|wrist|elbow|shoulder)\b", "left upper limb (left arm/hand)"),
    (r"\bright\s+(?:hand|arm|wrist|elbow|shoulder)\b", "right upper limb (right arm/hand)"),
    (r"\bleft\s+(?:foot|leg|knee|ankle|hip)\b", "left lower limb (left leg/foot)"),
    (r"\bright\s+(?:foot|leg|knee|ankle|hip)\b", "right lower limb (right leg/foot)"),
    (r"\bleft\b", "left side (viewer-aware character left)"),
    (r"\bright\b", "right side (viewer-aware character right)"),
)
_GAIT_DIRECTION_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bwalk(?:s|ing)?\s+forward|move(?:s|ing)?\s+forward|step(?:s|ping)?\s+forward\b", "forward"),
    (r"\bwalk(?:s|ing)?\s+backward|step(?:s|ping)?\s+back(?:ward)?\b", "backward"),
    (r"\bsideways|sidestep|strafe\b", "sideways"),
    (r"\bturn(?:s|ing)?\s+left\b", "turning left"),
    (r"\bturn(?:s|ing)?\s+right\b", "turning right"),
    (r"\bspin(?:s|ning)?|rotate(?:s|ing)?|circle\b", "rotational/circular path"),
)
_POSTURE_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bsquat(?:s|ting)?\b", "squatting with bent knees and lowered hips"),
    (r"\bjump(?:s|ing)?|leap(?:s|ing)?|hop(?:s|ping)?\b", "airborne jump phase and stable landing"),
    (r"\bcrouch(?:es|ing)?|kneel(?:s|ing)?\b", "low crouched/kneeling posture"),
    (r"\bsit(?:s|ting)?\b", "seated posture"),
    (r"\bstand(?:s|ing)?\s+up|rise(?:s|ing)?\b", "rising to an upright standing posture"),
    (r"\bwave(?:s|ing)?|salute(?:s|ing)?|bow(?:s|ing)?\b", "expressive upper-body gesture"),
)


@dataclass(frozen=True)
class SsaeAtomicCheck:
    """Single binary Yes/No semantic verification probe derived from a motion prompt."""

    check_id: str
    question: str
    aspect: SsaeAspect
    weight: float = 1.0

    def __post_init__(self) -> None:
        if not self.check_id.strip():
            raise ContractValidationError("SsaeAtomicCheck.check_id must be non-empty.")
        if not self.question.strip():
            raise ContractValidationError("SsaeAtomicCheck.question must be non-empty.")
        if self.weight <= 0.0:
            raise ContractValidationError(f"SsaeAtomicCheck.weight must be > 0, got {self.weight}.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "check_id": self.check_id,
            "question": self.question,
            "aspect": self.aspect,
            "weight": float(self.weight),
        }


@dataclass(frozen=True)
class SsaePromptSpec:
    """Structured SSAE specification containing atomic binary checks for one motion prompt."""

    prompt_id: str
    prompt_text: str
    category: SsaeCategory
    checks: tuple[SsaeAtomicCheck, ...]

    def __post_init__(self) -> None:
        if self.category not in SSAE_CATEGORIES:
            raise ContractValidationError(
                f"Invalid SSAE category {self.category!r}; expected one of {SSAE_CATEGORIES}.",
                agent_fix_hint=f"Choose category from {', '.join(SSAE_CATEGORIES)}.",
            )
        if not self.prompt_text.strip():
            raise ContractValidationError(
                "SsaePromptSpec.prompt_text must be non-empty.",
                agent_fix_hint="Provide a non-empty natural-language motion prompt.",
            )
        if not self.checks:
            raise ContractValidationError(
                "SsaePromptSpec.checks must contain at least one atomic check."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "prompt_text": self.prompt_text,
            "category": self.category,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass(frozen=True)
class SsaeScoreResult:
    """Scored or unmeasured SSAE result for one prompt clip."""

    prompt_id: str
    category: SsaeCategory
    score_0_100: float | None
    passed_checks: int
    total_checks: int
    check_verdicts: dict[str, bool]
    judge_model: str | None = None
    is_measured: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "category": self.category,
            "score_0_100": round(float(self.score_0_100), 2)
            if self.score_0_100 is not None
            else None,
            "passed_checks": int(self.passed_checks),
            "total_checks": int(self.total_checks),
            "check_verdicts": dict(self.check_verdicts),
            "judge_model": self.judge_model,
            "is_measured": bool(self.is_measured),
            "notes": self.notes,
        }


VlmJudgeCallable = Callable[[SsaePromptSpec, bytes], str | Mapping[str, Any]]


def decompose_motion_prompt_to_ssae(
    prompt_text: str,
    category: SsaeCategory,
    *,
    prompt_id: str | None = None,
) -> SsaePromptSpec:
    """Decompose a natural-language motion prompt into deterministic atomic Yes/No checks."""
    cleaned = " ".join(prompt_text.strip().split())
    if not cleaned:
        raise ContractValidationError(
            "Cannot decompose an empty motion prompt into SSAE checks.",
            agent_fix_hint="Provide a non-empty English or Chinese motion description.",
        )
    if category not in SSAE_CATEGORIES:
        raise ContractValidationError(
            f"Unsupported SSAE category {category!r}; expected one of {SSAE_CATEGORIES}.",
            agent_fix_hint=f"Set category to one of: {', '.join(SSAE_CATEGORIES)}.",
        )

    pid = (
        prompt_id.strip()
        if prompt_id and prompt_id.strip()
        else f"ssae_{category}_{hashlib.sha256(cleaned.encode('utf-8')).hexdigest()[:8]}"
    )

    checks: list[SsaeAtomicCheck] = []
    idx = 1

    # 1. Temporal clause decomposition
    raw_clauses = [c.strip(" ,.") for c in _TEMPORAL_SPLIT_RE.split(cleaned) if c.strip(" ,.")]
    if not raw_clauses:
        raw_clauses = [cleaned]

    for clause in raw_clauses[:4]:
        checks.append(
            SsaeAtomicCheck(
                check_id=f"c{idx:02d}_action",
                question=f"Does the character clearly perform the action: '{clause}'?",
                aspect="action",
                weight=1.0,
            )
        )
        idx += 1

    if len(raw_clauses) >= 2:
        checks.append(
            SsaeAtomicCheck(
                check_id=f"c{idx:02d}_order",
                question=(
                    f"Across the chronological keyframes (t=0 -> end), does '{raw_clauses[0]}' "
                    f"occur before '{raw_clauses[1]}'?"
                ),
                aspect="order",
                weight=1.25,
            )
        )
        idx += 1

    # 2. Chirality (left / right) checks
    seen_chiral: set[str] = set()
    for pat, label in _CHIRALITY_PATTERNS:
        if re.search(pat, cleaned, flags=re.IGNORECASE):
            side_key = "left" if "left" in label else "right"
            if side_key in seen_chiral:
                continue
            seen_chiral.add(side_key)
            checks.append(
                SsaeAtomicCheck(
                    check_id=f"c{idx:02d}_chirality_{side_key}",
                    question=(
                        f"Using the character's L/R anatomical markers, is the {label} "
                        "used as specified rather than mirrored?"
                    ),
                    aspect="chirality",
                    weight=1.25,
                )
            )
            idx += 1

    # 3. Gait / locomotion direction checks
    for pat, dir_label in _GAIT_DIRECTION_PATTERNS:
        if re.search(pat, cleaned, flags=re.IGNORECASE):
            checks.append(
                SsaeAtomicCheck(
                    check_id=f"c{idx:02d}_gait_dir",
                    question=(
                        f"Does the character's root displacement and facing match '{dir_label}'?"
                    ),
                    aspect="gait_direction",
                    weight=1.0,
                )
            )
            idx += 1
            break

    # 4. Posture / anatomical plausibility check
    posture_matched = False
    for pat, pos_label in _POSTURE_PATTERNS:
        if re.search(pat, cleaned, flags=re.IGNORECASE):
            checks.append(
                SsaeAtomicCheck(
                    check_id=f"c{idx:02d}_posture",
                    question=f"Does the character exhibit a physically plausible {pos_label}?",
                    aspect="posture",
                    weight=1.0,
                )
            )
            idx += 1
            posture_matched = True
            break

    if not posture_matched:
        checks.append(
            SsaeAtomicCheck(
                check_id=f"c{idx:02d}_posture",
                question=(
                    "Does the character maintain anatomically plausible limb proportions, "
                    "ground contact, and upright balance throughout the motion?"
                ),
                aspect="posture",
                weight=1.0,
            )
        )

    return SsaePromptSpec(
        prompt_id=pid,
        prompt_text=cleaned,
        category=category,
        checks=tuple(checks),
    )


def _strip_json_fences(raw_text: str) -> str:
    txt = raw_text.strip()
    if txt.startswith("```"):
        lines = txt.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        txt = "\n".join(lines).strip()
    return txt


def _coerce_strict_yes_no(value: Any, check_id: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm == "yes":
            return True
        if norm == "no":
            return False
    raise ContractValidationError(
        f"Ambiguous SSAE verdict for '{check_id}': {value!r}; expected strict 'Yes'/'No' or bool.",
        agent_fix_hint="Prompt the VLM judge to output strict JSON with 'Yes' or 'No' values only.",
    )


def parse_ssae_judge_response(
    raw_response: str | Mapping[str, Any],
    spec: SsaePromptSpec,
) -> dict[str, bool]:
    """Strictly parse a VLM judge JSON response into ``{check_id: bool}`` verdicts."""
    if isinstance(raw_response, str):
        cleaned = _strip_json_fences(raw_response)
        if not cleaned:
            raise ContractValidationError(
                "Empty SSAE judge response.",
                agent_fix_hint="Ensure the VLM judge returns a valid JSON verdict object.",
            )
        try:
            parsed_obj = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ContractValidationError(
                f"Malformed/truncated JSON in SSAE judge response: {exc}",
                agent_fix_hint="Increase max_tokens or enforce JSON schema mode on the VLM judge.",
            ) from exc
    elif isinstance(raw_response, Mapping):
        parsed_obj = dict(raw_response)
    else:
        raise ContractValidationError(
            f"Unsupported SSAE judge response type: {type(raw_response).__name__}."
        )

    if not isinstance(parsed_obj, Mapping):
        raise ContractValidationError(
            "SSAE judge response must be a JSON object mapping check_ids to 'Yes'/'No'."
        )

    verdict_map = parsed_obj.get("verdicts", parsed_obj)
    if not isinstance(verdict_map, Mapping):
        raise ContractValidationError("SSAE judge 'verdicts' field must be a JSON object.")

    out: dict[str, bool] = {}
    missing: list[str] = []
    for chk in spec.checks:
        if chk.check_id not in verdict_map:
            missing.append(chk.check_id)
            continue
        out[chk.check_id] = _coerce_strict_yes_no(verdict_map[chk.check_id], chk.check_id)

    if missing:
        raise ContractValidationError(
            f"SSAE judge response omitted required check_ids: {missing}.",
            agent_fix_hint="Ensure every check_id in SsaePromptSpec.checks is answered Yes or No.",
        )
    return out


def score_ssae_verdicts(
    spec: SsaePromptSpec,
    verdicts: Mapping[str, bool],
    *,
    judge_model: str,
    notes: str = "",
) -> SsaeScoreResult:
    """Compute weighted SSAE semantic alignment score (0..100) from verified binary verdicts."""
    total_w = 0.0
    passed_w = 0.0
    passed_n = 0
    clean_verdicts: dict[str, bool] = {}
    for chk in spec.checks:
        if chk.check_id not in verdicts:
            raise ContractValidationError(
                f"Missing verdict for SSAE check '{chk.check_id}'.",
                agent_fix_hint="Pass complete verdicts parsed by parse_ssae_judge_response().",
            )
        ok = bool(verdicts[chk.check_id])
        clean_verdicts[chk.check_id] = ok
        total_w += float(chk.weight)
        if ok:
            passed_w += float(chk.weight)
            passed_n += 1

    score = 100.0 * passed_w / max(total_w, 1e-12)
    return SsaeScoreResult(
        prompt_id=spec.prompt_id,
        category=spec.category,
        score_0_100=round(score, 2),
        passed_checks=passed_n,
        total_checks=len(spec.checks),
        check_verdicts=clean_verdicts,
        judge_model=judge_model,
        is_measured=True,
        notes=notes,
    )


def build_unmeasured_ssae_result(
    spec: SsaePromptSpec,
    *,
    reason: str = "VLM visual judge not executed",
) -> SsaeScoreResult:
    """Construct an honest unmeasured SSAE result (``score_0_100=None``, never fabricated)."""
    return SsaeScoreResult(
        prompt_id=spec.prompt_id,
        category=spec.category,
        score_0_100=None,
        passed_checks=0,
        total_checks=len(spec.checks),
        check_verdicts={},
        judge_model=None,
        is_measured=False,
        notes=reason,
    )


def aggregate_ssae_scores(results: Sequence[SsaeScoreResult]) -> dict[str, Any]:
    """Aggregate SSAE scores across prompts and 6 categories without fabricating missing scores."""
    measured = [r for r in results if r.is_measured and r.score_0_100 is not None]
    per_cat_vals: dict[str, list[float]] = {cat: [] for cat in SSAE_CATEGORIES}
    for r in measured:
        assert r.score_0_100 is not None
        per_cat_vals[r.category].append(float(r.score_0_100))

    per_category: dict[str, float | None] = {
        cat: (round(sum(vals) / len(vals), 2) if vals else None)
        for cat, vals in per_cat_vals.items()
    }
    overall: float | None = (
        round(
            sum(float(r.score_0_100) for r in measured if r.score_0_100 is not None)
            / len(measured),
            2,
        )
        if measured
        else None
    )
    return {
        "overall_score_0_100": overall,
        "is_measured": len(measured) > 0,
        "measured_count": len(measured),
        "total_count": len(results),
        "per_category_score_0_100": per_category,
    }


__all__ = [
    "SSAE_CATEGORIES",
    "SsaeAspect",
    "SsaeAtomicCheck",
    "SsaeCategory",
    "SsaePromptSpec",
    "SsaeScoreResult",
    "VlmJudgeCallable",
    "aggregate_ssae_scores",
    "build_unmeasured_ssae_result",
    "decompose_motion_prompt_to_ssae",
    "parse_ssae_judge_response",
    "score_ssae_verdicts",
]
