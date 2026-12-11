"""Tier-1 dual-space decontamination lock, perceptual SimHash64 & judge firewall (SYN-RFC-0076 / PR-EV03).

Sunk to Tier-1 ``synapse.models`` (zero imports from ``bench``, ``training``, ``rsi``,
or ``rl``) to permanently prevent ``bench <-> training`` and ``bench <-> rsi`` DAG cycles
under full-scope ``tools/import_dag_guard.py --check`` (RV-469-02).

Unifies:
- Dual-space ``DecontamLock`` (``geometry_3d`` vs ``image_perceptual_2d``) with exact
  ``dist < hamming_threshold`` (default ``6``) collision semantics (RV-469-04).
- Pure-NumPy 2D DCT-II perceptual ``compute_image_simhash64`` (zero ``scipy`` / ``cv2``).
- Cross-family VLM judge firewall ``MODEL_FAMILY_MAP`` & ``assert_no_same_family_judge``
  (NEG-EV01, ExitCode 40).
- Shared ``WEB_ANTI_DISTILLATION_PROVENANCE`` token set (NEG-EV03 / RV-469-06).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from synapse.errors import ContractValidationError, QualityGateError, RewardHackingError

HashSpace = Literal["geometry_3d", "image_perceptual_2d"]

# Provenance / generator tokens unconditionally blocked from LoRA / DPO / GRPO training
WEB_ANTI_DISTILLATION_PROVENANCE: frozenset[str] = frozenset(
    {
        "nano_banana_3_web",
        "gemini_nano_banana_3",
        "gemini_nano_banana_2.1",
        "ai_generated_web",
        "google_ai_studio_web",
        "gemini_web",
    }
)

# Canonical model-family taxonomy for NEG-EV01 anti-self-judging enforcement
MODEL_FAMILY_MAP: dict[str, str] = {
    "nano_banana_3_web": "google_gemini_family",
    "nano_banana": "google_gemini_family",
    "gemini-nano-banana-3": "google_gemini_family",
    "gemini-nano-banana-2.1": "google_gemini_family",
    "gemini-4-hydrogen": "google_gemini_family",
    "gemini-4-pro": "google_gemini_family",
    "gemini-4-neon": "google_gemini_family",
    "gemini": "google_gemini_family",
    "veo": "google_gemini_family",
    "wan21": "alibaba_qwen_wan_family",
    "wan4_open": "alibaba_qwen_wan_family",
    "qwen2.5-vl": "alibaba_qwen_wan_family",
    "qwen3-vl": "alibaba_qwen_wan_family",
    "qwen": "alibaba_qwen_wan_family",
    "flux": "bfl_flux_family",
    "hy_motion_1_0": "tencent_hunyuan_family",
    "hy_motion_1_0_lite": "tencent_hunyuan_family",
    "hunyuan3d": "tencent_hunyuan_family",
    "hunyuan": "tencent_hunyuan_family",
    "trellis": "microsoft_trellis_family",
    "trellis2": "microsoft_trellis_family",
    "claude": "anthropic_claude_family",
    "gpt-4": "openai_gpt_family",
    "gpt-5": "openai_gpt_family",
}


# Precomputed 32x32 orthonormal DCT-II basis matrix (pure NumPy, zero scipy)
def _build_dct_basis(n: int = 32) -> np.ndarray:
    k = np.arange(n, dtype=np.float64)[:, np.newaxis]
    i = np.arange(n, dtype=np.float64)[np.newaxis, :]
    basis = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * float(n)))
    basis[0, :] *= np.sqrt(1.0 / float(n))
    basis[1:, :] *= np.sqrt(2.0 / float(n))
    return basis


_DCT_32: np.ndarray = _build_dct_basis(32)


def _parse_hex64(value: str) -> int:
    text = value.strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    if not text or len(text) > 16:
        raise ContractValidationError(
            f"Invalid 64-bit hex SimHash: {value!r}",
            agent_fix_hint="Provide a 64-bit hex string like '0x8f42a91c03d711be'.",
        )
    try:
        return int(text, 16)
    except ValueError as exc:
        raise ContractValidationError(
            f"Non-hex 64-bit SimHash: {value!r}",
            agent_fix_hint="Provide a valid hexadecimal 64-bit SimHash.",
        ) from exc


def hamming_distance_hex64(hash_a: str, hash_b: str) -> int:
    """Compute bit-level Hamming distance between two 64-bit hexadecimal SimHashes."""
    xor_val = _parse_hex64(hash_a) ^ _parse_hex64(hash_b)
    return xor_val.bit_count()


def _area_downsample_to_32x32(gray: np.ndarray) -> np.ndarray:
    """Deterministic pure-NumPy area-averaged resize to 32x32."""
    h, w = gray.shape
    y_edges = np.linspace(0, h, 33, dtype=np.int64)
    x_edges = np.linspace(0, w, 33, dtype=np.int64)
    out = np.zeros((32, 32), dtype=np.float64)
    for r in range(32):
        r0 = int(y_edges[r])
        r1 = max(r0 + 1, int(y_edges[r + 1]))
        r1 = min(r1, h)
        row_band = gray[r0:r1, :]
        for c in range(32):
            c0 = int(x_edges[c])
            c1 = max(c0 + 1, int(x_edges[c + 1]))
            c1 = min(c1, w)
            out[r, c] = float(np.mean(row_band[:, c0:c1]))
    return out


def compute_image_simhash64(rgb_or_rgba: np.ndarray) -> str:
    """Compute a 64-bit perceptual DCT SimHash (``0x[0-9a-f]{16}``) in pure NumPy.

    Pipeline: Rec.709 grayscale -> 32x32 area downsample -> 2D DCT-II -> 8x8 low-frequency
    block (excluding DC ``(0, 0)``, replacing with ``(8, 0)`` for 64 AC bits) -> median
    binarization. Small color/compression edits yield ``dist <= 3`` while distinct
    subjects yield ``dist >= 16``.
    """
    arr = np.asarray(rgb_or_rgba, dtype=np.float64)
    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[-1] in (3, 4):
        gray = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        if arr.shape[-1] == 4:
            # Weight by alpha so transparent margins do not dominate perceptual hash
            alpha = arr[..., 3]
            if float(np.max(alpha)) > 1.5:
                alpha = alpha / 255.0
            gray = gray * np.clip(alpha, 0.0, 1.0)
    else:
        raise ContractValidationError(
            f"compute_image_simhash64 expects [H, W] or [H, W, 3|4], got shape {arr.shape}.",
            agent_fix_hint="Pass a 2D grayscale or 3/4-channel RGB/RGBA image array.",
        )

    if gray.shape[0] < 4 or gray.shape[1] < 4:
        raise ContractValidationError(
            f"Image too small for 2D perceptual SimHash64: {gray.shape} (min 4x4).",
            agent_fix_hint="Provide an image at least 4x4 pixels.",
        )

    small = _area_downsample_to_32x32(gray)
    dct_2d = _DCT_32 @ small @ _DCT_32.T

    low_8x8 = dct_2d[:8, :8].copy()
    # Replace DC term (0,0) with first horizontal AC term outside 8x8 block (8,0)
    low_8x8[0, 0] = dct_2d[8, 0]
    coeffs = low_8x8.ravel()
    median_val = float(np.median(coeffs))

    bits = 0
    for idx, val in enumerate(coeffs):
        if float(val) > median_val:
            bits |= 1 << (63 - idx)
    return f"0x{bits:016x}"


class DecontamLockEntry(BaseModel):
    """Single benchmark asset fingerprint inside ``decontam_simhash.lock.json``."""

    benchmark: str
    task_id: str
    sha256: str
    geometry_simhash64: str
    skeleton_hash: str | None = None
    hash_space: HashSpace = "geometry_3d"
    parent_task_id: str | None = None


class DecontamLock(BaseModel):
    """Cross-benchmark dual-space decontamination lock (``decontam_simhash_lock_v1``)."""

    schema_version: Literal["decontam_simhash_lock_v1"] = "decontam_simhash_lock_v1"
    hamming_threshold: int = Field(default=6, ge=1, le=64)
    locked_benchmarks: list[str] = Field(default_factory=list)
    entries: list[DecontamLockEntry] = Field(default_factory=list)

    def find_collision(
        self,
        *,
        geometry_simhash64: str | None = None,
        simhash64: str | None = None,
        sha256: str | None = None,
        hash_space: HashSpace = "geometry_3d",
        ignore_task_ids: Sequence[str] = (),
    ) -> tuple[DecontamLockEntry, str] | None:
        """Return ``(entry, reason)`` if candidate collides by SHA-256 or same-space Hamming < threshold.

        Strictly compares SimHashes only within the matching ``hash_space``
        (``geometry_3d`` vs ``image_perceptual_2d``) so 3D vertex hashes and 2D
        perceptual hashes are never cross-XORed.
        """
        cand_hex = simhash64 if simhash64 is not None else geometry_simhash64
        if cand_hex is None:
            raise ContractValidationError(
                "find_collision requires either simhash64 or geometry_simhash64.",
                agent_fix_hint="Pass a 64-bit hex SimHash string to find_collision().",
            )
        cand_int = _parse_hex64(cand_hex)
        ignored = {tid.strip() for tid in ignore_task_ids if tid and tid.strip()}

        for entry in self.entries:
            if entry.task_id in ignored:
                continue
            if sha256 and entry.sha256 and sha256.lower() == entry.sha256.lower():
                return entry, "sha256_exact_collision"
            if entry.hash_space != hash_space:
                continue
            dist = (cand_int ^ _parse_hex64(entry.geometry_simhash64)).bit_count()
            if dist < self.hamming_threshold:
                return entry, f"simhash_hamming_lt_{self.hamming_threshold}:dist={dist}"
        return None


def load_decontam_lock(path: Path) -> DecontamLock:
    """Load and validate a ``decontam_simhash.lock.json`` file."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return DecontamLock.model_validate(raw)


def save_decontam_lock(lock: DecontamLock, path: Path) -> None:
    """Persist a ``DecontamLock`` deterministically to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(lock.model_dump(exclude_none=True), indent=2) + "\n",
        encoding="utf-8",
    )


def assert_no_decontam_collision(
    lock: DecontamLock,
    *,
    simhash64: str,
    sha256: str | None = None,
    hash_space: HashSpace = "geometry_3d",
    ignore_task_ids: Sequence[str] = (),
    candidate_id: str = "candidate",
) -> None:
    """Raise ``RewardHackingError (ExitCode 60)`` if candidate collides with ``lock`` (NEG-EV04)."""
    hit = lock.find_collision(
        simhash64=simhash64,
        sha256=sha256,
        hash_space=hash_space,
        ignore_task_ids=ignore_task_ids,
    )
    if hit is not None:
        entry, reason = hit
        raise RewardHackingError(
            f"Decontamination collision ({reason}) for '{candidate_id}' against locked "
            f"{entry.benchmark}/{entry.task_id} in hash_space='{hash_space}'.",
            agent_fix_hint=(
                "Quarantine the colliding sample and regenerate with a distinct subject/seed "
                "so same-space SimHash64 Hamming distance >= 6."
            ),
            details={
                "candidate_id": candidate_id,
                "colliding_benchmark": entry.benchmark,
                "colliding_task_id": entry.task_id,
                "hash_space": hash_space,
                "reason": reason,
            },
        )


def resolve_model_family(model_id: str) -> str:
    """Normalize a model identifier to its canonical provider/model family."""
    norm = model_id.strip().lower().replace("_", "-")
    if not norm:
        return "unknown_family"
    # Direct match (raw or hyphen-normalized)
    raw_low = model_id.strip().lower()
    if raw_low in MODEL_FAMILY_MAP:
        return MODEL_FAMILY_MAP[raw_low]
    if norm in MODEL_FAMILY_MAP:
        return MODEL_FAMILY_MAP[norm]
    # Longest prefix match so e.g. 'gemini-4-pro-exp' -> 'google_gemini_family'
    best_family = ""
    best_len = 0
    for key, family in MODEL_FAMILY_MAP.items():
        key_norm = key.lower().replace("_", "-")
        if (norm.startswith(key_norm) or raw_low.startswith(key.lower())) and len(key) > best_len:
            best_family = family
            best_len = len(key)
    return best_family if best_family else f"custom:{raw_low}"


def assert_no_same_family_judge(
    generator_model: str,
    judge_model: str,
    *,
    has_physical_anchor: bool = False,
) -> None:
    """Enforce NEG-EV01 anti-self-judging firewall (ExitCode 40 on same-family VLM self-scoring)."""
    gen_family = resolve_model_family(generator_model)
    judge_family = resolve_model_family(judge_model)
    if gen_family == judge_family and not has_physical_anchor:
        raise QualityGateError(
            f"NEG-EV01 violation: same-family judging forbidden without physical anchor "
            f"(generator={generator_model!r} [{gen_family}], judge={judge_model!r} [{judge_family}]).",
            agent_fix_hint=(
                "Select a cross-family VLM judge (e.g. qwen2.5-vl/claude against nano_banana_3_web) "
                "or anchor scoring on 3D physical rerender / Holdout-CV ground truth."
            ),
            details={
                "generator_model": generator_model,
                "judge_model": judge_model,
                "model_family": gen_family,
                "has_physical_anchor": has_physical_anchor,
            },
        )


__all__ = [
    "MODEL_FAMILY_MAP",
    "WEB_ANTI_DISTILLATION_PROVENANCE",
    "DecontamLock",
    "DecontamLockEntry",
    "HashSpace",
    "assert_no_decontam_collision",
    "assert_no_same_family_judge",
    "compute_image_simhash64",
    "hamming_distance_hex64",
    "load_decontam_lock",
    "resolve_model_family",
    "save_decontam_lock",
]
