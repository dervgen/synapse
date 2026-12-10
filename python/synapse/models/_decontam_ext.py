"""Extended benchmark parity checks for ``decontam_simhash.lock.json`` (PR-M101-02).

Sunk to Tier-1 ``synapse.models`` (stdlib + ``synapse.models.decontam`` only) so
``scripts/verify_decontam_lock.py`` verifies all 7 canonical Synapse benchmark suites
without exceeding its LOC ceiling or introducing DAG cycles:

1. ``recon-bench-v1``
2. ``face-tex-bench-v2``
3. ``face-tex-track-a-plus-v1``
4. ``web-nb3-v1``
5. ``blueprint-bench-v1``
6. ``wgp-roundtrip-bench-v1``
7. ``wgp-calib-v1``
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from synapse.models.decontam import DecontamLock, DecontamLockEntry

REQUIRED_SEVEN_BENCHMARKS: tuple[str, ...] = (
    "recon-bench-v1",
    "face-tex-bench-v2",
    "face-tex-track-a-plus-v1",
    "web-nb3-v1",
    "blueprint-bench-v1",
    "wgp-roundtrip-bench-v1",
    "wgp-calib-v1",
)

_HEX64_RE = re.compile(r"^0x[0-9a-fA-F]{16}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_SENTINEL_DUMMY_HASHES: frozenset[int] = frozenset(
    {
        0x0000000000000000,
        0xFFFFFFFFFFFFFFFF,
        0x0123456789ABCDEF,
        0xFEDCBA9876543210,
        0xDEADBEEFDEADBEEF,
        0xDEADBEEF00000000,
        0xCAFEBABECAFEBABE,
    }
)


def normalize_simhash64(raw: Any) -> str | None:
    """Normalize an int or ``0x...`` string into lowercase ``0x{val:016x}``."""
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw <= 0xFFFFFFFFFFFFFFFF:
        return f"0x{raw:016x}"
    if isinstance(raw, str):
        s = raw.strip()
        if _HEX64_RE.match(s):
            return s.lower()
    return None


def is_trivial_dummy_hash(hex_val: str) -> str | None:
    """Return a reason string if *hex_val* looks like a placeholder/dummy 64-bit hash."""
    digits = hex_val[2:].lower()
    val = int(digits, 16)
    if val in _SENTINEL_DUMMY_HASHES:
        return f"sentinel dummy hash {hex_val}"
    if val < 0x10000:
        return f"low-entropy sequential placeholder hash {hex_val} (< 0x10000)"
    if len(set(digits)) == 1:
        return f"repeated-nibble placeholder hash {hex_val}"
    return None


def detect_sequential_dummy_runs(entries: list[DecontamLockEntry]) -> list[str]:
    """Detect runs of >= 3 consecutive entries with constant small arithmetic deltas."""
    errors: list[str] = []
    by_bench: dict[str, list[tuple[str, int]]] = {}
    for entry in entries:
        if _HEX64_RE.match(entry.geometry_simhash64):
            by_bench.setdefault(entry.benchmark, []).append(
                (entry.task_id, int(entry.geometry_simhash64, 16))
            )

    for bench, items in by_bench.items():
        if len(items) < 3:
            continue
        for idx in range(len(items) - 2):
            t0, v0 = items[idx]
            t1, v1 = items[idx + 1]
            t2, v2 = items[idx + 2]
            d1 = v1 - v0
            d2 = v2 - v1
            if d1 == d2 and abs(d1) <= 0x1000:
                errors.append(
                    f"{bench}: sequential dummy SimHash run detected at "
                    f"{t0} (0x{v0:016x}), {t1} (0x{v1:016x}), {t2} (0x{v2:016x}) (step={d1})"
                )
                break
    return errors


def expected_face_tex_sha256(asset: dict[str, Any]) -> str:
    """Resolve the canonical primary SHA-256 recorded for a FaceTexBench-v2 asset."""
    cap_shas = asset.get("capture_sha256s")
    if not isinstance(cap_shas, dict) or not cap_shas:
        return ""
    asset_id = str(asset.get("asset_id", ""))
    preferred_key = f"track_a/{asset_id}/bundle_meta.json"
    if preferred_key in cap_shas:
        return str(cap_shas[preferred_key]).strip().lower()
    first_val = next(iter(cap_shas.values()), "")
    return str(first_val).strip().lower()


def _normalize_hex64(raw: Any) -> str | None:
    if isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw <= 0xFFFFFFFFFFFFFFFF:
        return f"0x{raw:016x}"
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text and not text.startswith("0x") and len(text) == 16:
            text = f"0x{text}"
        if _HEX64_RE.match(text):
            return text
    return None


def canonical_blueprint_slot_fingerprints(slot: dict[str, Any]) -> tuple[str, str]:
    """Return ``(sha256, simhash64_hex)`` for a ``BlueprintBench-v1`` manifest slot.

    Uses the curated ``input_pack_sha256`` and ``simhash64_2d`` once human-approved,
    and falls back to deterministic canonical slot-spec SHA-256 fingerprints while
    the slot is ``pending_generation``.
    """
    spec_payload = {
        "slot_id": str(slot.get("slot_id", "")),
        "tier": str(slot.get("tier", "")),
        "domain_category": str(slot.get("domain_category", "")),
        "growth_engine": str(slot.get("growth_engine", "")),
        "is_assembly": bool(slot.get("is_assembly", False)),
        "source_provenance": str(slot.get("source_provenance", "")),
    }
    spec_sha = hashlib.sha256(
        json.dumps(spec_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    raw_sha = str(slot.get("input_pack_sha256", "")).strip().lower()
    sha256_val = raw_sha if raw_sha else spec_sha

    raw_sim = _normalize_hex64(slot.get("simhash64_2d", ""))
    if raw_sim is not None:
        sim_val = raw_sim
    else:
        sim_digest = hashlib.sha256(f"blueprint-bench-v1:slot:{spec_sha}".encode()).hexdigest()[:16]
        sim_val = f"0x{sim_digest}"
    return sha256_val, sim_val


def canonical_wgp_roundtrip_slot_sha256(slot: dict[str, Any]) -> str:
    """Return canonical SHA-256 for a ``WGP-RoundTrip-Bench-v1`` manifest slot."""
    raw_gt_sha = str(slot.get("gt_mesh_sha256", "")).strip().lower()
    if raw_gt_sha:
        return raw_gt_sha
    return hashlib.sha256(
        json.dumps(slot, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def verify_extended_benchmark_parity(
    lock: DecontamLock,
    by_bench: dict[str, dict[str, DecontamLockEntry]],
    *,
    blueprint_manifest_path: Path,
    wgp_roundtrip_manifest_path: Path,
    wgp_calib_dir: Path,
) -> list[str]:
    """Verify locked benchmark inventory and parity for Blueprint/WGP-RoundTrip/WGP-Calib."""
    errors: list[str] = []

    for required_bench in REQUIRED_SEVEN_BENCHMARKS:
        if required_bench not in lock.locked_benchmarks:
            errors.append(f"locked_benchmarks missing required benchmark '{required_bench}'.")

    # 3. BlueprintBench-v1 parity
    if not blueprint_manifest_path.is_file():
        errors.append(f"BlueprintBench manifest not found: {blueprint_manifest_path}")
    else:
        try:
            bp_raw = json.loads(blueprint_manifest_path.read_text(encoding="utf-8"))
            bp_slots = bp_raw.get("slots", [])
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(
                f"Failed to parse BlueprintBench manifest '{blueprint_manifest_path}': {exc}"
            )
            bp_slots = []

        bp_lock = by_bench.get("blueprint-bench-v1", {})
        expected_bp_ids: set[str] = set()
        for slot in bp_slots:
            tid = str(slot["slot_id"])
            expected_bp_ids.add(tid)
            if tid not in bp_lock:
                errors.append(
                    f"blueprint-bench-v1: manifest slot '{tid}' missing from decontam lock."
                )
                continue
            entry = bp_lock[tid]
            exp_sha, exp_sim = canonical_blueprint_slot_fingerprints(slot)
            if entry.sha256.lower() != exp_sha:
                errors.append(
                    f"blueprint-bench-v1/{tid}: sha256 mismatch (lock={entry.sha256!r}, expected={exp_sha!r})."
                )
            if entry.geometry_simhash64.lower() != exp_sim:
                errors.append(
                    f"blueprint-bench-v1/{tid}: geometry_simhash64 mismatch "
                    f"(lock={entry.geometry_simhash64}, expected={exp_sim})."
                )
            if entry.hash_space != "image_perceptual_2d":
                errors.append(
                    f"blueprint-bench-v1/{tid}: expected hash_space='image_perceptual_2d', got {entry.hash_space!r}."
                )
        extra_bp = sorted(set(bp_lock.keys()) - expected_bp_ids)
        if extra_bp:
            errors.append(f"blueprint-bench-v1: lock contains unknown task_id(s): {extra_bp}")

    # 4. WGP-RoundTrip-Bench-v1 parity
    if not wgp_roundtrip_manifest_path.is_file():
        errors.append(f"WGP-RoundTrip manifest not found: {wgp_roundtrip_manifest_path}")
    else:
        try:
            rt_raw = json.loads(wgp_roundtrip_manifest_path.read_text(encoding="utf-8"))
            rt_slots = rt_raw.get("slots", [])
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(
                f"Failed to parse WGP-RoundTrip manifest '{wgp_roundtrip_manifest_path}': {exc}"
            )
            rt_slots = []

        rt_lock = by_bench.get("wgp-roundtrip-bench-v1", {})
        expected_rt_ids: set[str] = set()
        for slot in rt_slots:
            tid = str(slot["slot_id"])
            expected_rt_ids.add(tid)
            if tid not in rt_lock:
                errors.append(
                    f"wgp-roundtrip-bench-v1: manifest slot '{tid}' missing from decontam lock."
                )
                continue
            entry = rt_lock[tid]
            exp_sha = canonical_wgp_roundtrip_slot_sha256(slot)
            if entry.sha256.lower() != exp_sha:
                errors.append(
                    f"wgp-roundtrip-bench-v1/{tid}: sha256 mismatch "
                    f"(lock={entry.sha256!r}, expected={exp_sha!r})."
                )
            if slot.get("simhash64"):
                exp_rt_sim = _normalize_hex64(slot["simhash64"])
                if exp_rt_sim is None or entry.geometry_simhash64.lower() != exp_rt_sim:
                    errors.append(
                        f"wgp-roundtrip-bench-v1/{tid}: geometry_simhash64 mismatch "
                        f"(lock={entry.geometry_simhash64}, manifest={slot['simhash64']!r})."
                    )
            if entry.hash_space != "geometry_3d":
                errors.append(
                    f"wgp-roundtrip-bench-v1/{tid}: expected hash_space='geometry_3d', got {entry.hash_space!r}."
                )
        extra_rt = sorted(set(rt_lock.keys()) - expected_rt_ids)
        if extra_rt:
            errors.append(f"wgp-roundtrip-bench-v1: lock contains unknown task_id(s): {extra_rt}")

    # 5. WGP-Calib-v1 canonical .wgp parity
    if not wgp_calib_dir.is_dir():
        errors.append(f"WGP-Calib directory not found: {wgp_calib_dir}")
    else:
        wgp_files = sorted(wgp_calib_dir.glob("WC*.wgp"))
        wc_lock = by_bench.get("wgp-calib-v1", {})
        expected_wc_ids: set[str] = set()
        for wgp_path in wgp_files:
            tid = wgp_path.stem
            expected_wc_ids.add(tid)
            if tid not in wc_lock:
                errors.append(f"wgp-calib-v1: canonical model '{tid}' missing from decontam lock.")
                continue
            entry = wc_lock[tid]
            exp_sha = hashlib.sha256(wgp_path.read_bytes()).hexdigest()
            if entry.sha256.lower() != exp_sha:
                errors.append(
                    f"wgp-calib-v1/{tid}: sha256 mismatch (lock={entry.sha256!r}, disk={exp_sha!r})."
                )
            if entry.hash_space != "geometry_3d":
                errors.append(
                    f"wgp-calib-v1/{tid}: expected hash_space='geometry_3d', got {entry.hash_space!r}."
                )
        extra_wc = sorted(set(wc_lock.keys()) - expected_wc_ids)
        if extra_wc:
            errors.append(f"wgp-calib-v1: lock contains unknown task_id(s): {extra_wc}")

    return errors


__all__ = [
    "REQUIRED_SEVEN_BENCHMARKS",
    "canonical_blueprint_slot_fingerprints",
    "canonical_wgp_roundtrip_slot_sha256",
    "detect_sequential_dummy_runs",
    "expected_face_tex_sha256",
    "is_trivial_dummy_hash",
    "normalize_simhash64",
    "verify_extended_benchmark_parity",
]
