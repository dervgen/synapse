#!/usr/bin/env python3
"""Select, sync, and SHA-256 verify RFC 0114 Cinema Regression Packs from `vfx-showcase` (SSOT).

Enforces DervGen Layer 3 boundary & dual-license hygiene (RFC 0114 / DESIGN-0114-03 / PLAN-0180):
  - Consumes ONLY `avatar_stage_compatible: true` vignette packs authored in `vfx-showcase`.
  - Strips `asset_tier_master` (`research_only`) and embeds strictly `asset_tier_cc0`
    (`license_tier == "permissive"`) so zero non-commercial / research-only URIs leak into
    `avatar-stage` (`NEG-180-08`).
  - Locks every synced `assets/cinema_packs/<id>.pack.json` by SHA-256 in
    `assets/cinema_packs/registry_lock.json` (`NEG-180-07`).
  - Rejects trailing-slash directory prefix or malformed `drive_refs` fail-closed
    (`NEG-208-09`).

Usage:
    python3 scripts/sync_cinema_packs_from_showcase.py --verify
    python3 scripts/sync_cinema_packs_from_showcase.py --from-showcase ../vfx-showcase
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent
PACKS_DIR = REPO_ROOT / "assets" / "cinema_packs"
LOCK_FILE = PACKS_DIR / "registry_lock.json"

REQUIRED_AVATAR_STAGE_VIGNETTES: tuple[str, ...] = (
    "MV-P1-01",
    "MV-P1-02",
    "MV-P1-03",
    "MV-P1-04",
    "MV-P2-01",
    "MV-P2-02",
    "MV-P2-03",
    "MV-P2-05",
    "MV-P4-04",
    "MV-P5-01",
    "MV-P5-02",
    "MV-P8-04",
)

FORBIDDEN_RESEARCH_MARKERS: tuple[str, ...] = (
    "ten24_8k_head",
    "digital_emily",
    "garment_code_data",
    "cem_yuksel_hair",
    "disney_moana",
    "san_miguel",
    "truebones_zoo",
    "research_only",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_trailing_slash_drive_ref(ref: str) -> bool:
    return ref.strip().endswith("/")


def _iter_nested_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        out: list[str] = []
        for item in value.values():
            out.extend(_iter_nested_strings(item))
        return out
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(_iter_nested_strings(item))
        return out
    return []


def _validate_pack_drive_refs(vid: str, local_rel: str, raw_refs: Any) -> list[str]:
    """Validate pack-level `drive_refs` against `NEG-208-09` (list of file-level URIs)."""
    errs: list[str] = []
    if not isinstance(raw_refs, list):
        errs.append(
            f"{vid}: NEG-208-09 drive_refs must be a list of file-level URIs "
            f"(got {type(raw_refs).__name__}) in {local_rel}"
        )
        for candidate in _iter_nested_strings(raw_refs):
            if _is_trailing_slash_drive_ref(candidate):
                errs.append(
                    f"{vid}: NEG-208-09 trailing-slash directory drive_ref {candidate!r} "
                    f"found in {local_rel}"
                )
        return errs

    if not raw_refs:
        errs.append(f"{vid}: NEG-208-09 drive_refs must not be empty in {local_rel}")
        return errs

    for dref in raw_refs:
        if not isinstance(dref, str) or not dref.strip():
            errs.append(f"{vid}: NEG-208-09 invalid drive_ref entry {dref!r} in {local_rel}")
            for candidate in _iter_nested_strings(dref):
                if _is_trailing_slash_drive_ref(candidate):
                    errs.append(
                        f"{vid}: NEG-208-09 trailing-slash directory drive_ref {candidate!r} "
                        f"found in {local_rel}"
                    )
            continue
        if _is_trailing_slash_drive_ref(dref):
            errs.append(
                f"{vid}: NEG-208-09 trailing-slash directory drive_ref {dref!r} found in {local_rel}"
            )
    return errs


def build_permissive_pack_from_spec(spec: dict[str, Any], upstream_relpath: str) -> dict[str, Any]:
    """Project a vfx-showcase `vignette.spec.json` into a strictly permissive avatar-stage pack."""
    vid = str(spec.get("vignette_id", "")).strip()
    if not spec.get("avatar_stage_compatible", False):
        raise ValueError(f"{vid}: vignette is not marked avatar_stage_compatible=true")

    craft = spec.get("cinema_craft", {})
    cc0 = craft.get("asset_tier_cc0", {})
    if not isinstance(cc0, dict) or cc0.get("license_tier") != "permissive":
        raise ValueError(
            f"{vid}: NEG-180-08 license violation — asset_tier_cc0 must be 'permissive'"
        )
    if "drive_refs" not in cc0:
        raise ValueError(f"{vid}: missing permissive drive_refs")
    refs = cc0["drive_refs"]
    if not isinstance(refs, list):
        nested_trailing = [
            candidate
            for candidate in _iter_nested_strings(refs)
            if _is_trailing_slash_drive_ref(candidate)
        ]
        if nested_trailing:
            raise ValueError(
                f"{vid}: NEG-208-09 drive_refs must be a list of file-level URIs "
                f"(got {type(refs).__name__}) and trailing-slash directory prefix "
                f"{nested_trailing[0]!r} is forbidden"
            )
        raise ValueError(
            f"{vid}: NEG-208-09 drive_refs must be a non-empty list of file-level URIs "
            f"(got {type(refs).__name__})"
        )
    if not refs:
        raise ValueError(f"{vid}: missing permissive drive_refs")

    for ref in refs:
        if not isinstance(ref, str) or not ref.strip():
            nested_trailing = [
                candidate
                for candidate in _iter_nested_strings(ref)
                if _is_trailing_slash_drive_ref(candidate)
            ]
            if nested_trailing:
                raise ValueError(
                    f"{vid}: NEG-208-09 trailing-slash directory prefix drive_ref "
                    f"{nested_trailing[0]!r} in non-string entry {ref!r} is forbidden"
                )
            raise ValueError(f"{vid}: NEG-208-09 invalid non-string or empty drive_ref {ref!r}")
        if _is_trailing_slash_drive_ref(ref):
            raise ValueError(
                f"{vid}: NEG-208-09 trailing-slash directory prefix drive_ref {ref!r} is forbidden"
            )
        low = ref.lower()
        for bad in FORBIDDEN_RESEARCH_MARKERS:
            if bad in low:
                raise ValueError(
                    f"{vid}: NEG-180-08 license leak — forbidden research marker {bad!r} in {ref!r}"
                )

    return {
        "schema_version": "avatar_stage_cinema_pack.v1",
        "rfc_id": "RFC 0114",
        "vignette_id": vid,
        "pillar": spec["pillar"],
        "subdomain": spec["subdomain"],
        "scene_id": spec["scene_id"],
        "title": spec["title"],
        "pack_group": spec.get("avatar_stage_pack_group", "character_micro"),
        "covered_effects": list(spec.get("covered_effects", [])),
        "license_tier": "permissive",
        "asset_tier": "cc0_cinema_substitute",
        "drive_refs": list(refs),
        "still_spec": spec["still_spec"],
        "video_spec": spec["video_spec"],
        "tracks": spec["tracks"],
        "upstream_relpath": upstream_relpath,
    }


def load_lock(lock_path: Path = LOCK_FILE) -> dict[str, Any]:
    data = json.loads(lock_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != "cinema_packs_registry_lock.v1":
        raise ValueError(f"Invalid cinema packs registry lock schema in {lock_path}")
    return data


def verify_lock(
    packs_dir: Path = PACKS_DIR,
    lock_path: Path = LOCK_FILE,
    showcase_root: Path | None = None,
) -> list[str]:
    """Verify SHA-256 integrity (`NEG-180-07`), license hygiene (`NEG-180-08`), and file-level `drive_refs` (`NEG-208-09`)."""
    errors: list[str] = []
    if not lock_path.is_file():
        return [f"Missing cinema packs registry lockfile: {lock_path}"]
    try:
        lock = load_lock(lock_path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [str(exc)]

    packs = lock.get("packs")
    if not isinstance(packs, list) or not packs:
        return ["registry_lock.json must declare a non-empty 'packs' array"]

    locked_files: set[str] = set()
    seen_ids: set[str] = set()
    for entry in packs:
        if not isinstance(entry, dict):
            errors.append("registry_lock.json contains a non-object pack entry")
            continue
        vid = str(entry.get("vignette_id", "")).strip()
        local_rel = str(entry.get("local_pack_relpath", "")).strip()
        upstream_rel = str(entry.get("vfx_showcase_relpath", "")).strip()
        expected_sha = str(entry.get("sha256", "")).strip()
        lic = str(entry.get("license_tier", "")).strip()

        if lic != "permissive":
            errors.append(
                f"{vid}: NEG-180-08 non-permissive license_tier={lic!r} in registry_lock.json"
            )
        if not all((vid, local_rel, upstream_rel, expected_sha)):
            errors.append(f"Incomplete lock entry for vignette_id={vid!r}")
            continue

        seen_ids.add(vid)
        local_path = packs_dir.parent.parent / local_rel
        locked_files.add(local_path.name)
        if not local_path.is_file():
            errors.append(f"{vid}: missing local pack file {local_rel}")
            continue

        raw_bytes = local_path.read_bytes()
        actual_sha = _sha256_bytes(raw_bytes)
        if actual_sha != expected_sha:
            errors.append(
                f"{vid}: NEG-180-07 SHA-256 tamper/mismatch in {local_rel} "
                f"(lock={expected_sha[:12]}..., disk={actual_sha[:12]}...)"
            )

        raw_text = raw_bytes.decode("utf-8", errors="replace").lower()
        for bad in FORBIDDEN_RESEARCH_MARKERS:
            if bad in raw_text:
                errors.append(
                    f"{vid}: NEG-180-08 forbidden research marker {bad!r} found in {local_rel}"
                )
        try:
            pack_doc = json.loads(raw_bytes.decode("utf-8"))
            if not isinstance(pack_doc, dict):
                errors.append(f"{vid}: invalid JSON object in {local_rel}")
            elif "drive_refs" in pack_doc:
                errors.extend(_validate_pack_drive_refs(vid, local_rel, pack_doc["drive_refs"]))
        except json.JSONDecodeError as exc:
            errors.append(f"{vid}: invalid JSON in {local_rel}: {exc}")

        if showcase_root is not None:
            upstream_path = showcase_root / upstream_rel
            if not upstream_path.is_file():
                errors.append(f"{vid}: missing upstream vfx-showcase spec {upstream_path}")
            else:
                spec = json.loads(upstream_path.read_text(encoding="utf-8"))
                rebuilt = build_permissive_pack_from_spec(spec, upstream_rel)
                rebuilt_sha = _sha256_bytes((json.dumps(rebuilt, indent=2) + "\n").encode("utf-8"))
                if rebuilt_sha != expected_sha:
                    errors.append(
                        f"{vid}: upstream drift vs vfx-showcase ({rebuilt_sha[:12]}... != {expected_sha[:12]}...)"
                    )

    for disk_pack in sorted(packs_dir.glob("*.pack.json")):
        if disk_pack.name not in locked_files:
            errors.append(f"Unregistered local cinema pack {disk_pack.name}")

    missing_req = sorted(set(REQUIRED_AVATAR_STAGE_VIGNETTES) - seen_ids)
    if missing_req:
        errors.append(f"Missing required avatar-stage regression packs: {missing_req}")
    return errors


def sync_from_showcase(
    showcase_root: Path,
    packs_dir: Path = PACKS_DIR,
    lock_path: Path = LOCK_FILE,
) -> int:
    """Sync all 12 required permissive avatar-stage cinema packs from vfx-showcase."""
    vroot = showcase_root / "catalog" / "vignettes"
    if not vroot.is_dir():
        raise FileNotFoundError(f"Missing vfx-showcase vignettes directory: {vroot}")

    specs_by_id: dict[str, tuple[Path, dict[str, Any]]] = {}
    for spec_path in sorted(vroot.rglob("vignette.spec.json")):
        data = json.loads(spec_path.read_text(encoding="utf-8"))
        vid = data.get("vignette_id")
        if isinstance(vid, str):
            specs_by_id[vid] = (spec_path, data)

    packs_dir.mkdir(parents=True, exist_ok=True)
    lock_entries: list[dict[str, Any]] = []
    for vid in REQUIRED_AVATAR_STAGE_VIGNETTES:
        if vid not in specs_by_id:
            raise FileNotFoundError(f"Required vignette {vid} not found under {vroot}")
        spec_path, spec = specs_by_id[vid]
        upstream_rel = spec_path.relative_to(showcase_root).as_posix()
        pack = build_permissive_pack_from_spec(spec, upstream_rel)
        out_name = f"{vid.lower()}.pack.json"
        out_path = packs_dir / out_name
        payload = (json.dumps(pack, indent=2) + "\n").encode("utf-8")
        out_path.write_bytes(payload)
        lock_entries.append(
            {
                "vignette_id": vid,
                "scene_id": pack["scene_id"],
                "pack_group": pack["pack_group"],
                "license_tier": "permissive",
                "local_pack_relpath": f"assets/cinema_packs/{out_name}",
                "vfx_showcase_relpath": upstream_rel,
                "sha256": _sha256_bytes(payload),
            }
        )

    lock_doc = {
        "schema_version": "cinema_packs_registry_lock.v1",
        "rfc_id": "RFC 0114",
        "policy": "permissive_cc0_only",
        "packs": lock_entries,
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
    return len(lock_entries)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Sync & verify RFC 0114 Cinema Packs from vfx-showcase."
    )
    parser.add_argument("--from-showcase", type=Path, default=None)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--showcase-root", type=Path, default=None)
    parser.add_argument("--packs-dir", type=Path, default=None)
    parser.add_argument("--lock-file", type=Path, default=None)
    args = parser.parse_args(argv)

    packs_dir = args.packs_dir.resolve() if args.packs_dir is not None else PACKS_DIR
    if args.lock_file is not None:
        lock_file = args.lock_file.resolve()
    elif args.packs_dir is not None:
        lock_file = packs_dir / "registry_lock.json"
    else:
        lock_file = LOCK_FILE

    if args.from_showcase is not None:
        count = sync_from_showcase(
            args.from_showcase.resolve(), packs_dir=packs_dir, lock_path=lock_file
        )
        print(f"Synced {count} permissive RFC 0114 cinema packs to {packs_dir}")
    if args.verify or args.from_showcase is None:
        errs = verify_lock(
            packs_dir=packs_dir,
            lock_path=lock_file,
            showcase_root=args.showcase_root.resolve() if args.showcase_root else None,
        )
        if errs:
            print(f"FAIL: {len(errs)} cinema pack verification error(s):", file=sys.stderr)
            for err in errs:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(
            f"PASS: Verified {len(REQUIRED_AVATAR_STAGE_VIGNETTES)} SHA-256 locked permissive cinema packs."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
