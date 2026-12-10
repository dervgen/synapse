"""Prepare RFC 0063 Benchmark Assets for Local Dev, CI, and Google Colab.

Implements the multi-store data staging specification aligned with:
- ``all-overview/architecture/resources.md`` (Local NAS / DERVGEN_OPEN_DATA / Google Drive SSOT)
- ``all-overview/rfcs/0062-lightweight-asset-distribution-and-dual-track-fallback.md`` (L-Asset)
- ``workenv/google-colab/benchmarks.json`` (RFC 0063 Benchmark Dataset Registry)

Supported Sources:
1. Local Workstation Fast-Path: Stages canonical scans, Objaverse GLBs, Poly Haven
   PBR objects, and Mixamo character animations from ``DERVGEN_OPEN_DATA`` or ``--source-root``.
2. Cloud / Colab / Linux Fallback: Downloads standardized starter suite from Hugging Face
   and GitHub raw repositories with SHA-256 integrity validation.
3. Procedural Synthetic Smoke Mode: If local/remote data is absent and ``--allow-synthetic-smoke``
   is explicitly requested, generates canonical calibration geometry for smoke tests.

Safety Contract:
- Resolves relative paths strictly against ``--target-dir`` to prevent ``ValueError`` on
  external / Colab mounts (/content/datasets/...).
- Writes output manifest to ``<target-dir>/staged_manifest.json`` by default, preventing
  accidental overwrite of repository-controlled ``data/manifests/benchmark_assets_manifest.json``.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
from pathlib import Path
from typing import Any

from synapse.bench._staging.local_staging import (
    _calc_rel_path,
    _ensure_dir,
    _sha256_file,
)
from synapse.bench._staging.remote_staging import (
    _fetch_optional_mirror_manifest,
    _find_staged_external_file,
    _is_loopback_url,
)
from synapse.errors import AssetNotFoundError, ContractValidationError

logger = logging.getLogger(__name__)


def stage_external_scenarios(
    dataset: str,
    output_dir: Path,
    *,
    mirror_base_url: str | None = None,
    source_root: Path | None = None,
    verify_only: bool = False,
    force: bool = False,
    manifest_out: Path | None = None,
    allow_loopback: bool | None = None,
    require_pinned_sha256: bool = False,
    verbose: bool = True,
) -> dict[str, Any]:
    """Deterministically stage or verify the 10 Synapse-Bench external scenario assets.

    Stages assets into ``<output_dir>/external/{source}/{asset_id}.{obj,glb,...}``
    (100% aligned with :class:`synapse.bench.registry.AssetRegistry`) and writes
    ``<output_dir>/external/staged_external_manifest.json`` with per-file SHA-256 digests.

    When ``verify_only=True``, runs strictly read-only integrity checks without
    modifying files or hashes, raising :class:`AssetNotFoundError` (exit 20) on
    any missing asset, missing digest, or 1-byte tamper.
    """
    from synapse.bench.registry import (
        STAGED_EXTERNAL_MANIFEST_NAME,
        SUPPORTED_MESH_EXTENSIONS,
        _find_mesh_in_directory,
        _is_archive_path,
        expand_mirror_url,
        safe_extract_archive,
    )
    from synapse.bench.scenario import EXTERNAL_ASSET_SOURCES, list_scenarios
    from synapse.bridge.http_security import safe_urlopen

    dataset_norm = (dataset or "all").strip().lower()
    valid_datasets = {"gso", "abo", "omniobject3d", "thingi10k", "all"}
    if dataset_norm not in valid_datasets:
        raise ContractValidationError(
            f"Unsupported external dataset filter {dataset!r}; expected one of {sorted(valid_datasets)}.",
            agent_fix_hint="Pass --dataset {gso,abo,omniobject3d,thingi10k,all}.",
        )

    ext_scenarios = [
        s
        for s in list_scenarios()
        if s.asset.source in EXTERNAL_ASSET_SOURCES
        and (dataset_norm == "all" or s.asset.source.value == dataset_norm)
    ]
    if not ext_scenarios:
        raise AssetNotFoundError(
            f"No external scenarios matched --dataset {dataset_norm!r}.",
            agent_fix_hint="Verify built-in scenario JSON files under python/synapse/bench/scenarios/.",
        )

    output_dir_resolved = Path(output_dir).resolve()
    external_root = output_dir_resolved / "external"
    canonical_manifest_path = external_root / STAGED_EXTERNAL_MANIFEST_NAME
    active_manifest_path = manifest_out.resolve() if manifest_out else canonical_manifest_path

    # Load existing manifest index if present
    existing_manifest_entries: dict[tuple[str, str], dict[str, Any]] = {}
    read_manifest_path = (
        active_manifest_path if active_manifest_path.is_file() else canonical_manifest_path
    )
    if read_manifest_path.is_file():
        try:
            existing_payload = json.loads(read_manifest_path.read_text(encoding="utf-8"))
            for item in existing_payload.get("assets", []):
                if isinstance(item, dict) and item.get("source") and item.get("asset_id"):
                    existing_manifest_entries[(str(item["source"]), str(item["asset_id"]))] = item
        except (OSError, ValueError) as exc:
            if verify_only:
                raise AssetNotFoundError(
                    f"Corrupt or unreadable external manifest at {read_manifest_path}: {exc}",
                    agent_fix_hint="Re-stage external assets with scripts/prepare_benchmark_assets.py --dataset all.",
                ) from exc

    # ── Read-only --verify mode ───────────────────────────────────
    if verify_only:
        verified_records: list[dict[str, Any]] = []
        failures: list[str] = []
        for s in ext_scenarios:
            src_val = s.asset.source.value
            asset_id = s.asset.id
            m_entry = existing_manifest_entries.get((src_val, asset_id), {})
            m_rel = str(m_entry.get("relative_path", ""))
            staged_file = _find_staged_external_file(
                external_root, src_val, asset_id, manifest_relpath=m_rel
            )
            if staged_file is None or not staged_file.is_file():
                failures.append(f"MISSING {src_val}/{asset_id} under {external_root}")
                continue

            actual_sha = _sha256_file(staged_file).lower()
            scenario_sha = (s.asset.sha256 or "").strip().lower()
            manifest_sha = str(m_entry.get("sha256", "")).strip().lower()

            if scenario_sha and manifest_sha and scenario_sha != manifest_sha:
                failures.append(
                    f"SHA256_CONFLICT {src_val}/{asset_id}: scenario={scenario_sha} vs manifest={manifest_sha}"
                )
                continue

            expected_sha = scenario_sha or manifest_sha
            if len(expected_sha) != 64:
                failures.append(
                    f"MISSING_SHA256 {src_val}/{asset_id}: no pinned 64-hex SHA-256 in scenario or {canonical_manifest_path.name}"
                )
                continue

            m_is_tofu = (
                m_entry.get("sha256_verified") is False
                or m_entry.get("verification_mode") == "unpinned_tofu"
            )
            is_pinned_record = bool(scenario_sha) or not m_is_tofu
            if require_pinned_sha256 and not is_pinned_record:
                failures.append(
                    f"UNPINNED_TOFU {src_val}/{asset_id}: staged manifest entry was recorded via "
                    "unpinned TOFU without a pinned SHA-256"
                )
                continue

            if actual_sha != expected_sha:
                failures.append(
                    f"SHA256_MISMATCH {src_val}/{asset_id} ({staged_file.name}): "
                    f"expected {expected_sha}, got {actual_sha}"
                )
                continue

            verified_records.append(
                {
                    "scenario_id": s.id,
                    "source": src_val,
                    "asset_id": asset_id,
                    "license": s.asset.license,
                    "relative_path": _calc_rel_path(staged_file, external_root),
                    "size_bytes": staged_file.stat().st_size,
                    "sha256": actual_sha,
                    "sha256_verified": is_pinned_record,
                    "verification_mode": "pinned_sha256" if is_pinned_record else "unpinned_tofu",
                }
            )

        if failures:
            raise AssetNotFoundError(
                f"External asset verification failed ({len(failures)}/{len(ext_scenarios)}): "
                + "; ".join(failures[:5]),
                agent_fix_hint=(
                    "Re-stage external assets via: "
                    "python scripts/prepare_benchmark_assets.py --dataset all --mirror-url <mirror> --output-dir <dir>"
                ),
                details={"failures": failures, "external_root": str(external_root)},
            )

        return {
            "version": "1.0.0",
            "rfc": "RFC-0063",
            "mode": "verify",
            "dataset": dataset_norm,
            "external_root": str(external_root),
            "manifest": str(read_manifest_path),
            "verified_count": len(verified_records),
            "total_expected": len(ext_scenarios),
            "assets": verified_records,
        }

    # ── Staging mode ──────────────────────────────────────────────
    _ensure_dir(external_root)
    effective_allow_loopback = (
        allow_loopback
        if allow_loopback is not None
        else bool(mirror_base_url and _is_loopback_url(mirror_base_url))
    )

    mirror_sha_map: dict[str, str] = {}
    mirror_path_map: dict[str, str] = {}
    if mirror_base_url:
        mirror_sha_map, mirror_path_map = _fetch_optional_mirror_manifest(
            mirror_base_url, allow_loopback=effective_allow_loopback
        )

    staged_records: list[dict[str, Any]] = []
    for s in ext_scenarios:
        src_val = s.asset.source.value
        asset_id = s.asset.id
        dest_src_dir = _ensure_dir(external_root / src_val)
        pinned_sha = (
            (s.asset.sha256 or "").strip().lower()
            or mirror_sha_map.get(f"{src_val}/{asset_id}", "")
            or mirror_sha_map.get(asset_id, "")
        )
        if require_pinned_sha256 and len(pinned_sha) != 64:
            raise AssetNotFoundError(
                f"Pinned 64-hex SHA-256 required for '{src_val}/{asset_id}', "
                "but none was found in scenario JSON or mirror manifest.",
                agent_fix_hint=(
                    "Pin a 64-hex sha256 in the scenario JSON or serve external/manifest.json "
                    "with sha256 digests on the mirror before running with --require-pinned-sha256."
                ),
                details={"asset_id": asset_id, "source": src_val},
            )

        staged_path: Path | None = None
        staged_from = ""
        verified_against_pin = False

        # Step A: Reuse already-staged file when not --force and integrity holds
        if not force:
            existing_file = _find_staged_external_file(external_root, src_val, asset_id)
            if existing_file is not None and existing_file.is_file():
                existing_sha = _sha256_file(existing_file).lower()
                if not pinned_sha or existing_sha == pinned_sha:
                    staged_path = existing_file
                    staged_from = "local_cache"
                    verified_against_pin = bool(pinned_sha) and existing_sha == pinned_sha

        # Step B: Copy from local source_root if available
        if staged_path is None and source_root is not None and source_root.is_dir():
            local_candidates: list[Path] = []
            for base in (source_root / "external", source_root):
                for ext in SUPPORTED_MESH_EXTENSIONS:
                    local_candidates.append(base / src_val / f"{asset_id}{ext}")
                    local_candidates.append(base / f"{asset_id}{ext}")
            for src_cand in local_candidates:
                if src_cand.is_file():
                    cand_sha = _sha256_file(src_cand).lower()
                    if pinned_sha and cand_sha != pinned_sha:
                        raise AssetNotFoundError(
                            f"SHA256 mismatch for local source asset {src_cand}: "
                            f"expected {pinned_sha}, got {cand_sha}.",
                            agent_fix_hint="Verify local source_root asset integrity before staging.",
                        )
                    dst_file = dest_src_dir / f"{asset_id}{src_cand.suffix.lower()}"
                    shutil.copy2(src_cand, dst_file)
                    staged_path = dst_file
                    staged_from = f"local_source:{src_cand}"
                    verified_against_pin = bool(pinned_sha)
                    break

        # Step C: Download from explicit mirror_base_url or scenario URL / mirror_urls
        if staged_path is None:
            candidate_urls: list[str] = []
            if mirror_base_url:
                base_u = mirror_base_url.strip().rstrip("/")
                mapped_rel = mirror_path_map.get(f"{src_val}/{asset_id}") or mirror_path_map.get(
                    asset_id
                )
                if mapped_rel:
                    if mapped_rel.startswith("external/"):
                        candidate_urls.append(f"{base_u}/{mapped_rel}")
                    else:
                        candidate_urls.append(f"{base_u}/external/{mapped_rel}")
                        candidate_urls.append(f"{base_u}/{mapped_rel}")
                for ext in (".glb", ".obj", ".ply", ".stl", ".zip", ".tar.gz"):
                    candidate_urls.append(f"{base_u}/external/{src_val}/{asset_id}{ext}")
                for ext in (".glb", ".obj"):
                    candidate_urls.append(f"{base_u}/{src_val}/{asset_id}{ext}")
            else:
                raw_urls: list[str] = []
                if s.asset.url:
                    raw_urls.append(s.asset.url)
                raw_urls.extend(s.asset.mirror_urls)
                for raw_u in raw_urls:
                    exp = expand_mirror_url(raw_u)
                    if exp:
                        candidate_urls.append(exp)

            # Deduplicate preserving order
            dedup_urls: list[str] = []
            seen_u: set[str] = set()
            for u in candidate_urls:
                if u not in seen_u:
                    seen_u.add(u)
                    dedup_urls.append(u)

            last_dl_err: Exception | None = None
            for cand_url in dedup_urls:
                if cand_url.lower().startswith("file://"):
                    raise ContractValidationError(
                        f"file:// URLs are forbidden when staging external assets: {cand_url}",
                        agent_fix_hint="Use --source-root for local directories or http(s):// for mirrors.",
                    )
                url_path_name = cand_url.split("?", 1)[0].rsplit("/", 1)[-1]
                suffix = Path(url_path_name).suffix.lower() or ".glb"
                if url_path_name.lower().endswith(".tar.gz"):
                    suffix = ".tar.gz"
                part_file = dest_src_dir / f".{asset_id}{suffix}.{os.getpid()}.part"
                try:
                    with (
                        safe_urlopen(
                            cand_url,
                            timeout=30.0,
                            allow_loopback=effective_allow_loopback,
                        ) as resp,
                        part_file.open("wb") as out_f,
                    ):
                        while chunk := resp.read(65536):
                            out_f.write(chunk)
                except ContractValidationError:
                    with contextlib.suppress(OSError):
                        part_file.unlink()
                    raise
                except Exception as exc:
                    with contextlib.suppress(OSError):
                        part_file.unlink()
                    last_dl_err = exc
                    continue

                dl_sha = _sha256_file(part_file).lower()
                if pinned_sha and dl_sha != pinned_sha:
                    with contextlib.suppress(OSError):
                        part_file.unlink()
                    raise AssetNotFoundError(
                        f"SHA256 mismatch while downloading {src_val}/{asset_id} from {cand_url}: "
                        f"expected {pinned_sha}, got {dl_sha}.",
                        agent_fix_hint="Verify mirror payload integrity and re-run prepare_benchmark_assets.py.",
                        details={
                            "asset_id": asset_id,
                            "url": cand_url,
                            "expected_sha256": pinned_sha,
                            "actual_sha256": dl_sha,
                        },
                    )

                final_dl = dest_src_dir / f"{asset_id}{suffix}"
                os.replace(part_file, final_dl)
                if _is_archive_path(final_dl):
                    extract_dir = dest_src_dir / asset_id
                    safe_extract_archive(final_dl, extract_dir)
                    extracted_mesh = _find_mesh_in_directory(extract_dir, preferred_name=asset_id)
                    if extracted_mesh is None:
                        raise AssetNotFoundError(
                            f"Downloaded archive for {src_val}/{asset_id} contained no supported mesh.",
                            agent_fix_hint="Ensure archive includes an .obj/.glb/.ply/.stl mesh.",
                        )
                    staged_path = extracted_mesh
                else:
                    staged_path = final_dl
                staged_from = cand_url
                verified_against_pin = bool(pinned_sha)
                break

            if staged_path is None:
                raise AssetNotFoundError(
                    f"Failed to stage external asset '{src_val}/{asset_id}' from {len(dedup_urls)} "
                    f"candidate URL(s): {last_dl_err}",
                    agent_fix_hint=(
                        "Provide --mirror-url <mirror> or --source-root <dir>, or set "
                        "DERVGEN_ASSET_MIRROR to a reachable mirror."
                    ),
                    details={"asset_id": asset_id, "source": src_val},
                ) from last_dl_err

        final_sha = _sha256_file(staged_path).lower()
        rec: dict[str, Any] = {
            "scenario_id": s.id,
            "source": src_val,
            "asset_id": asset_id,
            "license": s.asset.license,
            "dataset_category": s.asset.dataset_category,
            "up_axis": s.asset.up_axis,
            "relative_path": _calc_rel_path(staged_path, external_root),
            "size_bytes": staged_path.stat().st_size,
            "sha256": final_sha,
            "sha256_verified": bool(verified_against_pin),
            "verification_mode": "pinned_sha256" if verified_against_pin else "unpinned_tofu",
            "staged_from": staged_from,
        }
        staged_records.append(rec)
        existing_manifest_entries[(src_val, asset_id)] = rec
        if verbose:
            logger.info(
                "%s",
                f"  [External/{src_val}] Staged {asset_id} -> {rec['relative_path']} "
                f"({rec['size_bytes']} B, sha256={final_sha[:12]}...)",
            )

    merged_assets = [existing_manifest_entries[k] for k in sorted(existing_manifest_entries.keys())]
    manifest_payload: dict[str, Any] = {
        "version": "1.0.0",
        "rfc": "RFC-0063",
        "mode": "stage",
        "dataset": dataset_norm,
        "external_root": str(external_root),
        "staged_count": len(staged_records),
        "total_assets": len(merged_assets),
        "assets": merged_assets,
    }
    serialized = json.dumps(manifest_payload, indent=2, ensure_ascii=False)
    canonical_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    canonical_manifest_path.write_text(serialized, encoding="utf-8")
    if active_manifest_path != canonical_manifest_path:
        active_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        active_manifest_path.write_text(serialized, encoding="utf-8")

    return {
        **manifest_payload,
        "manifest": str(active_manifest_path),
    }
