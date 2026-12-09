"""External benchmark asset search-root resolution and fail-closed staging audit (PR-M95-06)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synapse.errors import AssetNotFoundError, ContractValidationError


def build_local_search_roots(
    local_root: Path | str | None,
    *,
    cache_dir: Path,
    repo_root: Path,
) -> list[Path]:
    """Build deterministic priority-ordered local external dataset roots."""
    raw_roots: list[Path] = []
    if local_root is not None:
        local_root_path = Path(local_root)
        if not local_root_path.is_dir():
            raise AssetNotFoundError(
                f"Explicit local_root directory not found: {local_root_path}",
                agent_fix_hint="Pass an existing directory to local_root.",
            )
        raw_roots.append(local_root_path)

    for env_key in ("SYNAPSE_EXTERNAL_DATASETS_DIR", "DERVGEN_OPEN_DATA"):
        env_val = os.environ.get(env_key)
        if env_val:
            raw_roots.append(Path(env_val))

    raw_roots.extend(
        [
            cache_dir / "external",
            repo_root / "data" / "external",
            repo_root / "data" / "benchmarks" / "external",
            repo_root / "data" / "fixtures" / "external",
            repo_root / "data" / "datasets" / "external",
        ]
    )

    deduped: list[Path] = []
    seen: set[str] = set()
    for root in raw_roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            deduped.append(root)
    return deduped


def audit_external_assets(
    registry: Any,
    specs: Sequence[tuple[str, Any, str, str]],
    *,
    local_root: Path | str | None = None,
    require_pinned_sha256: bool = False,
) -> dict[str, Any]:
    """Audit all canonical external assets strictly (fail-closed; zero procedural fallback)."""
    searched_roots = [str(p) for p in registry._build_local_search_roots(local_root)]
    entries: list[dict[str, Any]] = []
    missing_ids: list[str] = []

    for asset_id, source, license_id, _fallback_proc in specs:
        src_val = source.value if hasattr(source, "value") else str(source)
        try:
            resolved_path, meta = registry.resolve_with_metadata(
                asset_id,
                strict_external=True,
                local_root=local_root,
                allow_download=False,
                require_pinned_sha256=require_pinned_sha256,
            )
            entries.append(
                {
                    "asset_id": asset_id,
                    "source": src_val,
                    "license": license_id,
                    "staged": True,
                    "fallback_used": bool(meta.get("fallback_used", False)),
                    "resolved_path": str(resolved_path),
                    "verification_mode": str(meta.get("verification_mode", "unpinned_tofu")),
                    "sha256": str(meta.get("sha256", "")),
                }
            )
        except (AssetNotFoundError, ContractValidationError) as exc:
            missing_ids.append(asset_id)
            entries.append(
                {
                    "asset_id": asset_id,
                    "source": src_val,
                    "license": license_id,
                    "staged": False,
                    "fallback_used": False,
                    "error": str(exc),
                }
            )

    resolved_count = len(specs) - len(missing_ids)
    return {
        "schema_version": "external_asset_audit_v1",
        "total_count": len(specs),
        "resolved_count": resolved_count,
        "missing_count": len(missing_ids),
        "all_staged": len(missing_ids) == 0,
        "missing_ids": missing_ids,
        "searched_roots": searched_roots,
        "assets": entries,
    }
