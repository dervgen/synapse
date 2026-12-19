"""Asset and scenario registries for Synapse-Bench.

Provides :class:`AssetEntry`, :class:`AssetRegistry` for managing
benchmark assets (procedural and external), safe archive extraction,
and :class:`ScenarioRegistry` for scanning and querying the built-in
scenario catalogue.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synapse.bench._external_audit import (
    audit_external_assets as _audit_external_assets,
)
from synapse.bench._external_audit import (
    build_local_search_roots as _build_local_search_roots_impl,
)
from synapse.bench._registry_archive import (
    _BUILTIN_PROCEDURAL as _BUILTIN_PROCEDURAL,
)
from synapse.bench._registry_archive import (
    _PREPARE_FIX_HINT as _PREPARE_FIX_HINT,
)
from synapse.bench._registry_archive import (
    _SUPPORTED_ARCHIVE_SUFFIXES as _SUPPORTED_ARCHIVE_SUFFIXES,
)
from synapse.bench._registry_archive import (
    BUILTIN_EXTERNAL_ASSET_SPECS as BUILTIN_EXTERNAL_ASSET_SPECS,
)
from synapse.bench._registry_archive import (
    DEFAULT_HF_CN_MIRROR_BASE as DEFAULT_HF_CN_MIRROR_BASE,
)
from synapse.bench._registry_archive import (
    DEFAULT_HF_MIRROR_BASE as DEFAULT_HF_MIRROR_BASE,
)
from synapse.bench._registry_archive import (
    STAGED_EXTERNAL_MANIFEST_NAME as STAGED_EXTERNAL_MANIFEST_NAME,
)
from synapse.bench._registry_archive import (
    SUPPORTED_MESH_EXTENSIONS as SUPPORTED_MESH_EXTENSIONS,
)
from synapse.bench._registry_archive import (
    SYNAPSE_ASSET_CACHE as SYNAPSE_ASSET_CACHE,
)
from synapse.bench._registry_archive import (
    ExternalDatasetSpec as ExternalDatasetSpec,
)
from synapse.bench._registry_archive import (
    ScenarioRegistry as ScenarioRegistry,
)
from synapse.bench._registry_archive import (
    _assert_no_symlink_parents as _assert_no_symlink_parents,
)
from synapse.bench._registry_archive import (
    _find_mesh_in_directory as _find_mesh_in_directory,
)
from synapse.bench._registry_archive import (
    _is_archive_path as _is_archive_path,
)
from synapse.bench._registry_archive import (
    _lookup_staged_manifest_entry as _lookup_staged_manifest_entry,
)
from synapse.bench._registry_archive import (
    _lookup_staged_manifest_sha256 as _lookup_staged_manifest_sha256,
)
from synapse.bench._registry_archive import (
    _validate_archive_member_path as _validate_archive_member_path,
)
from synapse.bench._registry_archive import (
    expand_mirror_url as expand_mirror_url,
)
from synapse.bench._registry_archive import (
    filter_stage0_quality as filter_stage0_quality,
)
from synapse.bench._registry_archive import (
    logger as logger,
)
from synapse.bench._registry_archive import (
    normalize_external_mesh as normalize_external_mesh,
)
from synapse.bench._registry_archive import (
    safe_extract_archive as safe_extract_archive,
)
from synapse.bench.scenario import (
    Asset,
    AssetSource,
    validate_external_license,
)
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.io.hashing import sha256_file
from synapse.render_core.procedural import (
    generate_procedural_mesh,
)


@dataclass
class AssetEntry:
    """Descriptor for a benchmark asset.

    Attributes
    ----------
    name:
        Unique asset identifier.
    url:
        Optional remote URL for downloadable glTF / OBJ models or archives.
    sha256:
        Expected SHA-256 hex digest of the downloaded file.
    builtin:
        ``True`` if the asset can be generated from procedural
        geometry without any external download.
    mirror_urls:
        Optional ordered fallback mirror URLs (supports ``${DERVGEN_ASSET_MIRROR}``).
    source:
        Optional external dataset source enum.
    license:
        SPDX license identifier.
    fallback_procedural:
        Procedural primitive name used when ``strict_external=False`` and offline.
    """

    name: str
    url: str | None = None
    sha256: str | None = None
    builtin: bool = False
    mirror_urls: list[str] = field(default_factory=list)
    source: AssetSource | None = None
    license: str = "MIT"
    fallback_procedural: str = ""


class AssetRegistry:
    """Registry for benchmark assets.

    Pre-registers standard geometric primitives, the Humanoid-53 proxy, and the
    10 canonical external benchmark scenario assets. Additional assets can be
    registered at runtime.
    """

    def __init__(self, cache_dir: Path | str | None = None) -> None:
        self._entries: dict[str, AssetEntry] = {}
        self._cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self.last_resolution_meta: dict[str, Any] = {}
        self._register_builtins()

    # ── public API ────────────────────────────────────────────────

    def register(self, entry: AssetEntry) -> None:
        """Register an asset entry."""
        self._entries[entry.name] = entry

    def get(self, name: str) -> AssetEntry:
        """Retrieve an asset entry by canonical name.

        Raises
        ------
        KeyError
            If the asset is not registered.
        """
        if name in self._entries:
            return self._entries[name]
        raise KeyError(f"Asset '{name}' not registered. Available: {sorted(self._entries.keys())}")

    def list_all(self) -> list[AssetEntry]:
        """Return all registered asset entries."""
        return list(self._entries.values())

    def scan_local_corpus(
        self,
        root_dir: Path | str,
        *,
        source: AssetSource | str | None = None,
        extensions: tuple[str, ...] = SUPPORTED_MESH_EXTENSIONS,
        verify_stage0: bool = False,
        register: bool = True,
    ) -> list[dict[str, Any]]:
        """Scan a local external-dataset directory and optionally register assets.

        Raises
        ------
        AssetNotFoundError
            If *root_dir* does not exist or is not a directory.
        """
        root_path = Path(root_dir)
        if not root_path.is_dir():
            raise AssetNotFoundError(
                f"Local external corpus directory does not exist: {root_path}",
                agent_fix_hint="Provide an existing local dataset root directory.",
            )

        src_sub = source.value if isinstance(source, AssetSource) else str(source or "")
        scan_base = (
            root_path / src_sub if (src_sub and (root_path / src_sub).is_dir()) else root_path
        )
        ext_set = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}

        discovered: list[dict[str, Any]] = []
        for file_path in sorted(scan_base.rglob("*")):
            if not file_path.is_file() or file_path.suffix.lower() not in ext_set:
                continue
            sha_hex = self._compute_sha256(file_path)
            asset_id = file_path.stem
            stage0_passed = True
            stage0_reasons: list[str] = []
            if verify_stage0 and file_path.suffix.lower() == ".obj":
                from synapse.render_core.mesh import load_obj

                mesh = load_obj(file_path)
                stage0_passed, stage0_reasons = filter_stage0_quality(mesh.vertices, mesh.faces)

            if register:
                self.register(
                    AssetEntry(
                        name=asset_id,
                        url=None,
                        sha256=sha_hex,
                        builtin=False,
                    )
                )
            discovered.append(
                {
                    "asset_id": asset_id,
                    "source": src_sub or file_path.parent.name,
                    "path": str(file_path),
                    "ext": file_path.suffix.lower(),
                    "sha256": sha_hex,
                    "bytes": int(file_path.stat().st_size),
                    "stage0_passed": stage0_passed,
                    "stage0_reasons": stage0_reasons,
                }
            )
        return discovered

    def _effective_cache_dir(self) -> Path:
        if self._cache_dir is not None:
            return self._cache_dir
        env_cache = os.environ.get("SYNAPSE_ASSET_CACHE")
        if env_cache:
            return Path(env_cache)
        return SYNAPSE_ASSET_CACHE

    def _build_local_search_roots(self, local_root: Path | str | None) -> list[Path]:
        """Build deterministic priority-ordered local external dataset roots."""
        return _build_local_search_roots_impl(
            local_root,
            cache_dir=self._effective_cache_dir(),
            repo_root=Path(__file__).resolve().parents[3],
        )

    def audit_external_assets(
        self,
        *,
        local_root: Path | str | None = None,
        require_pinned_sha256: bool = False,
    ) -> dict[str, Any]:
        """Audit all 10 canonical external benchmark assets without procedural fallback."""
        return _audit_external_assets(
            self,
            BUILTIN_EXTERNAL_ASSET_SPECS,
            local_root=local_root,
            require_pinned_sha256=require_pinned_sha256,
        )

    def _find_local_external(
        self,
        roots: Sequence[Path],
        names: Sequence[str],
        src_sub: str,
    ) -> tuple[Path, Path] | None:
        """Search local roots for a staged external asset; return ``(file_path, base_dir)``."""
        for root in roots:
            if not root.exists():
                continue
            base_dirs: list[Path] = [root]
            if root.name != "external" and (root / "external").is_dir():
                base_dirs.append(root / "external")
            for base in base_dirs:
                for asset_name in names:
                    if src_sub:
                        for ext in SUPPORTED_MESH_EXTENSIONS:
                            cand = base / src_sub / f"{asset_name}{ext}"
                            if cand.is_file():
                                return cand, base
                        nested_dir = base / src_sub / asset_name
                        nested_hit = _find_mesh_in_directory(nested_dir, preferred_name=asset_name)
                        if nested_hit is not None:
                            return nested_hit, base
                    for ext in SUPPORTED_MESH_EXTENSIONS:
                        cand = base / f"{asset_name}{ext}"
                        if cand.is_file():
                            return cand, base
                    flat_nested = base / asset_name
                    flat_hit = _find_mesh_in_directory(flat_nested, preferred_name=asset_name)
                    if flat_hit is not None:
                        return flat_hit, base
        return None

    def resolve(
        self,
        name: str,
        *,
        fallback_procedural: str = "",
        strict_external: bool = False,
        expected_sha256: str = "",
        source: AssetSource | str | None = None,
        local_root: Path | str | None = None,
        url: str | None = None,
        mirror_urls: Sequence[str] | None = None,
        allow_download: bool = False,
        allow_loopback: bool = False,
        require_pinned_sha256: bool = False,
    ) -> Path:
        """Resolve an asset to a local file path.

        Resolution order:
        1. Builtin procedural primitives -> generated/cached OBJ in cache directory.
        2. Local external roots in deterministic priority order:
           ``[local_root, $SYNAPSE_EXTERNAL_DATASETS_DIR, $DERVGEN_OPEN_DATA,
           data/external, data/benchmarks/external]`` (checking both
           ``{root}/{source}/{asset_id}.{obj,glb,ply,stl}`` and
           ``{root}/{source}/{asset_id}/...``). Verifies SHA-256 against
           *expected_sha256* or ``staged_external_manifest.json`` when present.
        3. Remote mirror download (ONLY when ``allow_download=True``) via SSRF-safe
           HTTP with mandatory SHA-256 verification and Zip-Slip/Tar-Slip safe
           archive extraction.
        4. If ``strict_external=True``, raises :class:`AssetNotFoundError` (exit 20).
        5. Otherwise falls back to *fallback_procedural* for offline CI.
        """
        cache_dir = self._effective_cache_dir()
        cache_dir.mkdir(parents=True, exist_ok=True)

        entry = self._entries.get(name)
        effective_source = source if source is not None else (entry.source if entry else None)
        src_sub = (
            effective_source.value
            if isinstance(effective_source, AssetSource)
            else str(effective_source or "")
        )
        self.last_resolution_meta = {
            "asset_id": name,
            "source": src_sub,
            "fallback_used": False,
            "stage0_passed": True,
        }

        # 1. Built-in procedural primitive
        if entry is not None and entry.builtin:
            resolved_builtin = self._resolve_builtin(entry, cache_dir)
            self.last_resolution_meta["resolved_via"] = "builtin_procedural"
            self.last_resolution_meta["resolved_path"] = str(resolved_builtin)
            return resolved_builtin

        effective_sha256 = (
            expected_sha256.strip().lower()
            if expected_sha256
            else (entry.sha256.strip().lower() if entry and entry.sha256 else "")
        )

        # 2. Local external dataset roots (always checked before remote downloads)
        ext_roots = self._build_local_search_roots(local_root)
        search_names = [name]

        local_hit = self._find_local_external(ext_roots, search_names, src_sub)
        if local_hit is not None:
            cand, matched_base = local_hit
            manifest_entry = (
                None
                if effective_sha256
                else _lookup_staged_manifest_entry(matched_base, cand, name, src_sub)
            )
            manifest_sha = manifest_entry[0] if manifest_entry is not None else ""
            manifest_is_pinned = manifest_entry[1] if manifest_entry is not None else False
            check_sha = effective_sha256 or manifest_sha
            has_pinned_sha = bool(effective_sha256) or (bool(manifest_sha) and manifest_is_pinned)
            if require_pinned_sha256 and not has_pinned_sha:
                raise AssetNotFoundError(
                    f"Pinned 64-hex SHA-256 required for local external asset {cand}, "
                    "but no pinned digest was found in expected_sha256 or staged manifest.",
                    agent_fix_hint=_PREPARE_FIX_HINT,
                    details={"asset_id": name, "path": str(cand)},
                )
            if check_sha and not self._verify_sha256(cand, check_sha):
                actual_sha = self._compute_sha256(cand)
                msg = (
                    f"SHA256 mismatch for external asset {cand}: "
                    f"expected {check_sha}, got {actual_sha}."
                )
                if strict_external:
                    raise AssetNotFoundError(
                        msg,
                        agent_fix_hint=_PREPARE_FIX_HINT,
                        details={
                            "asset_id": name,
                            "path": str(cand),
                            "expected_sha256": check_sha,
                            "actual_sha256": actual_sha,
                        },
                    )
                raise ContractValidationError(
                    msg,
                    agent_fix_hint="Re-stage or verify the integrity of the local external asset.",
                )
            self.last_resolution_meta["resolved_via"] = "local_external"
            self.last_resolution_meta["resolved_path"] = str(cand)
            self.last_resolution_meta["sha256_verified"] = bool(has_pinned_sha)
            self.last_resolution_meta["verification_mode"] = (
                "pinned_sha256" if has_pinned_sha else "unpinned_tofu"
            )
            if check_sha:
                self.last_resolution_meta["sha256"] = check_sha
            return cand

        # 3. Remote mirror download when explicitly allowed
        raw_urls: list[str] = []
        if url:
            raw_urls.append(url)
        if mirror_urls:
            raw_urls.extend(mirror_urls)
        if entry is not None:
            if entry.url:
                raw_urls.append(entry.url)
            if entry.mirror_urls:
                raw_urls.extend(entry.mirror_urls)

        candidate_urls: list[str] = []
        seen_urls: set[str] = set()
        for raw_u in raw_urls:
            expanded = expand_mirror_url(raw_u)
            if expanded and expanded not in seen_urls:
                seen_urls.add(expanded)
                candidate_urls.append(expanded)

        if allow_download and candidate_urls:
            download_entry = AssetEntry(
                name=name,
                url=candidate_urls[0],
                sha256=effective_sha256 or None,
                builtin=False,
                mirror_urls=candidate_urls[1:],
                source=effective_source if isinstance(effective_source, AssetSource) else None,
                fallback_procedural=fallback_procedural
                or (entry.fallback_procedural if entry else ""),
            )
            return self._resolve_remote(
                download_entry,
                cache_dir,
                allow_loopback=allow_loopback,
                strict_external=strict_external,
                require_pinned_sha256=require_pinned_sha256,
            )

        # 4. Strict fail-closed gate (Exit 20)
        if strict_external:
            raise AssetNotFoundError(
                f"External asset '{name}' not found locally and strict_external=True "
                f"(allow_download={allow_download}).",
                agent_fix_hint=_PREPARE_FIX_HINT,
                details={
                    "asset_id": name,
                    "source": src_sub,
                    "searched_roots": [str(r) for r in ext_roots],
                },
            )

        # 5. Offline procedural fallback when strict_external=False
        effective_fallback = fallback_procedural or (entry.fallback_procedural if entry else "")
        if effective_fallback and effective_fallback in _BUILTIN_PROCEDURAL:
            self.last_resolution_meta["fallback_used"] = True
            self.last_resolution_meta["resolved_via"] = f"fallback_procedural:{effective_fallback}"
            resolved_fb = self._resolve_builtin(
                AssetEntry(name=effective_fallback, builtin=True), cache_dir
            )
            self.last_resolution_meta["resolved_path"] = str(resolved_fb)
            return resolved_fb

        if name in _BUILTIN_PROCEDURAL:
            return self._resolve_builtin(AssetEntry(name=name, builtin=True), cache_dir)

        if entry is None:
            # Preserves KeyError contract for unknown unregistered IDs.
            self.get(name)

        raise AssetNotFoundError(
            f"Cannot resolve asset '{name}': not found locally and download is disabled.",
            agent_fix_hint=_PREPARE_FIX_HINT,
        )

    def resolve_with_metadata(
        self,
        asset: Asset | str,
        *,
        strict_external: bool = False,
        local_root: Path | str | None = None,
        allow_download: bool = False,
        allow_loopback: bool = False,
        require_pinned_sha256: bool = False,
    ) -> tuple[Path, dict[str, Any]]:
        """Resolve a scenario :class:`Asset` or string ID and return ``(path, metadata)``."""
        if isinstance(asset, Asset):
            validate_external_license(asset.source, asset.license)
            path = self.resolve(
                asset.id,
                fallback_procedural=asset.fallback_procedural,
                strict_external=strict_external,
                expected_sha256=asset.sha256 or "",
                source=asset.source,
                local_root=local_root,
                url=asset.url,
                mirror_urls=asset.mirror_urls,
                allow_download=allow_download,
                allow_loopback=allow_loopback,
                require_pinned_sha256=require_pinned_sha256,
            )
            meta = dict(self.last_resolution_meta)
            meta["license"] = asset.license
            meta["up_axis"] = asset.up_axis
            meta["dataset_category"] = asset.dataset_category
            if asset.url:
                meta["url"] = asset.url
            if asset.mirror_urls:
                meta["mirror_urls"] = list(asset.mirror_urls)
            return path, meta

        path = self.resolve(
            asset,
            strict_external=strict_external,
            local_root=local_root,
            allow_download=allow_download,
            allow_loopback=allow_loopback,
            require_pinned_sha256=require_pinned_sha256,
        )
        return path, dict(self.last_resolution_meta)

    # ── private ───────────────────────────────────────────────────

    def _register_builtins(self) -> None:
        """Pre-register standard procedural primitives and the 10 external scenario assets."""
        for prim in _BUILTIN_PROCEDURAL:
            self._entries[prim] = AssetEntry(
                name=prim,
                builtin=True,
            )
        for asset_id, source, license_id, fallback_proc in BUILTIN_EXTERNAL_ASSET_SPECS:
            rel_path = f"external/{source.value}/{asset_id}.glb"
            self._entries[asset_id] = AssetEntry(
                name=asset_id,
                url=f"{DEFAULT_HF_MIRROR_BASE}/{rel_path}",
                mirror_urls=[
                    f"${{DERVGEN_ASSET_MIRROR}}/{rel_path}",
                    f"{DEFAULT_HF_CN_MIRROR_BASE}/{rel_path}",
                ],
                builtin=False,
                source=source,
                license=license_id,
                fallback_procedural=fallback_proc,
            )

    def _resolve_builtin(
        self,
        entry: AssetEntry,
        cache_dir: Path,
    ) -> Path:
        """Generate a procedural mesh and cache as OBJ."""
        obj_path = cache_dir / f"{entry.name}.obj"
        if obj_path.is_file():
            return obj_path

        if entry.name == "humanoid_53":
            from synapse.render_core.procedural import (
                generate_humanoid_proxy,
            )

            verts, faces, _ = generate_humanoid_proxy()
            lines = [
                "# Synapse-Bench humanoid_53 proxy",
                f"# Vertices: {len(verts)}, Faces: {len(faces)}",
            ]
            for v in verts:
                lines.append(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
            for f in faces:
                lines.append(f"f {f[0] + 1} {f[1] + 1} {f[2] + 1}")
            obj_path.parent.mkdir(parents=True, exist_ok=True)
            obj_path.write_text(
                "\n".join(lines) + "\n",
                encoding="utf-8",
            )
            return obj_path

        if entry.name == "cone":
            mesh = generate_procedural_mesh("cone")
            mesh.save_obj(obj_path)
            return obj_path

        mesh = generate_procedural_mesh(entry.name)
        mesh.save_obj(obj_path)
        return obj_path

    def _resolve_remote(
        self,
        entry: AssetEntry,
        cache_dir: Path,
        *,
        allow_loopback: bool = False,
        strict_external: bool = False,
        require_pinned_sha256: bool = False,
    ) -> Path:
        """Download a remote asset with SSRF guard, SHA-256 check, and safe archive extraction."""
        from synapse.bridge.http_security import safe_urlopen

        pinned_sha = (entry.sha256 or "").strip().lower()
        if require_pinned_sha256 and len(pinned_sha) != 64:
            raise AssetNotFoundError(
                f"Pinned 64-hex SHA-256 required before downloading remote asset '{entry.name}'.",
                agent_fix_hint=_PREPARE_FIX_HINT,
                details={"asset_id": entry.name},
            )

        urls: list[str] = []
        if entry.url:
            urls.append(entry.url)
        urls.extend(entry.mirror_urls)
        if not urls:
            raise AssetNotFoundError(
                f"No remote URLs configured for asset '{entry.name}'.",
                agent_fix_hint=_PREPARE_FIX_HINT,
            )

        last_exc: Exception | None = None
        for cand_url in urls:
            if cand_url.lower().startswith("file://"):
                raise ContractValidationError(
                    f"file:// URLs forbidden in asset registry: {cand_url}",
                    agent_fix_hint="Use http:// or https:// URLs for remote benchmark assets.",
                )

            url_hash = hashlib.sha256(cand_url.encode("utf-8")).hexdigest()[:16]
            raw_filename = cand_url.split("?", 1)[0].rsplit("/", 1)[-1] or f"{entry.name}.glb"
            local_path = cache_dir / f"{url_hash}_{raw_filename}"

            if (
                local_path.is_file()
                and pinned_sha
                and not self._verify_sha256(local_path, pinned_sha)
            ):
                actual_sha = self._compute_sha256(local_path)
                if strict_external:
                    raise AssetNotFoundError(
                        f"SHA256 mismatch for cached remote asset {local_path}: "
                        f"expected {pinned_sha}, got {actual_sha}.",
                        agent_fix_hint=_PREPARE_FIX_HINT,
                        details={
                            "asset_id": entry.name,
                            "path": str(local_path),
                            "expected_sha256": pinned_sha,
                            "actual_sha256": actual_sha,
                        },
                    )
                logger.warning(
                    "SHA256 mismatch for cached %s, re-downloading",
                    local_path,
                )
                local_path.unlink()

            if not local_path.is_file():
                part_path = cache_dir / f".{url_hash}_{raw_filename}.{os.getpid()}.part"
                try:
                    logger.info("Downloading %s -> %s", cand_url, local_path)
                    local_path.parent.mkdir(parents=True, exist_ok=True)
                    with (
                        safe_urlopen(cand_url, timeout=30.0, allow_loopback=allow_loopback) as resp,
                        part_path.open("wb") as f,
                    ):
                        while chunk := resp.read(65536):
                            f.write(chunk)
                except ContractValidationError:
                    with contextlib.suppress(OSError):
                        part_path.unlink()
                    raise
                except Exception as exc:
                    with contextlib.suppress(OSError):
                        part_path.unlink()
                    last_exc = exc
                    continue

                if pinned_sha and not self._verify_sha256(part_path, pinned_sha):
                    actual_sha = self._compute_sha256(part_path)
                    with contextlib.suppress(OSError):
                        part_path.unlink()
                    raise AssetNotFoundError(
                        f"SHA256 mismatch for downloaded asset '{entry.name}' from {cand_url}: "
                        f"expected {pinned_sha}, got {actual_sha}.",
                        agent_fix_hint=_PREPARE_FIX_HINT,
                        details={
                            "asset_id": entry.name,
                            "url": cand_url,
                            "expected_sha256": pinned_sha,
                            "actual_sha256": actual_sha,
                        },
                    )
                os.replace(part_path, local_path)

            resolved_path = local_path
            if _is_archive_path(local_path):
                extract_dir = cache_dir / f"{url_hash}_{entry.name}_extracted"
                safe_extract_archive(local_path, extract_dir)
                mesh_path = _find_mesh_in_directory(extract_dir, preferred_name=entry.name)
                if mesh_path is None:
                    raise AssetNotFoundError(
                        f"Archive {local_path.name} contained no supported mesh file "
                        f"{SUPPORTED_MESH_EXTENSIONS}.",
                        agent_fix_hint="Package at least one .obj/.glb/.ply/.stl mesh inside the archive.",
                    )
                resolved_path = mesh_path

            verified = bool(pinned_sha)
            self.last_resolution_meta["resolved_via"] = "remote_mirror"
            self.last_resolution_meta["resolved_url"] = cand_url
            self.last_resolution_meta["resolved_path"] = str(resolved_path)
            self.last_resolution_meta["fallback_used"] = False
            self.last_resolution_meta["sha256_verified"] = verified
            self.last_resolution_meta["verification_mode"] = (
                "pinned_sha256" if verified else "unpinned_tofu"
            )
            if verified:
                self.last_resolution_meta["sha256"] = pinned_sha
            return resolved_path

        if not strict_external:
            fallback_name = entry.fallback_procedural
            if fallback_name in _BUILTIN_PROCEDURAL:
                logger.warning(
                    "Download failed for %s, falling back to procedural %s: %s",
                    entry.name,
                    fallback_name,
                    last_exc,
                )
                self.last_resolution_meta["fallback_used"] = True
                self.last_resolution_meta["resolved_via"] = f"fallback_procedural:{fallback_name}"
                return self._resolve_builtin(
                    AssetEntry(name=fallback_name, builtin=True), cache_dir
                )

        raise AssetNotFoundError(
            f"Cannot download asset '{entry.name}' from mirror(s) {urls}: {last_exc}",
            agent_fix_hint=_PREPARE_FIX_HINT,
            details={"asset_id": entry.name, "urls": urls},
        ) from last_exc

    @staticmethod
    def _compute_sha256(path: Path) -> str:
        return sha256_file(path)

    @classmethod
    def _verify_sha256(cls, path: Path, expected: str) -> bool:
        """Verify SHA-256 digest of a file (case-insensitive hex comparison)."""
        return cls._compute_sha256(path).lower() == expected.strip().lower()
