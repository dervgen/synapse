"""Unified ingestion pipeline for 6 external 3D/4D open-license datasets (SYN-RFC-0070 M69).

Reuses :class:`synapse.bench.registry.AssetRegistry`, :class:`ExternalDatasetSpec`,
Stage 0 topology filters, Z-up/Y-up unit-sphere normalization, and permissive license
validation across:
  1. Objaverse / Objaverse-XL (``AssetSource.OBJAVERSE``)
  2. Google Scanned Objects (``AssetSource.GSO``)
  3. Amazon Berkeley Objects (``AssetSource.ABO``)
  4. OmniObject3D (``AssetSource.OMNIOBJECT3D``)
  5. Thingi10K (``AssetSource.THINGI10K``)
  6. Tanks & Temples (``AssetSource.TANKS_AND_TEMPLES``)
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from synapse.bench.registry import (
    AssetRegistry,
    ExternalDatasetSpec,
    filter_stage0_quality,
    normalize_external_mesh,
)
from synapse.bench.scenario import (
    Asset,
    AssetSource,
    validate_external_license,
)
from synapse.errors import AssetNotFoundError, QualityGateError
from synapse.models.spdx import assert_anti_distillation_policy
from synapse.observability import get_probe
from synapse.render_core.mesh import load_obj

__all__ = [
    "EXTERNAL_CORPUS_CATALOG",
    "SCENARIO_EXTERNAL_ID_ALIASES",
    "CorpusIngestionResult",
    "CorpusProvenanceRecord",
    "ExternalCorpusIngestor",
    "list_supported_external_sources",
    "resolve_canonical_external_asset_id",
]

DATASET_ATTRIBUTIONS: dict[AssetSource, str] = {
    AssetSource.OBJAVERSE: "Objaverse-XL / AllenAI (CC-BY-4.0 / ODC-By)",
    AssetSource.GSO: "Google Scanned Objects (CC-BY-4.0)",
    AssetSource.ABO: "Amazon Berkeley Objects (CC-BY-4.0)",
    AssetSource.OMNIOBJECT3D: "OmniObject3D (CC-BY-4.0)",
    AssetSource.THINGI10K: "Thingi10K (CC0-1.0 / MIT)",
    AssetSource.TANKS_AND_TEMPLES: "Tanks and Temples Benchmark (CC-BY-4.0)",
}

# Canonical mapping from Synapse-Bench external scenario IDs (and legacy M69 IDs)
# to the 10 canonical external asset IDs so ExternalCorpusIngestor and Synapse-Bench
# resolve the exact same staged cache directory.
SCENARIO_EXTERNAL_ID_ALIASES: dict[str, str] = {
    # 10 canonical Synapse-Bench scenario IDs -> canonical asset IDs
    "t1_ext_gso_ceramic_mug": "gso_ceramic_mug",
    "t2_ext_gso_sneaker_orbit": "gso_sneaker_scan",
    "t2_ext_gso_toy_truck": "gso_toy_truck",
    "t2_ext_abo_metal_lamp": "abo_metal_lamp",
    "t2_ext_abo_wooden_chair": "abo_wooden_chair",
    "t3_ext_abo_fabric_sofa": "abo_fabric_sofa",
    "t2_ext_omni_scanned_fruit": "omni_scanned_fruit",
    "t3_ext_omni_plush_bear": "omni_plush_bear",
    "t3_ext_thingi10k_gear_mechanism": "thingi10k_gear",
    "t4_ext_thingi10k_lattice_stress": "thingi10k_lattice",
    # Legacy M69 training corpus IDs -> canonical asset IDs
    "abo_armchair_frame": "abo_wooden_chair",
    "abo_table_lamp": "abo_metal_lamp",
    "omni_sculpted_vase": "omni_plush_bear",
    "omni_apple_scan": "omni_scanned_fruit",
    "thingi_mechanical_gear": "thingi10k_gear",
    "thingi_bracket_mount": "thingi10k_lattice",
}


def resolve_canonical_external_asset_id(asset_or_scenario_id: str) -> str:
    """Resolve a Synapse-Bench scenario ID or legacy corpus ID to its canonical asset ID."""
    return SCENARIO_EXTERNAL_ID_ALIASES.get(asset_or_scenario_id, asset_or_scenario_id)


EXTERNAL_CORPUS_CATALOG: dict[AssetSource, tuple[ExternalDatasetSpec, ...]] = {
    AssetSource.OBJAVERSE: (
        ExternalDatasetSpec(
            source=AssetSource.OBJAVERSE,
            asset_id="objaverse_character_knight",
            license="CC-BY-4.0",
            dataset_category="characters",
            fallback_procedural="humanoid_53",
            up_axis="Y",
            require_watertight=False,
        ),
        ExternalDatasetSpec(
            source=AssetSource.OBJAVERSE,
            asset_id="objaverse_prop_lantern",
            license="CC-BY-4.0",
            dataset_category="props",
            fallback_procedural="cylinder",
            up_axis="Y",
            require_watertight=True,
        ),
    ),
    AssetSource.GSO: (
        ExternalDatasetSpec(
            source=AssetSource.GSO,
            asset_id="gso_ceramic_mug",
            license="CC-BY-4.0",
            dataset_category="household",
            fallback_procedural="cylinder",
            up_axis="Z",
            require_watertight=True,
        ),
        ExternalDatasetSpec(
            source=AssetSource.GSO,
            asset_id="gso_sneaker_scan",
            license="CC-BY-4.0",
            dataset_category="footwear",
            fallback_procedural="cube",
            up_axis="Z",
            require_watertight=True,
        ),
        ExternalDatasetSpec(
            source=AssetSource.GSO,
            asset_id="gso_toy_truck",
            license="CC-BY-4.0",
            dataset_category="toys",
            fallback_procedural="cube",
            up_axis="Z",
            require_watertight=True,
        ),
    ),
    AssetSource.ABO: (
        ExternalDatasetSpec(
            source=AssetSource.ABO,
            asset_id="abo_metal_lamp",
            license="CC-BY-4.0",
            dataset_category="lighting",
            fallback_procedural="cone",
            up_axis="Y",
            require_watertight=True,
        ),
        ExternalDatasetSpec(
            source=AssetSource.ABO,
            asset_id="abo_wooden_chair",
            license="CC-BY-4.0",
            dataset_category="furniture",
            fallback_procedural="cube",
            up_axis="Y",
            require_watertight=True,
        ),
        ExternalDatasetSpec(
            source=AssetSource.ABO,
            asset_id="abo_fabric_sofa",
            license="CC-BY-4.0",
            dataset_category="furniture",
            fallback_procedural="cube",
            up_axis="Y",
            require_watertight=True,
        ),
    ),
    AssetSource.OMNIOBJECT3D: (
        ExternalDatasetSpec(
            source=AssetSource.OMNIOBJECT3D,
            asset_id="omni_scanned_fruit",
            license="CC-BY-4.0",
            dataset_category="food",
            fallback_procedural="sphere",
            up_axis="Z",
            require_watertight=True,
        ),
        ExternalDatasetSpec(
            source=AssetSource.OMNIOBJECT3D,
            asset_id="omni_plush_bear",
            license="CC-BY-4.0",
            dataset_category="toys",
            fallback_procedural="sphere",
            up_axis="Z",
            require_watertight=True,
        ),
    ),
    AssetSource.THINGI10K: (
        ExternalDatasetSpec(
            source=AssetSource.THINGI10K,
            asset_id="thingi10k_gear",
            license="CC0-1.0",
            dataset_category="mechanical",
            fallback_procedural="torus",
            up_axis="Z",
            require_watertight=True,
        ),
        ExternalDatasetSpec(
            source=AssetSource.THINGI10K,
            asset_id="thingi10k_lattice",
            license="MIT",
            dataset_category="lattice",
            fallback_procedural="torus",
            up_axis="Z",
            require_watertight=True,
        ),
    ),
    AssetSource.TANKS_AND_TEMPLES: (
        ExternalDatasetSpec(
            source=AssetSource.TANKS_AND_TEMPLES,
            asset_id="tnt_sculpture_plinth",
            license="CC-BY-4.0",
            dataset_category="outdoor_scene",
            fallback_procedural="cube",
            up_axis="Y",
            require_watertight=False,
        ),
        ExternalDatasetSpec(
            source=AssetSource.TANKS_AND_TEMPLES,
            asset_id="tnt_temple_column",
            license="CC-BY-4.0",
            dataset_category="architecture",
            fallback_procedural="cylinder",
            up_axis="Y",
            require_watertight=True,
        ),
    ),
}


def list_supported_external_sources() -> tuple[AssetSource, ...]:
    """Return all 6 supported external 3D/4D corpus sources in deterministic order."""
    return tuple(EXTERNAL_CORPUS_CATALOG.keys())


def _file_sha256(path: Path) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            sha.update(chunk)
    return sha.hexdigest()


class CorpusProvenanceRecord(BaseModel):
    """Provenance, geometry validation, and license tracking record for one ingested asset."""

    asset_id: str
    source: str
    resolved_path: str
    sha256: str
    license: str
    attribution: str = ""
    dataset_category: str = ""
    fallback_used: bool = False
    stage0_passed: bool = True
    stage0_reasons: list[str] = Field(default_factory=list)
    vertex_count: int = Field(default=0, ge=0)
    face_count: int = Field(default=0, ge=0)
    up_axis: str = "Y"
    normalized_target_radius: float = Field(default=1.0, gt=0.0)


class CorpusIngestionResult(BaseModel):
    """Summary report returned by :class:`ExternalCorpusIngestor`."""

    dataset_source: str
    total_requested: int = Field(default=0, ge=0)
    ingested_count: int = Field(default=0, ge=0)
    rejected_count: int = Field(default=0, ge=0)
    fallback_count: int = Field(default=0, ge=0)
    records: list[CorpusProvenanceRecord] = Field(default_factory=list)
    rejected_assets: list[dict[str, Any]] = Field(default_factory=list)


class ExternalCorpusIngestor:
    """Unified multi-dataset 3D asset corpus ingestor reusing :class:`AssetRegistry`."""

    def __init__(self, registry: AssetRegistry | None = None) -> None:
        self.registry = registry or AssetRegistry()

    def ingest_from_specs(
        self,
        specs: Sequence[ExternalDatasetSpec],
        *,
        local_root: Path | str | None = None,
        strict_external: bool = False,
        allow_fallback: bool = True,
        normalize: bool = True,
        min_faces: int = 4,
        require_non_empty: bool = False,
        dataset_label: str = "custom",
    ) -> CorpusIngestionResult:
        """Validate licenses, resolve local/fallback meshes, run Stage 0 checks, and normalize."""
        if local_root is not None and not Path(local_root).is_dir():
            raise AssetNotFoundError(
                f"External corpus local_root directory not found: {local_root}",
                agent_fix_hint="Provide an existing local dataset root directory or omit local_root.",
            )

        records: list[CorpusProvenanceRecord] = []
        rejected: list[dict[str, Any]] = []
        fallback_count = 0

        for spec in specs:
            assert_anti_distillation_policy(
                license_spdx=spec.license,
                source_model_id=spec.asset_id,
                context=f"ExternalCorpusIngestor.ingest_from_specs({spec.asset_id})",
            )
            validate_external_license(spec.source, spec.license)
            canonical_id = resolve_canonical_external_asset_id(spec.asset_id)
            asset_obj = Asset(
                source=spec.source,
                id=canonical_id,
                sha256=spec.sha256 or None,
                license=spec.license,
                dataset_category=spec.dataset_category,
                fallback_procedural=spec.fallback_procedural if allow_fallback else "",
                up_axis="Z" if spec.up_axis.upper() == "Z" else "Y",
            )
            try:
                resolved_path, meta = self.registry.resolve_with_metadata(
                    asset_obj,
                    strict_external=strict_external or (not allow_fallback),
                    local_root=local_root,
                )
            except AssetNotFoundError:
                raise

            fallback_used = bool(meta.get("fallback_used", False))
            if not allow_fallback and fallback_used:
                raise AssetNotFoundError(
                    f"External asset '{spec.asset_id}' fell back to procedural with allow_fallback=False.",
                    agent_fix_hint="Stage the external asset file in local_root.",
                )

            v_count = 0
            f_count = 0
            stage0_passed = True
            stage0_reasons: list[str] = []

            if resolved_path.suffix.lower() == ".obj":
                mesh = load_obj(resolved_path)
                stage0_passed, stage0_reasons = filter_stage0_quality(
                    mesh.vertices,
                    mesh.faces,
                    min_faces=min_faces,
                    require_manifold=False,
                    require_watertight=False if fallback_used else spec.require_watertight,
                )
                if not stage0_passed:
                    rejected.append(
                        {
                            "asset_id": spec.asset_id,
                            "source": spec.source.value,
                            "path": str(resolved_path),
                            "reasons": stage0_reasons,
                        }
                    )
                    continue

                if normalize:
                    norm_v, norm_f = normalize_external_mesh(
                        mesh.vertices,
                        mesh.faces,
                        up_axis=spec.up_axis,
                        target_radius=1.0,
                    )
                    v_count = len(norm_v)
                    f_count = len(norm_f)
                else:
                    v_count = len(mesh.vertices)
                    f_count = len(mesh.faces)

            if fallback_used:
                fallback_count += 1

            records.append(
                CorpusProvenanceRecord(
                    asset_id=spec.asset_id,
                    source=spec.source.value,
                    resolved_path=str(resolved_path),
                    sha256=_file_sha256(resolved_path),
                    license=spec.license,
                    attribution=DATASET_ATTRIBUTIONS.get(spec.source, spec.source.value),
                    dataset_category=spec.dataset_category,
                    fallback_used=fallback_used,
                    stage0_passed=stage0_passed,
                    stage0_reasons=stage0_reasons,
                    vertex_count=v_count,
                    face_count=f_count,
                    up_axis="Y" if normalize else spec.up_axis,
                )
            )

        if require_non_empty and not records:
            raise QualityGateError(
                f"Zero assets passed Stage 0 ingestion for corpus {dataset_label!r}.",
                agent_fix_hint="Inspect rejected_assets reasons and supply valid external meshes.",
                details={"rejected_assets": rejected},
            )

        result = CorpusIngestionResult(
            dataset_source=dataset_label,
            total_requested=len(specs),
            ingested_count=len(records),
            rejected_count=len(rejected),
            fallback_count=fallback_count,
            records=records,
            rejected_assets=rejected,
        )

        probe = get_probe()
        if probe is not None and probe.active:
            probe.log_scalar("training/corpus/ingested", float(result.ingested_count))
            probe.log_scalar("training/corpus/rejected", float(result.rejected_count))
            probe.log_scalar("training/corpus/fallback", float(result.fallback_count))

        return result

    def ingest_source(
        self,
        source: AssetSource,
        *,
        local_root: Path | str | None = None,
        strict_external: bool = False,
        allow_fallback: bool = True,
        normalize: bool = True,
        max_assets: int | None = None,
    ) -> CorpusIngestionResult:
        """Ingest assets for one registered external 3D corpus source."""
        catalog_specs = EXTERNAL_CORPUS_CATALOG.get(source)
        if catalog_specs is None:
            raise AssetNotFoundError(
                f"Unsupported external corpus source: {source.value!r}",
                agent_fix_hint=(
                    f"Use one of {[s.value for s in list_supported_external_sources()]}."
                ),
            )
        selected = catalog_specs[:max_assets] if max_assets is not None else catalog_specs
        return self.ingest_from_specs(
            selected,
            local_root=local_root,
            strict_external=strict_external,
            allow_fallback=allow_fallback,
            normalize=normalize,
            dataset_label=source.value,
        )

    def ingest_all_corpora(
        self,
        *,
        local_root: Path | str | None = None,
        strict_external: bool = False,
        allow_fallback: bool = True,
        normalize: bool = True,
    ) -> dict[AssetSource, CorpusIngestionResult]:
        """Ingest across all 6 external 3D/4D corpus sources deterministically."""
        results: dict[AssetSource, CorpusIngestionResult] = {}
        for source in list_supported_external_sources():
            results[source] = self.ingest_source(
                source,
                local_root=local_root,
                strict_external=strict_external,
                allow_fallback=allow_fallback,
                normalize=normalize,
            )
        return results
