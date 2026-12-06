"""Tests for 6 external 3D corpus ingestion & AssetRegistry.scan_local_corpus (SYN-RFC-0070 M69)."""

from __future__ import annotations

from pathlib import Path

import pytest
from synapse.bench.registry import AssetRegistry, ExternalDatasetSpec
from synapse.bench.scenario import Asset, AssetSource
from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.training.dataset_ingestion import (
    EXTERNAL_CORPUS_CATALOG,
    ExternalCorpusIngestor,
    list_supported_external_sources,
)


def _write_tetrahedron_obj(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            [
                "v 0.0 0.0 0.0",
                "v 1.0 0.0 0.0",
                "v 0.0 1.0 0.0",
                "v 0.0 0.0 1.0",
                "f 1 3 2",
                "f 1 2 4",
                "f 2 3 4",
                "f 1 4 3",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def test_six_external_sources_supported_and_fallback_ingestion() -> None:
    """All 6 external 3D sources resolve cleanly via fallback_procedural with provenance."""
    sources = list_supported_external_sources()
    assert len(sources) == 6
    assert AssetSource.TANKS_AND_TEMPLES in sources
    assert set(sources) == set(EXTERNAL_CORPUS_CATALOG.keys())

    ingestor = ExternalCorpusIngestor()
    reports = ingestor.ingest_all_corpora(allow_fallback=True, normalize=True)
    assert len(reports) == 6
    for src, rep in reports.items():
        assert rep.dataset_source == src.value
        assert rep.ingested_count >= 1
        assert rep.rejected_count == 0
        for rec in rep.records:
            assert rec.license in {"CC-BY-4.0", "CC0-1.0", "MIT", "Apache-2.0", "BSD-3-Clause"}
            assert rec.attribution
            assert rec.sha256
            assert rec.stage0_passed
            assert rec.vertex_count > 0
            assert rec.face_count > 0


def test_scan_local_corpus_and_strict_local_ingestion(tmp_path: Path) -> None:
    """Local scanned corpus verifies SHA256, Stage 0 geometry, and Z->Y normalization."""
    local_mesh = tmp_path / "tanks_and_temples" / "tnt_sculpture_plinth.obj"
    _write_tetrahedron_obj(local_mesh)

    reg = AssetRegistry()
    scanned = reg.scan_local_corpus(
        tmp_path, source=AssetSource.TANKS_AND_TEMPLES, verify_stage0=True
    )
    assert len(scanned) == 1
    assert scanned[0]["asset_id"] == "tnt_sculpture_plinth"
    assert scanned[0]["stage0_passed"] is True

    ingestor = ExternalCorpusIngestor()
    spec = ExternalDatasetSpec(
        source=AssetSource.TANKS_AND_TEMPLES,
        asset_id="tnt_sculpture_plinth",
        license="CC-BY-4.0",
        up_axis="Z",
        require_watertight=True,
    )
    res = ingestor.ingest_from_specs(
        [spec], local_root=tmp_path, strict_external=True, allow_fallback=False
    )
    assert res.ingested_count == 1
    assert res.fallback_count == 0
    assert res.records[0].fallback_used is False
    assert res.records[0].up_axis == "Y"


def test_missing_local_root_and_disallowed_license_fail_closed(tmp_path: Path) -> None:
    """Missing explicit local_root raises AssetNotFoundError; non-permissive license fails ContractValidationError."""
    ingestor = ExternalCorpusIngestor()
    with pytest.raises(AssetNotFoundError):
        ingestor.ingest_source(
            AssetSource.GSO,
            local_root=tmp_path / "does_not_exist",
            allow_fallback=True,
        )

    with pytest.raises(ContractValidationError):
        Asset(source=AssetSource.TANKS_AND_TEMPLES, id="tnt_bad", license="Proprietary")


def test_degenerate_local_mesh_rejected_by_stage0(tmp_path: Path) -> None:
    """Zero-area degenerate local OBJ is rejected cleanly by Stage 0 quality gate."""
    bad_obj = tmp_path / "gso" / "gso_broken.obj"
    bad_obj.parent.mkdir(parents=True, exist_ok=True)
    bad_obj.write_text(
        "\n".join(["v 0 0 0", "v 1 0 0", "v 2 0 0", "f 1 2 3"]) + "\n",
        encoding="utf-8",
    )
    ingestor = ExternalCorpusIngestor()
    spec = ExternalDatasetSpec(
        source=AssetSource.GSO,
        asset_id="gso_broken",
        license="CC-BY-4.0",
        require_watertight=False,
    )
    res = ingestor.ingest_from_specs(
        [spec], local_root=tmp_path, strict_external=True, allow_fallback=False
    )
    assert res.ingested_count == 0
    assert res.rejected_count == 1
    assert any("zero" in r or "degenerate" in r for r in res.rejected_assets[0]["reasons"])
