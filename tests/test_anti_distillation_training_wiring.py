# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Cross-pipeline anti-distillation contract tests for PLAN-0241 Wave R (R241R-22 / T241R-14).

Verifies:
1. ``assert_anti_distillation_policy(source_model_id="gemini-nano-banana-3")`` ALWAYS raises
   ``AntiDistillationViolationError`` (``ExitCode 42``) even when ``sidecar_meta=None``.
2. ``assert_commercial_training_license`` accepts optional ``sidecar_meta`` AND auto-discovers
   sibling ``.meta.json`` sidecar files from ``asset_path``, raising ``ExitCode 42``.
3. ALL 4 training ingestion entry points actively reject assets accompanied by a ``.meta.json``
   sidecar carrying ``training_allowed: false`` or ``source_provider: "gemini-nano-banana-3"``
   with ``AntiDistillationViolationError`` (``ExitCode 42``):
   - ``synapse.training.dataset_ingestion`` (``ExternalCorpusIngestor``)
   - ``synapse.training.quad_corpus_ingestor`` (``ingest_and_package_quad_corpus``)
   - ``synapse.training.quadforge_tracks`` (``QuadForgeTrackTrainer`` & ``validate_track_commercial_safety``)
   - ``synapse.training.jev_defect_factory`` (``compile_jev_defect_corpus`` & ``sample_from_ui_causal_group``)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from synapse.bench.registry import ExternalDatasetSpec
from synapse.bench.scenario import AssetSource
from synapse.errors import AntiDistillationViolationError, ExitCode
from synapse.models.spdx import (
    assert_anti_distillation_policy,
    assert_asset_sidecar_training_allowed,
    assert_commercial_training_license,
    discover_sidecar_meta_paths,
)
from synapse.training.dataset_ingestion import ExternalCorpusIngestor
from synapse.training.jev_defect_factory import (
    JevCorpusCompileConfig,
    JevDefectSample,
    compile_jev_defect_corpus,
    sample_from_ui_causal_group,
)
from synapse.training.quad_corpus_ingestor import (
    FMeshV2Data,
    QuadCorpusIngestConfig,
    RawQuadAssetInput,
    ingest_and_package_quad_corpus,
    validate_lossless_quad_source,
    write_fmesh_v2,
)
from synapse.training.quadforge_tracks import (
    QUADFORGE_TRACK_RECIPES,
    QuadForgeTrackTrainer,
    validate_track_commercial_safety,
)
from synapse.training.ui_causal_distillation import (
    SCHEMA_VERSION_V3,
    CausalRationaleRecord,
    UiCausalGroupRecord,
)

_NB3_SIDECARS: tuple[dict[str, Any], ...] = (
    {
        "schema_version": "1.0.0",
        "source_provider": "gemini-nano-banana-3",
        "commercial_allowed": True,
        "training_allowed": False,
    },
    # Tampered training_allowed=True MUST still fail closed due to gemini-nano-banana-3 provider
    {
        "schema_version": "1.0.0",
        "source_provider": "gemini-nano-banana-3",
        "commercial_allowed": True,
        "training_allowed": True,
    },
    # Non-NB3 artifact explicitly marked training_allowed=False MUST also fail closed with Exit 42
    {
        "schema_version": "1.0.0",
        "source_provider": "external_eval_only",
        "training_allowed": False,
    },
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


def _write_quad_fmesh(path: Path) -> None:
    mesh = FMeshV2Data(
        vertices=(
            (-0.5, -0.5, 0.0),
            (0.5, -0.5, 0.0),
            (0.5, 0.5, 0.0),
            (-0.5, 0.5, 0.0),
        ),
        face_counts=(4,),
        poly_indices=(0, 1, 2, 3),
        uvs=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(write_fmesh_v2(mesh))


def _write_empty_decontam_lock(path: Path) -> Path:
    lock = {
        "schema_version": "decontam_simhash_lock_v1",
        "hamming_threshold": 6,
        "locked_benchmarks": ["quadflow-bench"],
        "entries": [],
    }
    path.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    return path


def _write_sidecar(sidecar_path: Path, payload: dict[str, Any]) -> Path:
    sidecar_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return sidecar_path


def test_r241r_22_spdx_exit42_without_sidecar_and_commercial_license_sidecar_autodiscovery(
    tmp_path: Path,
) -> None:
    """R241R-22: gemini-nano-banana-3 ALWAYS raises ExitCode 42 without sidecar; assert_commercial_training_license auto-discovers .meta.json."""
    for model_id in (
        "gemini-nano-banana-3",
        "models/gemini-nano-banana-3",
        "gemini-nano-banana-2.1",
    ):
        with pytest.raises(AntiDistillationViolationError) as exc_direct:
            assert_anti_distillation_policy(source_model_id=model_id, sidecar_meta=None)
        assert exc_direct.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
        assert int(exc_direct.value.exit_code) == 42

        with pytest.raises(AntiDistillationViolationError) as exc_comm:
            assert_commercial_training_license(
                license_spdx="Apache-2.0",
                source_model_id=model_id,
                commercial_only=True,
            )
        assert exc_comm.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
        assert int(exc_comm.value.exit_code) == 42

    # Sibling <asset>.meta.json auto-discovery via assert_commercial_training_license
    img_path = tmp_path / "clocktower_nb3_edited.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    sidecar_path = _write_sidecar(Path(f"{img_path}.meta.json"), _NB3_SIDECARS[0])
    assert discover_sidecar_meta_paths(img_path) == (sidecar_path,)

    with pytest.raises(AntiDistillationViolationError) as exc_auto:
        assert_commercial_training_license(
            license_spdx="Apache-2.0",
            commercial_only=True,
            asset_path=img_path,
            context="commercial_license_autodiscovery",
        )
    assert exc_auto.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_auto.value.exit_code) == 42

    # Explicit sidecar_meta passed directly to assert_commercial_training_license
    with pytest.raises(AntiDistillationViolationError) as exc_explicit:
        assert_commercial_training_license(
            license_spdx="MIT",
            commercial_only=False,
            sidecar_meta={"training_allowed": False, "source_provider": "gemini-nano-banana-3"},
            context="explicit_sidecar_meta",
        )
    assert exc_explicit.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_explicit.value.exit_code) == 42

    # Clean internal CG sidecar passes cleanly
    clean_img = tmp_path / "caelum_clean.png"
    clean_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    _write_sidecar(
        Path(f"{clean_img}.meta.json"),
        {"source_provider": "caelum-core-internal", "training_allowed": True},
    )
    assert_asset_sidecar_training_allowed(clean_img, context="clean_check")
    assert_commercial_training_license(
        license_spdx="MIT",
        commercial_only=True,
        asset_path=clean_img,
        context="clean_check",
    )


@pytest.mark.parametrize("sidecar_payload", _NB3_SIDECARS)
@pytest.mark.parametrize("sidecar_style", ["appended", "stem"])
def test_t241r_14_pipeline1_dataset_ingestion_rejects_nb3_sidecar_exit_42(
    tmp_path: Path,
    sidecar_payload: dict[str, Any],
    sidecar_style: str,
) -> None:
    """Pipeline 1 (dataset_ingestion.py): ExternalCorpusIngestor rejects assets with forbidden .meta.json (Exit 42)."""
    local_mesh = tmp_path / "tanks_and_temples" / "tnt_sculpture_plinth.obj"
    _write_tetrahedron_obj(local_mesh)
    sidecar_path = (
        Path(f"{local_mesh}.meta.json")
        if sidecar_style == "appended"
        else local_mesh.with_suffix(".meta.json")
    )
    _write_sidecar(sidecar_path, sidecar_payload)

    ingestor = ExternalCorpusIngestor()
    spec = ExternalDatasetSpec(
        source=AssetSource.TANKS_AND_TEMPLES,
        asset_id="tnt_sculpture_plinth",
        license="CC-BY-4.0",
        up_axis="Z",
        require_watertight=True,
    )
    with pytest.raises(AntiDistillationViolationError) as exc_info:
        ingestor.ingest_from_specs(
            [spec],
            local_root=tmp_path,
            strict_external=True,
            allow_fallback=False,
        )
    assert exc_info.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_info.value.exit_code) == 42


@pytest.mark.parametrize("sidecar_payload", _NB3_SIDECARS)
@pytest.mark.parametrize("sidecar_style", ["appended", "compound_stem"])
def test_t241r_14_pipeline2_quad_corpus_ingestor_rejects_nb3_sidecar_exit_42(
    tmp_path: Path,
    sidecar_payload: dict[str, Any],
    sidecar_style: str,
) -> None:
    """Pipeline 2 (quad_corpus_ingestor.py): ingest_and_package_quad_corpus & validate_lossless_quad_source reject NB3 sidecars (Exit 42)."""
    fmesh_path = tmp_path / "hero_quad.fmesh.bin"
    _write_quad_fmesh(fmesh_path)
    sidecar_path = (
        Path(f"{fmesh_path}.meta.json")
        if sidecar_style == "appended"
        else tmp_path / "hero_quad.meta.json"
    )
    _write_sidecar(sidecar_path, sidecar_payload)

    # Direct validate_lossless_quad_source also fails closed with Exit 42
    with pytest.raises(AntiDistillationViolationError) as exc_direct:
        validate_lossless_quad_source(fmesh_path, require_lossless_quad=True)
    assert exc_direct.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_direct.value.exit_code) == 42

    # Full ingest_and_package_quad_corpus fails closed with Exit 42
    lock_path = _write_empty_decontam_lock(tmp_path / "decontam.lock.json")
    cfg = QuadCorpusIngestConfig(
        output_dir=tmp_path / "quad_out",
        decontam_lock_path=lock_path,
        target_tier="Tier-C",
        allow_small_test_shards=True,
        target_shard_bytes=1024 * 1024,
    )
    candidate = RawQuadAssetInput(
        sample_id="quad_nb3_tainted",
        canonical_asset_id="asset_clean_name",
        source_path=fmesh_path,
        spdx_license="CC0-1.0",
        geometry_simhash64="0x1122334455667788",
        quad_score=0.94,
    )
    with pytest.raises(AntiDistillationViolationError) as exc_ingest:
        ingest_and_package_quad_corpus([candidate], cfg)
    assert exc_ingest.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_ingest.value.exit_code) == 42


@pytest.mark.parametrize("sidecar_payload", _NB3_SIDECARS)
def test_t241r_14_pipeline3_quadforge_tracks_rejects_nb3_sidecar_exit_42(
    tmp_path: Path,
    sidecar_payload: dict[str, Any],
) -> None:
    """Pipeline 3 (quadforge_tracks.py): validate_track_commercial_safety, prepare_run_plan & train_track_qlora reject NB3 sidecars (Exit 42)."""
    asset_img = tmp_path / "track_sample_01.png"
    asset_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    _write_sidecar(Path(f"{asset_img}.meta.json"), sidecar_payload)

    recipe = QUADFORGE_TRACK_RECIPES["a2"]
    trainer = QuadForgeTrackTrainer()

    # 1. Direct validate_track_commercial_safety rejects sibling .meta.json (even in Tier-R!)
    with pytest.raises(AntiDistillationViolationError) as exc_val:
        validate_track_commercial_safety(
            recipe,
            target_tier="Tier-R",
            asset_path=asset_img,
        )
    assert exc_val.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_val.value.exit_code) == 42

    # 2. prepare_run_plan rejects dataset_paths carrying forbidden .meta.json
    with pytest.raises(AntiDistillationViolationError) as exc_plan:
        trainer.prepare_run_plan(
            "a2",
            anchor_count=40,
            synthetic_count=60,
            target_tier="Tier-C",
            dataset_paths=(asset_img,),
        )
    assert exc_plan.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_plan.value.exit_code) == 42

    # 3. train_track_qlora rejects batch items referencing an asset with forbidden .meta.json BEFORE torch/training
    with pytest.raises(AntiDistillationViolationError) as exc_train:
        trainer.train_track_qlora(
            "a2",
            module=object(),
            batches=[{"inputs": [0.0], "targets": [0.0], "image_path": str(asset_img)}],
            anchor_count=40,
            synthetic_count=60,
            target_tier="Tier-C",
        )
    assert exc_train.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_train.value.exit_code) == 42


@pytest.mark.parametrize("sidecar_payload", _NB3_SIDECARS)
def test_t241r_14_pipeline4_jev_defect_factory_rejects_nb3_sidecar_exit_42(
    tmp_path: Path,
    sidecar_payload: dict[str, Any],
) -> None:
    """Pipeline 4 (jev_defect_factory.py): compile_jev_defect_corpus & sample_from_ui_causal_group reject NB3 sidecars (Exit 42)."""
    view_img = tmp_path / "jev_macro_view.png"
    view_img.write_bytes(b"\x89PNG\r\n\x1a\n")
    _write_sidecar(Path(f"{view_img}.meta.json"), sidecar_payload)

    lock_path = _write_empty_decontam_lock(tmp_path / "jev_decontam.lock.json")
    cfg = JevCorpusCompileConfig(
        output_dir=tmp_path / "jev_out",
        decontam_lock_path=lock_path,
        target_tier="Tier-C",
        allow_small_test_shards=True,
        target_shard_bytes=1024 * 1024,
    )

    # 1. Sample with asset_path accompanied by forbidden .meta.json
    sample_asset = JevDefectSample(
        sample_id="jev_tainted_asset",
        canonical_asset_id="asset_jev_01",
        engine="E1",
        spdx_license="CC0-1.0",
        geometry_simhash64="0x1122334455667788",
        prompt_text="Inspect the rendered 3D viewport for surface defects.",
        probe_severities={"mesh_crumple": 0.4},
        source_recon_model_id="trellis2",
        asset_path=str(view_img),
    )
    with pytest.raises(AntiDistillationViolationError) as exc_asset:
        compile_jev_defect_corpus([sample_asset], cfg)
    assert exc_asset.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_asset.value.exit_code) == 42

    # 2. Sample with view_paths entry accompanied by forbidden .meta.json
    sample_view = JevDefectSample(
        sample_id="jev_tainted_view",
        canonical_asset_id="asset_jev_02",
        engine="E1",
        spdx_license="MIT",
        geometry_simhash64="0x8877665544332211",
        prompt_text="Inspect the rendered 3D viewport for surface defects.",
        probe_severities={"mesh_crumple": 0.2},
        source_recon_model_id="trellis2",
        view_paths={"macro": str(view_img)},
    )
    with pytest.raises(AntiDistillationViolationError) as exc_view:
        compile_jev_defect_corpus([sample_view], cfg)
    assert exc_view.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_view.value.exit_code) == 42

    # 3. sample_from_ui_causal_group rejects forbidden .meta.json sidecar with Exit 42
    good_group = UiCausalGroupRecord(
        group_id="grp_tainted",
        schema_version=SCHEMA_VERSION_V3,
        mcp_calls=(),
        causal_rationale=CausalRationaleRecord(
            causal_trigger="visual_defect_fix",
            purpose="Remove seam artifact",
            provenance="user_explicit",
            confidence=1.0,
        ),
        capture_fidelity="gpu",
    )
    with pytest.raises(AntiDistillationViolationError) as exc_e8:
        sample_from_ui_causal_group(
            good_group,
            canonical_asset_id="asset_e8",
            spdx_license="CC0-1.0",
            geometry_simhash64="0x123456789abcdef0",
            probe_severities={"plastic_shading": 0.5},
            view_payloads={"macro": b"\x89PNG\r\n\x1a\n"},
            asset_path=view_img,
        )
    assert exc_e8.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_e8.value.exit_code) == 42
