# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Negative and regression tests for PLAN-M97-M101 PR-M97-07 (NEG-M97-07).

Covers WGP-Geo path traversal hardening, GeminiVlmWgpBackend secret/provenance/strict
hardening, empty-mask fail-closed decomposition, VLM param re-indexing in closed-loop
refinement, and WGP-Calib-v1 four-oracle fail-closed guarantees.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from synapse.bench.wgp_calib_verifier import (
    _check_glb_external_oracle,
    run_wgp_calib_verification_suite,
)
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.recon.wgp_geo import (
    FieldLeafOp,
    GeoParamDef,
    GeoPart,
    PrimOp,
    WgpGeoBlueprint,
    compile_wgp_geo_blueprint,
    decompose_views_to_wgp_geo,
    format_wgp_geo_dsl,
    parse_wgp_geo_dsl,
    refine_blueprint_closed_loop,
    verify_wgp_geo_blueprint,
)
from synapse.recon.wgp_geo.operators import eval_field_leaf_op
from synapse.recon.wgp_geo.schema import safe_output_path, validate_safe_blueprint_id
from synapse.recon.wgp_geo.vlm_backend import GeminiVlmWgpBackend


def _minimal_bp(
    blueprint_id: str = "safe_cube_01",
    *,
    provenance: dict[str, object] | None = None,
) -> WgpGeoBlueprint:
    payload: dict[str, object] = {
        "wgp_version": "2.0.0",
        "schema_version": "wgp_geo_blueprint.v1",
        "blueprint_id": blueprint_id,
        "category": "test.prim",
        "metric_bbox_m": [0.2, 0.2, 0.2],
        "params": [
            {"name": "s", "default_value": 1.0, "min_value": 0.5, "max_value": 1.5},
        ],
        "parts": [
            {
                "part_id": "body",
                "operator": {
                    "op": "prim",
                    "kind": "box",
                    "size_m": [0.1, 0.1, 0.1],
                },
            }
        ],
    }
    if provenance is not None:
        payload["provenance"] = provenance
    return WgpGeoBlueprint.model_validate(payload)


def test_neg_m97_07_blueprint_id_traversal_rejected(tmp_path: Path) -> None:
    """Path-traversal blueprint_id values must be blocked in JSON, DSL, and safe_output_path."""
    for bad_id in ("../../pwn", "../escape", "a/b", r"a\b", ".hidden", ""):
        with pytest.raises((ValidationError, ContractValidationError)):
            validate_safe_blueprint_id(bad_id)
        with pytest.raises(ValidationError):
            _minimal_bp(blueprint_id=bad_id)

    malicious_dsl = (
        '@wgp_geo version="2.0.0" id="../../pwn" category="x" bbox=[0.1, 0.1, 0.1]\n'
        'part body = prim(kind="box", dims=[0.1, 0.1, 0.1])\n'
    )
    with pytest.raises((ValidationError, ContractValidationError)):
        parse_wgp_geo_dsl(malicious_dsl)

    with pytest.raises(ContractValidationError):
        safe_output_path(tmp_path, "../../pwn.glb")


def test_neg_m97_07_field_leaf_pack_relpath_traversal_rejected(tmp_path: Path) -> None:
    """FieldLeafOp.pack_relpath escaping base_dir must be rejected before disk read."""
    outside = tmp_path.parent / "secret_manifest.json"
    op = FieldLeafOp(engine="slice_sdf_512", pack_relpath=f"../{outside.name}")
    with pytest.raises(ContractValidationError, match=r"escapes|relative|traversal|sandbox"):
        eval_field_leaf_op(op, tmp_path)

    abs_op = FieldLeafOp(engine="slice_sdf_512", pack_relpath="/etc/passwd")
    with pytest.raises(ContractValidationError):
        eval_field_leaf_op(abs_op, tmp_path)


def test_neg_m97_07_vlm_backend_secret_repr_and_neg_bp03_provenance() -> None:
    """GeminiVlmWgpBackend must hide api_key in repr and strictly enforce NEG-BP03."""
    from synapse.recon.blueprint.schema import BlueprintProvenance

    secret = "AIzaSy-TEST-SECRET-KEY-987654"
    backend = GeminiVlmWgpBackend(api_key=secret, strict=True)
    assert secret not in repr(backend)
    assert secret not in str(backend)

    # NEG-BP03: Pydantic validation rejects Gemini VLM provenance with training_allowed=True
    with pytest.raises(ValidationError, match="NEG-BP03"):
        _minimal_bp(provenance={"source": "gemini_vlm", "training_allowed": True})

    # NEG-BP03: verify_wgp_geo_blueprint also catches bypassed model_construct objects
    bypass_prov = BlueprintProvenance.model_construct(
        source="gemini_vlm",
        generator_ui="gemini-2.5-flash",
        training_allowed=True,
        commercial_eval_allowed=True,
        simhash64="",
        created_date="",
    )
    bypass_bp = _minimal_bp().model_copy(update={"provenance": bypass_prov})
    with pytest.raises(ContractValidationError, match="NEG-BP03"):
        verify_wgp_geo_blueprint(bypass_bp)

    # Provenance must survive DSL format -> parse round-trip
    good_bp = _minimal_bp(
        provenance={
            "source": "gemini_vlm",
            "generator_ui": "gemini-2.5-flash",
            "training_allowed": False,
        }
    )
    dsl_text = format_wgp_geo_dsl(good_bp)
    assert "@provenance" in dsl_text
    reparsed = parse_wgp_geo_dsl(dsl_text)
    assert reparsed.provenance is not None
    assert reparsed.provenance.source == "gemini_vlm"
    assert reparsed.provenance.training_allowed is False


def test_neg_m97_07_vlm_strict_patch_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """strict=True GeminiVlmWgpBackend.propose_graph_patch must raise BackendUnavailableError."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("DERVGEN_GEMINI_API_KEY", raising=False)
    backend = GeminiVlmWgpBackend(api_key=None, strict=True)
    bp = _minimal_bp()
    with pytest.raises(BackendUnavailableError):
        backend.propose_graph_patch(
            bp,
            round_index=1,
            per_view_iou={"front": 0.4},
        )


def test_neg_m97_07_blank_mask_raises_contract_error_not_value_error() -> None:
    """All-zero orthographic mask must fail with ContractValidationError, not np.min ValueError."""
    blank = np.zeros((32, 32), dtype=bool)
    with pytest.raises(ContractValidationError, match=r"empty|blank|foreground"):
        decompose_views_to_wgp_geo(
            blueprint_id="blank_input_test",
            category="test.blank",
            ortho_masks={"front": blank},
            metric_bbox_m=(0.2, 0.2, 0.2),
        )


def test_neg_m97_07_closed_loop_rebuilds_params_after_vlm_patch() -> None:
    """refine_blueprint_closed_loop must re-index params/ranges when VLM patch adds a new param."""
    base_bp = _minimal_bp()
    mask = np.zeros((32, 32), dtype=bool)
    mask[6:26, 6:26] = True

    class _PatchingBackend:
        name = "test_patching_backend"
        patched = False

        def propose_blueprint(self, **kwargs: object) -> WgpGeoBlueprint:
            return base_bp

        def propose_graph_patch(
            self, current: WgpGeoBlueprint, **kwargs: object
        ) -> WgpGeoBlueprint:
            self.patched = True
            return WgpGeoBlueprint(
                wgp_version=current.wgp_version,
                schema_version=current.schema_version,
                blueprint_id=current.blueprint_id,
                category=current.category,
                metric_bbox_m=current.metric_bbox_m,
                params=[
                    GeoParamDef(name="s", default_value=1.0, min_value=0.5, max_value=1.5),
                    GeoParamDef(name="w_scale", default_value=1.0, min_value=0.7, max_value=1.3),
                ],
                parts=[
                    GeoPart(
                        part_id="body",
                        operator=PrimOp(kind="box", size_m=(0.12, 0.12, 0.12)),
                    )
                ],
                provenance=None,
            )

    backend = _PatchingBackend()
    res = refine_blueprint_closed_loop(
        base_bp,
        target_ortho_masks={"front": mask},
        bbox_min=np.array([-0.1, -0.1, -0.1], dtype=np.float64),
        bbox_max=np.array([0.1, 0.1, 0.1], dtype=np.float64),
        max_rounds=2,
        backend=backend,
    )
    assert backend.patched is True
    assert "w_scale" in [p.name for p in res.blueprint.params]
    assert "w_scale" in res.rounds[-1].resolved_params


def test_neg_m97_07_wgp_calib_fail_closed_aether_and_corrupt_glb(tmp_path: Path) -> None:
    """WGP-Calib-v1 must fail closed when Aether oracle is required or exported GLB is corrupt."""
    missing_bin = tmp_path / "nonexistent_aether_oracle"
    rep_strict = run_wgp_calib_verification_suite(
        aether_oracle_bin=missing_bin,
        require_aether_oracle=True,
        calib_ids=["WC01_analytic_sphere_box_torus"],
    )
    assert rep_strict.all_passed is False
    assert rep_strict.results[0].cpp_diff_oracle.get("status") == "missing_required_binary"

    rep_opt = run_wgp_calib_verification_suite(
        aether_oracle_bin=missing_bin,
        require_aether_oracle=False,
        calib_ids=["WC01_analytic_sphere_box_torus"],
    )
    assert rep_opt.results[0].cpp_diff_oracle.get("status") == "skipped_offline"

    compiled = compile_wgp_geo_blueprint(_minimal_bp())
    corrupt_glb = tmp_path / "corrupt.glb"
    corrupt_glb.write_bytes(b"NOT_A_VALID_GLTF_BINARY_FILE")
    ok, failures, glb_rep = _check_glb_external_oracle(compiled, corrupt_glb)
    assert ok is False
    assert len(failures) > 0
    assert glb_rep.get("validator") == "none"
