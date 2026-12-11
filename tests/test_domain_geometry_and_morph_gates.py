# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Domain-consolidated geometry, topology, morph runtime & WGP-Calib negative gates.

Consolidates geometry/morph/WGP-Geo regression & negative gates from:
  - PR-M97-05 (morph revolve C++ bridge & PNG export import fix: NEG-M97-05)
  - PR-M97-06 (WGP-Geo diamond merge, NaN/min_wall_mm, QuadLoft OBJ, curator slot match: NEG-M97-06)
  - PR-M97-07 (WGP-Geo path traversal, VLM secret/NEG-BP03/strict, blank mask, closed-loop & WGP-Calib: NEG-M97-07)
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from synapse.bench.blueprint_curator import approve_slot
from synapse.bench.wgp_calib_verifier import (
    _check_glb_external_oracle,
    run_wgp_calib_verification_suite,
)
from synapse.bench.wgp_roundtrip_catalog import _load_staged_gt_obj
from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.morph import perception
from synapse.morph.perception import LoadedPhotoView, calibrate_revolve_from_photo
from synapse.morph.revolve_calibrator import RevolveCalibrationResult
from synapse.recon.blueprint.quad_loft import write_quad_obj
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

from tests._helpers import REPO_ROOT, make_minimal_wgp_blueprint

# ---------------------------------------------------------------------------
# Morph runtime & strict mypy regressions (NEG-M97-05)
# ---------------------------------------------------------------------------


def test_neg_m97_05_calibrate_revolve_cpp_bridge_constructs_valid_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """pycaelum C++ path in calibrate_revolve_from_photo must return RevolveCalibrationResult."""
    fake_pycaelum = types.SimpleNamespace(
        calibrate_revolve_dual_ellipse=lambda _mask, _w, _h, n: {
            "roll_deg": 2.5,
            "elevation_deg": 12.0,
            "distance_ratio": 5.5,
            "fov_deg": 38.0,
            "y_center_norm": 0.48,
            "r_rim": 0.045,
            "r_base": 0.038,
            "calib_mode": "dual_ellipse",
            "reprojection_residual_px": 0.4,
            "profile_y_norm": np.linspace(0.0, 1.0, n).tolist(),
            "profile_r_true": [0.04] * n,
            "landmarks": {"rim_y": 0.9},
            "is_calibrated": True,
        }
    )
    monkeypatch.setattr(perception, "_try_import_pycaelum", lambda: fake_pycaelum)

    mask = np.zeros((32, 32), dtype=np.bool_)
    mask[6:26, 10:22] = True
    view = LoadedPhotoView(
        image_uri="file:///tmp/test.png",
        view_hint="front",
        rgb=np.zeros((32, 32, 3), dtype=np.float64),
        foreground_mask=mask,
        contour_xy=(),
    )
    res = calibrate_revolve_from_photo(view, num_profile_samples=16)
    assert isinstance(res, RevolveCalibrationResult)
    assert res.roll_deg == pytest.approx(2.5)
    assert res.elevation_deg == pytest.approx(12.0)
    assert res.fov_deg == pytest.approx(38.0)
    assert len(res.profile_r_true) == 16


def test_neg_m97_05_mcp_live_route_step_has_no_broken_write_png_rgb_import() -> None:
    """_mcp_live_route_step.py & _mcp_route_eval.py must use synapse.io.png, never missing write_png_rgb."""
    morph_dir = REPO_ROOT / "python" / "synapse" / "morph"
    step_src = (morph_dir / "_mcp_live_route_step.py").read_text(encoding="utf-8")
    eval_src = (morph_dir / "_mcp_route_eval.py").read_text(encoding="utf-8")
    assert "write_png_rgb" not in step_src
    assert "write_png_rgb" not in eval_src
    assert "encode_png_stdlib" in eval_src


# ---------------------------------------------------------------------------
# WGP-Geo topology, QuadLoft OBJ & curator slot parity (NEG-M97-06)
# ---------------------------------------------------------------------------


def test_neg_m97_06_wgp_compiler_diamond_merge_does_not_delete_mesh() -> None:
    """Redundant union connecting two already-merged owners must not drop the merged mesh."""
    bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "diamond_merge_safe",
            "category": "test.assembly",
            "metric_bbox_m": [0.3, 0.3, 0.3],
            "parts": [
                {
                    "part_id": "a",
                    "operator": {"op": "prim", "kind": "box", "size_m": [0.1, 0.1, 0.1]},
                },
                {
                    "part_id": "b",
                    "local_offset_m": [0.05, 0.0, 0.0],
                    "operator": {"op": "prim", "kind": "box", "size_m": [0.1, 0.1, 0.1]},
                },
                {
                    "part_id": "c",
                    "local_offset_m": [0.02, 0.05, 0.0],
                    "operator": {"op": "prim", "kind": "box", "size_m": [0.1, 0.1, 0.1]},
                },
            ],
            "connections": [
                {"parent_part_id": "a", "child_part_id": "b", "connector_mode": "sdf_smooth_union"},
                {"parent_part_id": "a", "child_part_id": "c", "connector_mode": "sdf_smooth_union"},
                {"parent_part_id": "b", "child_part_id": "c", "connector_mode": "sdf_smooth_union"},
            ],
        }
    )
    compiled = compile_wgp_geo_blueprint(bp)
    assert len(compiled.parts) == 1
    assert len(compiled.merged_vertices) > 0
    assert len(compiled.merged_faces) > 0


def test_neg_m97_06_nan_param_and_scaled_min_wall_mm_rejected() -> None:
    """NaN/Inf param overrides and r_scale shrinking wall below min_wall_mm must be rejected."""
    bp = WgpGeoBlueprint.model_validate(
        {
            "wgp_version": "2.0.0",
            "schema_version": "wgp_geo_blueprint.v1",
            "blueprint_id": "scaled_wall_check",
            "category": "test.revolve",
            "metric_bbox_m": [0.2, 0.2, 0.2],
            "params": [
                {"name": "r_scale", "default_value": 1.0, "min_value": 0.4, "max_value": 1.5}
            ],
            "parts": [
                {
                    "part_id": "cup",
                    "operator": {
                        "op": "revolve",
                        "min_wall_mm": 4.0,
                        "radial_scale_param": "r_scale",
                        "profile_rz": [
                            [0.0, 0.0],
                            [0.050, 0.0],
                            [0.050, 0.10],
                            [0.045, 0.10],
                            [0.045, 0.01],
                            [0.0, 0.01],
                        ],
                    },
                }
            ],
        }
    )
    verify_wgp_geo_blueprint(bp)

    with pytest.raises(ContractValidationError, match="finite"):
        verify_wgp_geo_blueprint(bp, param_overrides={"r_scale": float("nan")})

    with pytest.raises(ContractValidationError, match="min_wall_mm"):
        verify_wgp_geo_blueprint(bp, param_overrides={"r_scale": 0.5})


def test_neg_m97_06_quad_obj_exports_cap_tris_and_negative_obj_indices_load(tmp_path: Path) -> None:
    """write_quad_obj must emit cap triangles and _load_staged_gt_obj must parse negative OBJ indices."""
    verts = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.5, 0.5, 0.0]],
        dtype=np.float32,
    )
    quads = np.array([[0, 1, 2, 3]], dtype=np.int32)
    caps = np.array([[0, 1, 4]], dtype=np.int32)
    obj_p = write_quad_obj(tmp_path / "capped.obj", verts, quads, cap_tris=caps)
    txt = obj_p.read_text(encoding="utf-8")
    assert "f 1 2 3 4" in txt
    assert "f 1 2 5" in txt

    neg_dir = tmp_path / "neg_obj"
    neg_dir.mkdir()
    (neg_dir / "mesh.obj").write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nf -3 -2 -1\n",
        encoding="utf-8",
    )
    loaded = _load_staged_gt_obj(neg_dir)
    assert loaded is not None
    lv, lf = loaded
    assert lv.shape == (3, 3)
    assert lf.shape == (1, 3)
    assert int(np.min(lf)) == 0


def test_neg_m97_06_curator_approve_rejects_mismatched_bundle_slot_id(tmp_path: Path) -> None:
    """approve_slot must reject a review_bundle.json belonging to a different slot_id."""
    manifest_p = tmp_path / "manifest_v1.json"
    manifest_p.write_text(
        json.dumps(
            {
                "schema_version": "blueprint_bench_manifest.v1",
                "slots": [{"slot_id": "BP01_mug", "review_status": "pending"}],
            }
        ),
        encoding="utf-8",
    )
    bdir = tmp_path / "bundle"
    bdir.mkdir()
    (bdir / "review_bundle.json").write_text(
        json.dumps(
            {
                "slot_id": "BP99_other_slot",
                "input_pack_sha256": "a" * 64,
                "reference_mesh_sha256": "b" * 64,
                "simhash64_2d": "c" * 16,
            }
        ),
        encoding="utf-8",
    )
    rubric = {
        "R1_blueprint_fidelity": "pass",
        "R2_silhouette_and_proportion": "pass",
        "R3_cavity_and_micro_separation": "pass",
        "R4_surface_smoothness": "pass",
        "R5_topology_and_seam_quality": "pass",
        "R6_hair_and_slot_isolation": "not_applicable",
    }
    with pytest.raises(ContractValidationError, match="does not match"):
        approve_slot(manifest_p, "BP01_mug", reviewer="ryan", rubric=rubric, bundle_dir=bdir)


# ---------------------------------------------------------------------------
# WGP-Geo security, VLM provenance, closed-loop & WGP-Calib (NEG-M97-07)
# ---------------------------------------------------------------------------


def test_neg_m97_07_blueprint_id_traversal_rejected(tmp_path: Path) -> None:
    """Path-traversal blueprint_id values must be blocked in JSON, DSL, and safe_output_path."""
    for bad_id in ("../../pwn", "../escape", "a/b", r"a\b", ".hidden", ""):
        with pytest.raises((ValidationError, ContractValidationError)):
            validate_safe_blueprint_id(bad_id)
        with pytest.raises(ValidationError):
            make_minimal_wgp_blueprint(blueprint_id=bad_id)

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

    with pytest.raises(ValidationError, match="NEG-BP03"):
        make_minimal_wgp_blueprint(provenance={"source": "gemini_vlm", "training_allowed": True})

    bypass_prov = BlueprintProvenance.model_construct(
        source="gemini_vlm",
        generator_ui="gemini-2.5-flash",
        training_allowed=True,
        commercial_eval_allowed=True,
        simhash64="",
        created_date="",
    )
    bypass_bp = make_minimal_wgp_blueprint().model_copy(update={"provenance": bypass_prov})
    with pytest.raises(ContractValidationError, match="NEG-BP03"):
        verify_wgp_geo_blueprint(bypass_bp)

    good_bp = make_minimal_wgp_blueprint(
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
    bp = make_minimal_wgp_blueprint()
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
    base_bp = make_minimal_wgp_blueprint()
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

    compiled = compile_wgp_geo_blueprint(make_minimal_wgp_blueprint())
    corrupt_glb = tmp_path / "corrupt.glb"
    corrupt_glb.write_bytes(b"NOT_A_VALID_GLTF_BINARY_FILE")
    ok, failures, glb_rep = _check_glb_external_oracle(compiled, corrupt_glb)
    assert ok is False
    assert len(failures) > 0
    assert glb_rep.get("validator") == "none"
