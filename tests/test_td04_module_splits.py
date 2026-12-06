"""Structural and backward-compatibility tests for PR-TD04 module splits."""

from __future__ import annotations

from pathlib import Path

from synapse.pipeline import bundle_worker, manifest, sandbox
from synapse.recon import geometry
from synapse.recon.geometry import (
    decimate,
    icp,
    intersections,
    metrics,
    remesh,
    topology,
    uv,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_geometry_package_reexports_and_identity() -> None:
    """``synapse.recon.geometry`` must re-export every split submodule symbol cleanly."""
    expected = {
        "compute_normals": topology.compute_normals,
        "check_manifold": topology.check_manifold,
        "check_watertight": topology.check_watertight,
        "check_degenerate_faces": topology.check_degenerate_faces,
        "find_connected_components": topology.find_connected_components,
        "prune_floating_islands": topology.prune_floating_islands,
        "validate_recon_mesh_manifold": topology.validate_recon_mesh_manifold,
        "check_self_intersections": intersections.check_self_intersections,
        "_qem_decimate": decimate._qem_decimate,
        "quad_remesh": remesh.quad_remesh,
        "_unwrap_uv_atlas_with_seams": uv._unwrap_uv_atlas_with_seams,
        "_generate_uvs": uv._generate_uvs,
        "compute_uv_area_distortion_ratio": uv.compute_uv_area_distortion_ratio,
        "_weld_vertex_positions": uv._weld_vertex_positions,
        "_compute_face_normals": uv._compute_face_normals,
        "compute_seam_discontinuity_deg": uv.compute_seam_discontinuity_deg,
        "compute_texel_density_variance": uv.compute_texel_density_variance,
        "refine_pose_6dof": icp.refine_pose_6dof,
        "compute_euler_characteristic": metrics.compute_euler_characteristic,
        "count_non_manifold_edges": metrics.count_non_manifold_edges,
        "count_non_manifold_vertices": metrics.count_non_manifold_vertices,
        "_triangulate_faces": metrics._triangulate_faces,
        "discrete_mean_curvature_variance": metrics.discrete_mean_curvature_variance,
        "surface_roughness_var": metrics.surface_roughness_var,
    }
    for name, fn in expected.items():
        assert getattr(geometry, name) is fn, f"Missing or mismatched re-export: {name}"
        assert name in geometry.__all__


def test_geometry_submodules_within_line_budget() -> None:
    """Every module in ``recon/geometry/`` must stay <= 600 lines."""
    geo_dir = REPO_ROOT / "python" / "synapse" / "recon" / "geometry"
    assert not (REPO_ROOT / "python" / "synapse" / "recon" / "geometry.py").exists()
    py_files = sorted(geo_dir.glob("*.py"))
    assert len(py_files) >= 6
    for py_file in py_files:
        line_count = len(py_file.read_text(encoding="utf-8").splitlines())
        assert line_count <= 600, f"{py_file.name} exceeds 600 lines ({line_count})"


def test_bundle_worker_split_reexports_and_line_budget() -> None:
    """``bundle_worker`` must re-export manifest/sandbox APIs and stay <= 800 lines."""
    assert bundle_worker.BundleManifest is manifest.BundleManifest
    assert bundle_worker.HardwareBudget is manifest.HardwareBudget
    assert bundle_worker.EngineSpec is manifest.EngineSpec
    assert bundle_worker.OutputSink is manifest.OutputSink
    assert bundle_worker.SceneSpec is manifest.SceneSpec
    assert bundle_worker.ResultManifest is manifest.ResultManifest
    assert bundle_worker.CLOSURE_TYPE_MAP is manifest.CLOSURE_TYPE_MAP
    assert bundle_worker.ClosureType is manifest.ClosureType
    assert bundle_worker._compute_sha256 is sandbox._compute_sha256
    assert bundle_worker._check_ancestor_symlinks is sandbox._check_ancestor_symlinks
    assert (
        bundle_worker._extract_manifest_traceboard_param
        is sandbox._extract_manifest_traceboard_param
    )
    assert (
        bundle_worker._validate_manifest_traceboard_dir is sandbox._validate_manifest_traceboard_dir
    )

    pipeline_dir = REPO_ROOT / "python" / "synapse" / "pipeline"
    for rel, max_lines in (
        ("bundle_worker.py", 800),
        ("manifest.py", 600),
        ("sandbox.py", 600),
        ("stages/core.py", 600),
    ):
        target = pipeline_dir / rel
        assert target.is_file(), f"Missing split module: {target}"
        count = len(target.read_text(encoding="utf-8").splitlines())
        assert count <= max_lines, f"{rel} has {count} lines (limit {max_lines})"


def test_td205_monolith_splits_reexports_and_line_budgets() -> None:
    """PR-TD205: bench_runner, delight, trainer, and prepare_datasets splits keep parity <= 750 LOC."""
    import importlib

    delight_mod = importlib.import_module("synapse.recon.delight")
    from synapse.pipeline import _bench_bundle_eval, _bench_raster_helpers, bench_runner
    from synapse.recon import _delight_color_ops, _delight_multiview, _delight_sh_ops
    from synapse.training import _lora_layers, trainer

    assert bench_runner.evaluate_bundle is _bench_bundle_eval.evaluate_bundle
    assert bench_runner._compute_metrics is _bench_bundle_eval._compute_metrics
    assert bench_runner._deform_vertices is _bench_raster_helpers._deform_vertices

    assert delight_mod.delight_multiview_albedo is _delight_multiview.delight_multiview_albedo
    assert delight_mod.blend_multiview_seams is _delight_multiview.blend_multiview_seams
    assert (
        delight_mod.evaluate_spherical_harmonics_basis
        is _delight_sh_ops.evaluate_spherical_harmonics_basis
    )
    assert delight_mod._delta_e_00 is _delight_color_ops._delta_e_00

    assert trainer.LoRATrainConfig is _lora_layers.LoRATrainConfig
    assert trainer._is_lora_adapter is _lora_layers._is_lora_adapter
    assert trainer._disable_lora_adapters is _lora_layers._disable_lora_adapters

    budgets = (
        ("python/synapse/pipeline/bench_runner.py", 700),
        ("python/synapse/pipeline/_bench_bundle_eval.py", 550),
        ("python/synapse/pipeline/_bench_raster_helpers.py", 300),
        ("python/synapse/recon/delight.py", 300),
        ("python/synapse/recon/_delight_color_ops.py", 350),
        ("python/synapse/recon/_delight_multiview.py", 560),
        ("python/synapse/recon/_delight_sh_ops.py", 220),
        ("python/synapse/training/trainer.py", 750),
        ("python/synapse/training/_lora_layers.py", 220),
        ("python/synapse/training/_lora_losses.py", 420),
        ("scripts/prepare_datasets.py", 320),
        ("scripts/_prepare_caelum.py", 550),
        ("scripts/_prepare_fulgur.py", 750),
    )
    for rel, max_lines in budgets:
        target = REPO_ROOT / rel
        assert target.is_file(), f"Missing split file: {target}"
        count = len(target.read_text(encoding="utf-8").splitlines())
        assert count <= max_lines, f"{rel} has {count} lines (limit {max_lines})"


def test_td205_narrowed_exceptions_and_clean_types() -> None:
    """PR-TD205: narrowed exception handlers and removed arg-type ignores remain clean."""
    for rel in (
        "python/synapse/adapters/base.py",
        "python/synapse/adapters/wan_diffusers.py",
        "python/synapse/metrics/roundtrip.py",
        "python/synapse/viewer/server.py",
        "python/synapse/recon/multiview.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "except Exception" not in text, f"Broad except Exception remains in {rel}"
        assert "except (AttributeError, Exception)" not in text

    for rel in (
        "python/synapse/render_core/camera.py",
        "python/synapse/cli/_rl.py",
        "python/synapse/cli/_rsi.py",
        "python/synapse/cli/_inspect.py",
    ):
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "type: ignore[arg-type]" not in text, f"type: ignore[arg-type] remains in {rel}"
        assert "type: ignore[type-arg]" not in text, f"type: ignore[type-arg] remains in {rel}"
