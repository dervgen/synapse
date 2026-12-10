# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""NEG-M98-03 regression tests: 0 file-level runtime cycles across synapse + dervgen_serving."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def test_neg_m98_03_live_repo_has_zero_package_and_file_cycles() -> None:
    """Validate that both python/synapse and python/dervgen_serving have 0 file-level runtime SCCs."""
    from tools.import_dag_guard import validate

    cycles, tier_violations, _edges, errors = validate(_REPO_ROOT)
    assert errors == [], f"Unexpected DAG errors: {errors}"
    assert tier_violations == [], f"Unexpected tier violations: {tier_violations}"
    assert cycles == [], f"Unexpected runtime import cycles: {cycles}"


def test_neg_m98_03_guard_catches_synthetic_dervgen_serving_and_intrapkg_cycles(
    tmp_path: Path,
) -> None:
    """Injecting a 2-file cycle inside dervgen_serving or synapse/recon must fail validate()."""
    from tools.import_dag_guard import validate

    # Minimal clean synapse layout + synthetic intra-package cycle inside synapse/recon/
    syn = tmp_path / "python" / "synapse"
    (syn / "recon").mkdir(parents=True)
    (syn / "__init__.py").write_text("", encoding="utf-8")
    (syn / "recon" / "__init__.py").write_text("", encoding="utf-8")
    (syn / "recon" / "a.py").write_text("from synapse.recon.b import B\nA = 1\n", encoding="utf-8")
    (syn / "recon" / "b.py").write_text("from synapse.recon.a import A\nB = 2\n", encoding="utf-8")

    cycles, _tv, _edges, _errs = validate(tmp_path)
    assert any({"synapse.recon.a", "synapse.recon.b"}.issubset(set(c)) for c in cycles), (
        f"Guard failed to detect intra-package synapse cycle: {cycles}"
    )

    # Clear synapse cycle, inject 2-file cycle inside dervgen_serving/
    (syn / "recon" / "b.py").write_text("B = 2\n", encoding="utf-8")
    srv = tmp_path / "python" / "dervgen_serving"
    srv.mkdir(parents=True)
    (srv / "__init__.py").write_text("", encoding="utf-8")
    (srv / "alpha.py").write_text(
        "def f():\n    from dervgen_serving.beta import g\n    return g()\n", encoding="utf-8"
    )
    (srv / "beta.py").write_text(
        "def g():\n    from dervgen_serving.alpha import f\n    return f()\n", encoding="utf-8"
    )

    cycles2, _tv2, _edges2, _errs2 = validate(tmp_path)
    assert any(
        {"dervgen_serving.alpha", "dervgen_serving.beta"}.issubset(set(c)) for c in cycles2
    ), f"Guard failed to detect dervgen_serving cycle: {cycles2}"


def test_neg_m98_03_extracted_leaf_reexports_preserve_public_apis() -> None:
    """Verify backward-compatible re-exports across all 6 broken SCC boundaries."""
    from dervgen_serving.adapters import ServiceWeightsUnavailableError
    from dervgen_serving.studio_adapters import RFC0116_WORKER_SPECS, depth_map_to_watertight_mesh
    from synapse.adapters.lora.patcher import LoRAPatchHook
    from synapse.bench.wgp_roundtrip_staging import load_staged_mesh_file
    from synapse.mocap.motion_extract import forward_kinematics_positions
    from synapse.pipeline.bundle_worker import get_registered_stages, register_stage
    from synapse.recon.face_tex.topology import CanonicalHeadTemplate, compute_vertex_tangent_frame

    assert callable(register_stage)
    assert len(get_registered_stages()) >= 36
    assert LoRAPatchHook is not None
    assert callable(forward_kinematics_positions)
    assert CanonicalHeadTemplate is not None
    assert callable(compute_vertex_tangent_frame)
    assert callable(load_staged_mesh_file)
    assert ServiceWeightsUnavailableError is not None
    assert callable(depth_map_to_watertight_mesh)
    assert "wan4_open" in RFC0116_WORKER_SPECS
