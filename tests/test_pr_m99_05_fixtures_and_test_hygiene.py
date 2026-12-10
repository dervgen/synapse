# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M99-05 (NEG-M99-05) regression tests: zero byte-duplicate fixtures, retired Colab scripts & test helpers."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path

from synapse.io.png import PNG_MAGIC

from tests._helpers import capture_synapse_cli, make_minimal_png_bytes, make_unit_cube_mesh

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m99_05_zero_byte_duplicates_in_data_and_benchmarks() -> None:
    """No byte-identical duplicate fixture or manifest files may exist under data/ or benchmarks/."""
    by_hash: dict[str, list[str]] = defaultdict(list)
    for root in (REPO_ROOT / "data", REPO_ROOT / "benchmarks"):
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if p.is_file():
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                by_hash[digest].append(str(p.relative_to(REPO_ROOT)))
    dups = [paths for paths in by_hash.values() if len(paths) > 1]
    assert dups == [], f"Byte-duplicate files found: {dups}"


def test_neg_m99_05_retired_colab_shell_scripts_and_compact_mock_baselines() -> None:
    """Obsolete Colab .sh scripts and gt_asset_catalog.json are deleted; mock baselines are compact."""
    assert not (REPO_ROOT / "benchmarks" / "recon_bench" / "gt_asset_catalog.json").exists()
    for sh_name in ("setup_colab.sh", "tailscale.sh", "vscode_tunnel.sh"):
        assert not (REPO_ROOT / "workenv" / "google-colab" / sh_name).exists()

    for name in ("mock_clean.json", "mock_perturbed_baseline.json"):
        p = REPO_ROOT / "data" / "baselines" / "synapse_bench_4track" / name
        assert p.is_file()
        assert len(p.read_text(encoding="utf-8").splitlines()) <= 200


def test_neg_m99_05_shared_test_helpers_work_cleanly() -> None:
    """tests._helpers provides canonical CLI capture, unit cube mesh, and PNG helper."""
    verts, faces = make_unit_cube_mesh()
    assert verts.shape == (8, 3) and faces.shape == (12, 3)
    png = make_minimal_png_bytes(4, 4)
    assert png.startswith(PNG_MAGIC)
    rc, out, _ = capture_synapse_cli(["--json", "bench", "list"])
    assert rc == 0 and "t1_rigid_cube_orbit" in out
