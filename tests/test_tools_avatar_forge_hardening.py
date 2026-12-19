# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit and negative mutation tests for PR-M106-03 (tools/avatar_assets & forge_assets)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_module(name: str, rel_path: str) -> Any:
    path = _REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_neg_m106_03_research_assets_git_isolation_detects_staged_file(tmp_path: Path) -> None:
    """NEG-M106-03: check_git_isolation fails closed when .git is absent or research file staged."""
    mod = _load_module("research_assets_test", "tools/avatar_assets/research_assets.py")

    # Missing .git must fail closed (never silently return [])
    empty_dir = tmp_path / "no_git"
    empty_dir.mkdir()
    assert mod.check_git_isolation(empty_dir) != []

    # Staged forbidden asset under tools/avatar_assets/assets/research/ must be detected
    fake_repo = tmp_path / "repo"
    target = fake_repo / "tools" / "avatar_assets" / "assets" / "research" / "dummy.bin"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"restricted-nc-bytes")
    subprocess.run(["git", "init", str(fake_repo)], check=True, capture_output=True)
    subprocess.run(
        ["git", "-C", str(fake_repo), "add", "tools/avatar_assets/assets/research/dummy.bin"],
        check=True,
        capture_output=True,
    )
    errs = mod.check_git_isolation(fake_repo)
    assert errs != []
    assert any("dummy.bin" in e for e in errs)


def test_sync_wgp_stages_honors_custom_wgp_dir(tmp_path: Path) -> None:
    """verify_wgp_stages reads local stage files from the passed wgp_dir parameter."""
    mod = _load_module(
        "sync_wgp_stages_test", "tools/avatar_assets/sync_wgp_stages_from_showcase.py"
    )
    wgp_dir = tmp_path / "custom_wgp"
    wgp_dir.mkdir()
    stage_file = wgp_dir / "stage_a.wgp.json"
    content = b'{"stage": "a"}'
    stage_file.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    lock_file = tmp_path / "lock.json"
    lock_file.write_text(
        json.dumps(
            {
                "schema_version": "wgp_stage_registry_lock.v1",
                "stages": [
                    {
                        "stage_id": "stage_a",
                        "vfx_showcase_scene_id": "scene_a",
                        "local_wgp_relpath": "tools/avatar_assets/wgp/stage_a.wgp.json",
                        "vfx_showcase_relpath": "stages/wgp/stage_a.wgp.json",
                        "sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    assert mod.verify_lock(lock_path=lock_file, wgp_dir=wgp_dir) == []


def test_build_filmstudio_assets_has_no_hardcoded_cross_repo_paths_and_emits_glb(
    tmp_path: Path,
) -> None:
    """build_filmstudio_assets delegates GLB packing to synapse.io.glb with explicit --output-dir."""
    script_path = _REPO_ROOT / "tools" / "forge_assets" / "build_filmstudio_assets.py"
    src = script_path.read_text(encoding="utf-8")
    assert "/Volumes/work/dervgen" not in src
    assert "pack_glb_chunks" in src

    mod = _load_module("build_filmstudio_test", "tools/forge_assets/build_filmstudio_assets.py")
    out_dir = tmp_path / "out_glbs"
    manifest = mod.build_assets_to_dirs([out_dir])
    assert manifest["totalModels"] > 0
    assert (out_dir / "models_manifest.json").is_file()
    first_glb = out_dir / manifest["models"][0]["assetPath"]
    assert first_glb.is_file()
    assert first_glb.read_bytes()[:4] == b"glTF"
