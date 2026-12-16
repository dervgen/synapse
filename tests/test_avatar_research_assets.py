"""Unit and negative tests for scripts/research_assets.py (G164-01, NEG-164-02)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1] / "tools" / "avatar_assets"
sys.path.insert(0, str(REPO_ROOT))

import research_assets as ra  # noqa: E402


class ResearchAssetsGuardrailTest(unittest.TestCase):
    def test_repo_manifest_is_valid(self) -> None:
        errors = ra.verify_manifest(ra.DEFAULT_MANIFEST, repo_root=REPO_ROOT)
        self.assertEqual(errors, [])

    def test_rejects_path_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".gitignore").write_text("assets/research/\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "assets": [
                            {
                                "id": "bad-escape",
                                "category": "avatar_base",
                                "title": "Escape",
                                "license": "CC0-1.0",
                                "license_tier": "permissive",
                                "fetch_mode": "manual",
                                "source_url": "https://example.com",
                                "target_relpath": "../../.env",
                                "sha256": "",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            errors = ra.verify_manifest(manifest, repo_root=root)
            self.assertTrue(any("escapes assets/research/" in e for e in errors))

    def test_rejects_malformed_sha256(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".gitignore").write_text("assets/research/\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "assets": [
                            {
                                "id": "bad-sha",
                                "category": "scene_hdri",
                                "title": "Bad SHA",
                                "license": "CC0-1.0",
                                "license_tier": "permissive",
                                "fetch_mode": "http",
                                "source_url": "https://example.com/a.hdr",
                                "target_relpath": "scenes/a.hdr",
                                "sha256": "not-a-valid-sha",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            errors = ra.verify_manifest(manifest, repo_root=root)
            self.assertTrue(any("invalid sha256 format" in e for e in errors))

    def test_neg_164_02_check_dist_blocks_leaked_research_nc(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".gitignore").write_text("assets/research/\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "assets": [
                            {
                                "id": "smplx-nc",
                                "category": "avatar_base",
                                "title": "SMPL-X",
                                "license": "Non-Commercial",
                                "license_tier": "research-nc",
                                "fetch_mode": "manual",
                                "source_url": "https://example.com",
                                "target_relpath": "avatars/smplx/",
                                "sha256": "",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            leaked = root / "dist-web" / "avatars" / "smplx" / "model.npz"
            leaked.parent.mkdir(parents=True, exist_ok=True)
            leaked.write_bytes(b"nc-binary")
            errors = ra.check_dist_isolation(manifest, repo_root=root)
            self.assertTrue(any("smplx-nc" in e for e in errors))

    def test_check_dist_passes_when_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_file = root / "dist-web" / "assets" / "index.js"
            clean_file.parent.mkdir(parents=True, exist_ok=True)
            clean_file.write_text("console.log('ok');", encoding="utf-8")
            errors = ra.check_dist_isolation(ra.DEFAULT_MANIFEST, repo_root=root)
            self.assertEqual(errors, [])

    def test_rejects_gdrive_path_traversal_and_missing_relpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".gitignore").write_text("assets/research/\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "assets": [
                            {
                                "id": "gdrive-missing",
                                "category": "scene_architecture",
                                "title": "Missing Drive Path",
                                "license": "CC0-1.0",
                                "license_tier": "permissive",
                                "fetch_mode": "gdrive",
                                "source_url": "https://example.com",
                                "target_relpath": "scenes/x/",
                                "sha256": "",
                            },
                            {
                                "id": "gdrive-escape",
                                "category": "scene_prop",
                                "title": "Escape Drive Path",
                                "license": "CC0-1.0",
                                "license_tier": "permissive",
                                "fetch_mode": "http",
                                "source_url": "https://example.com/a.glb",
                                "gdrive_relpath": "../secrets/key.pem",
                                "target_relpath": "scenes/a.glb",
                                "sha256": "",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            errors = ra.verify_manifest(manifest, repo_root=root)
            self.assertTrue(any("requires non-empty gdrive_relpath" in e for e in errors))
            self.assertTrue(any("must be a safe relative path" in e for e in errors))

    def test_sync_gdrive_respects_license_tier_and_copies_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".gitignore").write_text("assets/research/\n", encoding="utf-8")
            drive = root / "fake_drive"
            (drive / "cg" / "models").mkdir(parents=True, exist_ok=True)
            (drive / "cg" / "models" / "sofa.glb").write_bytes(b"glb-sofa")
            (drive / "cg" / "scenes" / "nc_temple").mkdir(parents=True, exist_ok=True)
            (drive / "cg" / "scenes" / "nc_temple" / "temple.fbx").write_bytes(b"fbx-nc")

            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "assets": [
                            {
                                "id": "sofa-cc0",
                                "category": "scene_prop",
                                "title": "Sofa",
                                "license": "CC0-1.0",
                                "license_tier": "permissive",
                                "fetch_mode": "gdrive",
                                "source_url": "https://example.com/sofa.glb",
                                "gdrive_relpath": "cg/models/sofa.glb",
                                "target_relpath": "scenes/props/sofa.glb",
                                "sha256": "",
                            },
                            {
                                "id": "temple-nc",
                                "category": "scene_architecture",
                                "title": "Temple NC",
                                "license": "ORCA NC",
                                "license_tier": "research-nc",
                                "fetch_mode": "gdrive",
                                "source_url": "https://example.com/temple",
                                "gdrive_relpath": "cg/scenes/nc_temple",
                                "target_relpath": "scenes/temple_nc/",
                                "sha256": "",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            rc = ra.sync_gdrive_assets(
                manifest,
                tier_filter="all",
                allow_nc=False,
                gdrive_data_root=drive,
                repo_root=root,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(
                (root / "assets" / "research" / "scenes" / "props" / "sofa.glb").is_file()
            )
            self.assertFalse(
                (root / "assets" / "research" / "scenes" / "temple_nc" / "temple.fbx").exists()
            )

            rc_nc = ra.sync_gdrive_assets(
                manifest,
                tier_filter="research-nc",
                allow_nc=True,
                gdrive_data_root=drive,
                repo_root=root,
            )
            self.assertEqual(rc_nc, 0)
            self.assertTrue(
                (root / "assets" / "research" / "scenes" / "temple_nc" / "temple.fbx").is_file()
            )


if __name__ == "__main__":
    unittest.main()
