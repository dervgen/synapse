"""Unit & negative-gate tests for RFC 0114 Cinema Packs sync (`NEG-180-07`, `NEG-180-08`, `NEG-208-09`)."""

from __future__ import annotations

import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1] / "tools" / "avatar_assets"
sys.path.insert(0, str(REPO_ROOT))

import sync_cinema_packs_from_showcase as scps  # noqa: E402


def _make_sample_spec(drive_refs: Any) -> dict[str, Any]:
    return {
        "vignette_id": "MV-P1-01",
        "pillar": "P1",
        "subdomain": "P1.1",
        "scene_id": "vignette:mv-p1-01_test",
        "title": "Test",
        "avatar_stage_compatible": True,
        "cinema_craft": {
            "asset_tier_cc0": {
                "tier": "cc0_cinema_substitute",
                "license_tier": "permissive",
                "drive_refs": drive_refs,
            }
        },
        "still_spec": {},
        "video_spec": {},
        "tracks": {},
    }


def _write_locked_pack_workspace(
    root: Path,
    drive_refs_by_vid: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    packs = root / "assets" / "cinema_packs"
    packs.mkdir(parents=True, exist_ok=True)
    overrides = drive_refs_by_vid or {}
    entries = []
    for vid in scps.REQUIRED_AVATAR_STAGE_VIGNETTES:
        fname = f"{vid.lower()}.pack.json"
        pack_doc: dict[str, Any] = {
            "vignette_id": vid,
            "license_tier": "permissive",
            "drive_refs": overrides.get(
                vid,
                [
                    "gdrive:/dervgen/data/common/hdri/polyhaven_8k_exr/studio_small_08_8k.exr",
                    "gdrive://dervgen/open_data/05_game_assets/makehuman_mpfb2/bodyparts01_cc0.zip",
                ],
            ),
        }
        data = (json.dumps(pack_doc, indent=2) + "\n").encode("utf-8")
        (packs / fname).write_bytes(data)
        entries.append(
            {
                "vignette_id": vid,
                "local_pack_relpath": f"assets/cinema_packs/{fname}",
                "vfx_showcase_relpath": f"catalog/vignettes/x/{vid.lower()}/vignette.spec.json",
                "license_tier": "permissive",
                "sha256": scps._sha256_bytes(data),
            }
        )
    lock_path = packs / "registry_lock.json"
    lock_path.write_text(
        json.dumps(
            {
                "schema_version": "cinema_packs_registry_lock.v1",
                "packs": entries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return packs, lock_path


class SyncCinemaPacksTest(unittest.TestCase):
    def test_repo_lockfile_passes_strict_verification(self) -> None:
        errs = scps.verify_lock()
        self.assertEqual(errs, [], f"Unexpected lockfile errors: {errs}")

    def test_neg_180_07_detects_sha256_tamper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            packs = root / "assets" / "cinema_packs"
            packs.mkdir(parents=True)
            entries = []
            for vid in scps.REQUIRED_AVATAR_STAGE_VIGNETTES:
                fname = f"{vid.lower()}.pack.json"
                data = json.dumps({"vignette_id": vid, "license_tier": "permissive"}).encode(
                    "utf-8"
                )
                (packs / fname).write_bytes(data)
                entries.append(
                    {
                        "vignette_id": vid,
                        "local_pack_relpath": f"assets/cinema_packs/{fname}",
                        "vfx_showcase_relpath": f"catalog/vignettes/x/{vid.lower()}/vignette.spec.json",
                        "license_tier": "permissive",
                        "sha256": scps._sha256_bytes(data),
                    }
                )
            lock_path = packs / "registry_lock.json"
            lock_path.write_text(
                json.dumps(
                    {
                        "schema_version": "cinema_packs_registry_lock.v1",
                        "packs": entries,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(scps.verify_lock(packs, lock_path), [])

            # Tamper one pack file -> must fail with NEG-180-07!
            tampered = packs / "mv-p1-01.pack.json"
            tampered.write_text('{"vignette_id":"MV-P1-01","tampered":true}\n', encoding="utf-8")
            errs = scps.verify_lock(packs, lock_path)
            self.assertTrue(
                any("NEG-180-07" in e for e in errs), f"Expected NEG-180-07, got {errs}"
            )

    def test_neg_180_08_rejects_research_only_license_leak(self) -> None:
        bad_spec = {
            "vignette_id": "MV-P1-01",
            "pillar": "P1",
            "subdomain": "P1.1",
            "scene_id": "vignette:mv-p1-01_test",
            "title": "Test",
            "avatar_stage_compatible": True,
            "cinema_craft": {
                "asset_tier_cc0": {
                    "tier": "cc0_cinema_substitute",
                    "license_tier": "research_only",
                    "drive_refs": ["gdrive:/dervgen/data/anim/facial/ten24_8k_head/head.zip"],
                }
            },
            "still_spec": {},
            "video_spec": {},
            "tracks": {},
        }
        with self.assertRaises(ValueError) as ctx:
            scps.build_permissive_pack_from_spec(
                bad_spec, "catalog/vignettes/p1/mv-p1-01/vignette.spec.json"
            )
        self.assertIn("NEG-180-08", str(ctx.exception))

        # Even if license_tier says permissive, forbidden research URI marker must still be rejected!
        bad_spec["cinema_craft"]["asset_tier_cc0"]["license_tier"] = "permissive"
        with self.assertRaises(ValueError) as ctx2:
            scps.build_permissive_pack_from_spec(
                bad_spec, "catalog/vignettes/p1/mv-p1-01/vignette.spec.json"
            )
        self.assertIn("NEG-180-08", str(ctx2.exception))

    def test_neg_208_09_accepts_valid_file_level_drive_refs(self) -> None:
        valid_refs = [
            "gdrive:/dervgen/data/common/hdri/polyhaven_8k_exr/studio_small_08_8k.exr",
            "gdrive://dervgen/open_data/05_game_assets/makehuman_mpfb2/bodyparts01_cc0.zip",
        ]
        spec = _make_sample_spec(valid_refs)
        pack = scps.build_permissive_pack_from_spec(
            spec, "catalog/vignettes/p1/mv-p1-01/vignette.spec.json"
        )
        self.assertEqual(pack["drive_refs"], valid_refs)

        with tempfile.TemporaryDirectory() as tmp:
            packs, lock_path = _write_locked_pack_workspace(Path(tmp))
            self.assertEqual(scps.verify_lock(packs, lock_path), [])
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with (
                contextlib.redirect_stdout(stdout_buf),
                contextlib.redirect_stderr(stderr_buf),
            ):
                rc = scps.main(
                    [
                        "--verify",
                        "--packs-dir",
                        str(packs),
                        "--lock-file",
                        str(lock_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("PASS:", stdout_buf.getvalue())
            self.assertEqual(stderr_buf.getvalue(), "")

    def test_neg_208_09_rejects_trailing_slash_drive_refs_in_spec_and_lock(self) -> None:
        bad_drive_ref_cases: list[tuple[str, Any]] = [
            ("gdrive_double_slash_dir", ["gdrive://dervgen/data/common/hdri_dir/"]),
            (
                "gdrive_single_slash_dir",
                ["gdrive:/dervgen/open_data/05_game_assets/makehuman_mpfb2/"],
            ),
            ("trailing_slash_with_whitespace", ["gdrive://dervgen/data/common/hdri_dir/  "]),
            ("bare_string_trailing_slash", "gdrive://dervgen/data/common/hdri_dir/"),
            ("dict_trailing_slash", {"hdri": "gdrive://dervgen/data/common/hdri_dir/"}),
            (
                "list_with_dict_trailing_slash",
                [{"uri": "gdrive://dervgen/data/common/hdri_dir/"}],
            ),
        ]

        for label, bad_refs in bad_drive_ref_cases:
            with self.subTest(case=label):
                spec = _make_sample_spec(bad_refs)
                with self.assertRaises(ValueError) as ctx:
                    scps.build_permissive_pack_from_spec(
                        spec, "catalog/vignettes/p1/mv-p1-01/vignette.spec.json"
                    )
                self.assertIn("NEG-208-09", str(ctx.exception))

                with tempfile.TemporaryDirectory() as tmp:
                    packs, lock_path = _write_locked_pack_workspace(
                        Path(tmp),
                        drive_refs_by_vid={"MV-P1-01": bad_refs},
                    )
                    errs = scps.verify_lock(packs, lock_path)
                    self.assertTrue(
                        any("NEG-208-09" in err for err in errs),
                        f"Expected NEG-208-09 for case={label}, got {errs}",
                    )
                    stderr_buf = io.StringIO()
                    with contextlib.redirect_stderr(stderr_buf):
                        rc = scps.main(
                            [
                                "--verify",
                                "--packs-dir",
                                str(packs),
                                "--lock-file",
                                str(lock_path),
                            ]
                        )
                    self.assertEqual(rc, 1)
                    self.assertIn("NEG-208-09", stderr_buf.getvalue())

    def test_neg_208_09_cli_exits_nonzero_on_trailing_slash_drive_ref(self) -> None:
        script = REPO_ROOT / "sync_cinema_packs_from_showcase.py"
        with tempfile.TemporaryDirectory() as tmp:
            packs, lock_path = _write_locked_pack_workspace(
                Path(tmp),
                drive_refs_by_vid={"MV-P1-01": ["gdrive://dervgen/data/common/hdri_dir/"]},
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--verify",
                    "--packs-dir",
                    str(packs),
                    "--lock-file",
                    str(lock_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("NEG-208-09", proc.stderr)


if __name__ == "__main__":
    unittest.main()
