"""Unit tests for migrated film-studio GLB builder in tools/forge_assets/ (PLAN-0268 PR-268-07)."""

from __future__ import annotations

import importlib.util
import os
import struct
import unittest


def _load_builder():
    script_path = os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            "..",
            "tools",
            "forge_assets",
            "build_filmstudio_assets.py",
        )
    )
    spec = importlib.util.spec_from_file_location("build_filmstudio_assets", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestFilmStudioGlbBuilder(unittest.TestCase):
    def test_build_box_glb_emits_valid_gltf2_binary(self) -> None:
        mod = _load_builder()
        data = mod.build_box_glb("unit_prop", -0.5, 0.0, -0.5, 0.5, 1.0, 0.5, [0.8, 0.2, 0.2, 1.0])
        self.assertIsInstance(data, bytes)
        self.assertGreater(len(data), 100)
        magic, version, total_len = struct.unpack_from("<4sII", data, 0)
        self.assertEqual(magic, b"glTF")
        self.assertEqual(version, 2)
        self.assertEqual(total_len, len(data))


if __name__ == "__main__":
    unittest.main()
