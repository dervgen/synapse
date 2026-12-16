"""Unit tests for scripts/ai_mesh_ingest.py --preserve-hierarchy (PLAN-0238 PR-238R-03 / R238R-10)."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
import unittest


def _load_ai_mesh_ingest():
    script_path = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "tools", "forge_assets", "ai_mesh_ingest.py")
    )
    spec = importlib.util.spec_from_file_location("ai_mesh_ingest", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _has_real_trimesh() -> bool:
    try:
        import numpy  # noqa: F401
        import trimesh  # noqa: F401
        return True
    except Exception:
        return False


class _FakeGraph:
    def __init__(self, nodes_geometry: list[str]) -> None:
        self.nodes_geometry = nodes_geometry


class _FakeTrimesh:
    def __init__(self, vertices: list[list[float]], faces: list[list[int]]) -> None:
        self.vertices = [list(v) for v in vertices]
        self.faces = [list(f) for f in faces]
        self.is_watertight = True
        self.is_winding_consistent = True

    def remove_degenerate_faces(self) -> None:
        pass

    def remove_duplicate_faces(self) -> None:
        pass

    def remove_unreferenced_vertices(self) -> None:
        pass

    def split(self, only_watertight: bool = False):
        return [self]

    @property
    def bounds(self):
        xs = [v[0] for v in self.vertices]
        ys = [v[1] for v in self.vertices]
        zs = [v[2] for v in self.vertices]
        return [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]]

    @property
    def extents(self):
        b = self.bounds
        return [b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]]

    def apply_translation(self, tx) -> None:
        for v in self.vertices:
            v[0] += float(tx[0])
            v[1] += float(tx[1])
            v[2] += float(tx[2])

    def export(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(b"glTF\x02\x00\x00\x00\x0c\x00\x00\x00")


class _FakeScene:
    def __init__(self, geoms: dict[str, _FakeTrimesh]) -> None:
        self.geometry = geoms
        self.graph = _FakeGraph(list(geoms.keys()))

    @property
    def bounds(self):
        all_v = [v for g in self.geometry.values() for v in g.vertices]
        xs = [v[0] for v in all_v]
        ys = [v[1] for v in all_v]
        zs = [v[2] for v in all_v]
        return [[min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]]

    @property
    def extents(self):
        b = self.bounds
        return [b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]]

    def apply_transform(self, tf) -> None:
        tx = [float(tf[0][3]), float(tf[1][3]), float(tf[2][3])]
        for g in self.geometry.values():
            g.apply_translation(tx)

    def export(self, path: str) -> None:
        with open(path, "wb") as f:
            f.write(b"glTF\x02\x00\x00\x00\x0c\x00\x00\x00")


class TestAiMeshIngestPreserveHierarchy(unittest.TestCase):
    def test_preserve_hierarchy_and_ground_align_y_min_zero(self) -> None:
        if _has_real_trimesh():
            import trimesh

            mod = _load_ai_mesh_ingest()
            scene = trimesh.Scene()
            leg = trimesh.creation.box(extents=[0.2, 0.8, 0.2])
            leg.apply_translation([0.0, 2.4, 0.0])  # elevated above ground
            top = trimesh.creation.box(extents=[1.2, 0.1, 0.8])
            top.apply_translation([0.0, 2.85, 0.0])
            scene.add_geometry(leg, node_name="leg_node", geom_name="leg_geom")
            scene.add_geometry(top, node_name="top_node", geom_name="top_geom")

            with tempfile.TemporaryDirectory() as tmp:
                in_path = os.path.join(tmp, "table.glb")
                out_preserved = os.path.join(tmp, "table_preserved.glb")
                out_flat = os.path.join(tmp, "table_flat.glb")
                scene.export(in_path)

                rep_preserved = mod.process_ai_mesh(
                    in_path, out_preserved, ground_align=True, preserve_hierarchy=True
                )
                self.assertTrue(rep_preserved["preserved_hierarchy"])
                self.assertEqual(rep_preserved["node_count"], 2)
                self.assertAlmostEqual(rep_preserved["bounds_min"][1], 0.0, places=4)
                reloaded = trimesh.load(out_preserved, force="scene")
                self.assertGreaterEqual(len(reloaded.graph.nodes_geometry), 2)

                rep_flat = mod.process_ai_mesh(
                    in_path, out_flat, ground_align=True, preserve_hierarchy=False
                )
                self.assertNotIn("preserved_hierarchy", rep_flat)
                self.assertAlmostEqual(rep_flat["bounds_min"][1], 0.0, places=4)
            return

        # Deterministic pure-Python fallback when trimesh wheel is not installed on host.
        class _Vec(list):
            def __add__(self, other):
                return _Vec([a + b for a, b in zip(self, other)])

            def __truediv__(self, scalar):
                return _Vec([a / scalar for a in self])

        class _FakeBounds:
            def __init__(self, lo, hi):
                self._data = [_Vec(lo), _Vec(hi)]

            def __getitem__(self, idx):
                return self._data[idx]

        class _FakeMatrix:
            def __init__(self):
                self._rows = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]

            def __getitem__(self, idx):
                return self._rows[idx]

            def __setitem__(self, key, value):
                rslice, col = key
                for i in range(*rslice.indices(4)):
                    self._rows[i][col] = float(value[i])

        fake_np = types.ModuleType("numpy")
        fake_np.array = lambda vals: list(vals)
        fake_np.eye = lambda n: _FakeMatrix()

        orig_bounds = _FakeScene.bounds
        orig_mesh_bounds = _FakeTrimesh.bounds
        _FakeScene.bounds = property(lambda self: _FakeBounds(*orig_bounds.fget(self)))
        _FakeTrimesh.bounds = property(lambda self: _FakeBounds(*orig_mesh_bounds.fget(self)))

        fake_scene = _FakeScene(
            {
                "leg_geom": _FakeTrimesh(
                    [[0.0, 2.0, 0.0], [1.0, 2.0, 0.0], [0.0, 3.0, 0.0]], [[0, 1, 2]]
                ),
                "top_geom": _FakeTrimesh(
                    [[0.0, 3.0, 0.0], [1.0, 3.0, 0.0], [0.0, 3.5, 0.0]], [[0, 1, 2]]
                ),
            }
        )

        fake_trimesh = types.ModuleType("trimesh")
        fake_trimesh.Trimesh = _FakeTrimesh
        fake_trimesh.Scene = _FakeScene
        fake_trimesh.load = lambda path, force=None: fake_scene
        fake_trimesh.repair = types.SimpleNamespace(
            fix_inversion=lambda g: None,
            fix_winding=lambda g: None,
        )
        fake_trimesh.util = types.SimpleNamespace(
            concatenate=lambda parts: _FakeTrimesh(
                [v for p in parts for v in p.vertices],
                [f for p in parts for f in p.faces],
            )
        )

        saved_np = sys.modules.get("numpy")
        saved_tm = sys.modules.get("trimesh")
        sys.modules["numpy"] = fake_np
        sys.modules["trimesh"] = fake_trimesh
        try:
            mod = _load_ai_mesh_ingest()
            with tempfile.TemporaryDirectory() as tmp:
                in_path = os.path.join(tmp, "table.glb")
                out_path = os.path.join(tmp, "out.glb")
                with open(in_path, "wb") as f:
                    f.write(b"stub")
                rep = mod.process_ai_mesh(
                    in_path, out_path, ground_align=True, preserve_hierarchy=True
                )
                self.assertTrue(rep["preserved_hierarchy"])
                self.assertEqual(rep["node_count"], 2)
                self.assertAlmostEqual(rep["bounds_min"][1], 0.0, places=4)
                self.assertTrue(os.path.exists(out_path))
        finally:
            if saved_np is not None:
                sys.modules["numpy"] = saved_np
            else:
                sys.modules.pop("numpy", None)
            if saved_tm is not None:
                sys.modules["trimesh"] = saved_tm
            else:
                sys.modules.pop("trimesh", None)


if __name__ == "__main__":
    unittest.main()
