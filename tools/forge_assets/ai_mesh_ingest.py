#!/usr/bin/env python3
"""
AI Mesh Ingestion & Normalization Tool for MoldForge
---------------------------------------------------
Preprocesses raw AI-generated meshes (from TRELLIS, Hunyuan3D-2.0, SF3D, Tripo)
before loading into MoldForge or fulgur-3d pipelines:
  1. Filters floating noise / small disconnected components
  2. Cleans degenerate faces and non-manifold edges
  3. Ground-aligns and centers the model along X/Z
  4. Fixes inverted/inconsistent face normals
  5. Validates watertightness and outputs a structured topology report
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

_SYNAPSE_PYTHON_DIR = Path(__file__).resolve().parents[2] / "python"
if _SYNAPSE_PYTHON_DIR.is_dir() and str(_SYNAPSE_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_SYNAPSE_PYTHON_DIR))


def _validate_with_synapse_inspect(vertices: np.ndarray, faces: np.ndarray) -> dict[str, Any]:
    """Validate and summarize mesh geometry via ``synapse.inspect`` / ``@aether//geo``."""
    from synapse.bridge.aether_bridge import get_aether_geo

    geo = get_aether_geo()
    if geo is not None and hasattr(geo, "validate_manifold"):
        try:
            res = geo.validate_manifold(
                np.ascontiguousarray(vertices, dtype=np.float32),
                np.ascontiguousarray(faces, dtype=np.int32),
            )
            return {"backend": "aether_geo", "manifold": res}
        except (TypeError, ValueError, RuntimeError):
            pass
    from synapse.inspect.auto_fix import _audit_mesh

    return {
        "backend": "aether_geo" if geo is not None else "synapse_inspect_python",
        "audit": _audit_mesh(vertices, faces, backend="native" if geo is not None else "python"),
    }


def process_ai_mesh(
    input_path: str,
    output_path: str,
    min_component_ratio: float = 0.01,
    ground_align: bool = True,
    preserve_hierarchy: bool = False,
) -> dict[str, Any]:
    try:
        import trimesh
    except ImportError:
        print(
            "Error: 'trimesh' is required for mesh preprocessing. Please install with: pip install trimesh[easy]",
            file=sys.stderr,
        )
        sys.exit(1)

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"[MoldForge Ingest] Loading raw mesh: {input_path}")
    loaded = trimesh.load(input_path, force="scene" if preserve_hierarchy else "mesh")

    # Preserve multi-node hierarchy without collapsing into a single flat mesh (PLAN-0238 PR-238-04)
    if preserve_hierarchy and isinstance(loaded, trimesh.Scene):
        if len(loaded.geometry) == 0:
            raise ValueError("Empty geometry scene.")
        initial_verts = sum(
            len(g.vertices) for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)
        )
        initial_faces = sum(
            len(g.faces) for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)
        )
        for geom in loaded.geometry.values():
            if not isinstance(geom, trimesh.Trimesh):
                continue
            geom.remove_degenerate_faces()
            geom.remove_duplicate_faces()
            geom.remove_unreferenced_vertices()
            trimesh.repair.fix_inversion(geom)
            trimesh.repair.fix_winding(geom)
        bounds = loaded.bounds
        center = (bounds[0] + bounds[1]) / 2.0
        min_y = bounds[0][1]
        tx = np.array([-center[0], -min_y if ground_align else -center[1], -center[2]])
        tf = np.eye(4)
        tf[:3, 3] = tx
        loaded.apply_transform(tf)
        final_bounds = loaded.bounds
        extents = loaded.extents
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        loaded.export(output_path)
        node_names = list(loaded.graph.nodes_geometry)
        return {
            "input_path": input_path,
            "output_path": output_path,
            "preserved_hierarchy": True,
            "node_count": len(node_names),
            "initial_vertices": initial_verts,
            "initial_faces": initial_faces,
            "final_vertices": sum(
                len(g.vertices) for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)
            ),
            "final_faces": sum(
                len(g.faces) for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)
            ),
            "filtered_floaters": 0,
            "is_watertight": all(
                bool(g.is_watertight)
                for g in loaded.geometry.values()
                if isinstance(g, trimesh.Trimesh)
            ),
            "is_winding_consistent": all(
                bool(g.is_winding_consistent)
                for g in loaded.geometry.values()
                if isinstance(g, trimesh.Trimesh)
            ),
            "extents_meters": [float(extents[0]), float(extents[1]), float(extents[2])],
            "bounds_min": [
                float(final_bounds[0][0]),
                float(final_bounds[0][1]),
                float(final_bounds[0][2]),
            ],
            "bounds_max": [
                float(final_bounds[1][0]),
                float(final_bounds[1][1]),
                float(final_bounds[1][2]),
            ],
        }

    # Convert Scene to single Trimesh if necessary
    if isinstance(loaded, trimesh.Scene):
        if len(loaded.geometry) == 0:
            raise ValueError("Empty geometry scene.")
        mesh = trimesh.util.concatenate(
            [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        )
    else:
        mesh = loaded

    initial_verts = len(mesh.vertices)
    initial_faces = len(mesh.faces)

    # 1. Disconnected Component & Floater Filtering
    components = mesh.split(only_watertight=False)
    filtered_components = 0
    if len(components) > 1:
        min_face_count = max(10, int(initial_faces * min_component_ratio))
        valid_components = [c for c in components if len(c.faces) >= min_face_count]
        filtered_components = len(components) - len(valid_components)
        if valid_components:
            mesh = trimesh.util.concatenate(valid_components)
        else:
            mesh = max(components, key=lambda c: len(c.faces))

    # 2. Topology Repair: Degenerate Faces, Duplicates & Unreferenced Vertices
    mesh.remove_degenerate_faces()
    mesh.remove_duplicate_faces()
    mesh.remove_unreferenced_vertices()

    # 3. Normal Consistency Check & Fix
    trimesh.repair.fix_inversion(mesh)
    trimesh.repair.fix_winding(mesh)

    # 4. Grounding & Center Alignment
    bounds = mesh.bounds
    center = (bounds[0] + bounds[1]) / 2.0
    min_y = bounds[0][1]

    if ground_align:
        translation = np.array([-center[0], -min_y, -center[2]])
    else:
        translation = np.array([-center[0], -center[1], -center[2]])
    mesh.apply_translation(translation)

    # 5. Extract Final Diagnostics
    final_bounds = mesh.bounds
    extents = mesh.extents
    final_faces = len(mesh.faces)
    final_verts = len(mesh.vertices)
    report: dict[str, Any] = {
        "input_path": input_path,
        "output_path": output_path,
        "initial_vertices": initial_verts,
        "initial_faces": initial_faces,
        "final_vertices": final_verts,
        "final_faces": final_faces,
        "filtered_floaters": filtered_components,
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "synapse_validation": _validate_with_synapse_inspect(
            np.asarray(mesh.vertices, dtype=np.float32),
            np.asarray(mesh.faces, dtype=np.int32),
        ),
        "extents_meters": [float(extents[0]), float(extents[1]), float(extents[2])],
        "bounds_min": [
            float(final_bounds[0][0]),
            float(final_bounds[0][1]),
            float(final_bounds[0][2]),
        ],
        "bounds_max": [
            float(final_bounds[1][0]),
            float(final_bounds[1][1]),
            float(final_bounds[1][2]),
        ],
    }

    # 6. Save Normalized Mesh
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    mesh.export(output_path)

    print("\n[MoldForge Ingest] Normalization completed successfully:")
    print(
        f"  - Faces: {initial_faces:,} -> {final_faces:,} (Removed {initial_faces - final_faces} dirty/floater faces)"
    )
    print(f"  - Vertices: {initial_verts:,} -> {final_verts:,}")
    print(f"  - Watertight: {report['is_watertight']}")
    print(
        f"  - Bounding Box: {extents[0]:.3f}m x {extents[1]:.3f}m x {extents[2]:.3f}m (W x H x D)"
    )
    print(f"  - Exported To: {output_path}\n")

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="MoldForge AI Mesh Ingestion Preprocessor")
    parser.add_argument("input", help="Path to input raw AI mesh (.glb, .obj, .ply)")
    parser.add_argument("output", help="Path to output cleaned & normalized mesh (.glb, .obj)")
    parser.add_argument(
        "--min-ratio",
        type=float,
        default=0.01,
        help="Min component face ratio to keep (default: 0.01)",
    )
    parser.add_argument(
        "--no-ground", action="store_true", help="Do not align bottom of mesh to Y=0"
    )
    parser.add_argument(
        "--preserve-hierarchy",
        action="store_true",
        help="Preserve multi-node glTF scene graph instead of merging into a single flat mesh",
    )

    args = parser.parse_args()
    process_ai_mesh(
        args.input,
        args.output,
        min_component_ratio=args.min_ratio,
        ground_align=not args.no_ground,
        preserve_hierarchy=args.preserve_hierarchy,
    )


if __name__ == "__main__":
    main()
