"""RFC 0100 NEG-0100-07 AST gate: zero Python per-vertex/per-face loops in serving postprocess."""

from __future__ import annotations

import ast
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PROTECTED_SERVING_FILES = (
    _REPO_ROOT / "python" / "dervgen_serving" / "postprocess.py",
    _REPO_ROOT / "python" / "dervgen_serving" / "studio_adapters.py",
    _REPO_ROOT / "python" / "synapse" / "metrics" / "edge_flow.py",
    _REPO_ROOT / "python" / "synapse" / "metrics" / "rigging.py",
    _REPO_ROOT / "python" / "synapse" / "recon" / "geometry" / "fauna_priors.py",
)


def _find_python_loops(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            violations.append((node.lineno, type(node).__name__))
    return violations


def _find_forbidden_gpl_imports(source: str) -> list[tuple[int, str]]:
    tree = ast.parse(source)
    violations: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0].lower() == "pymeshlab":
                    violations.append((node.lineno, alias.name))
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0].lower() == "pymeshlab"
        ):
            violations.append((node.lineno, node.module))
    return violations


def test_serving_postprocess_has_zero_python_mesh_loops() -> None:
    """INV-0100-01 / NEG-0100-07 / G142-08: serving & fauna modules must have zero Python mesh loops."""
    for file_path in _PROTECTED_SERVING_FILES:
        assert file_path.is_file(), f"Missing protected file: {file_path}"
        source = file_path.read_text(encoding="utf-8")
        loops = _find_python_loops(source)
        assert not loops, (
            f"NEG-0100-07 violation: imperative Python loop(s) detected in {file_path.name}: {loops}. "
            "Delegate mesh/vertex/face iteration to compiled C++20 @aether//geo."
        )
        gpl_imports = _find_forbidden_gpl_imports(source)
        assert not gpl_imports, (
            f"GPL violation: forbidden pymeshlab import detected in {file_path.name}: {gpl_imports}."
        )


def test_ast_gate_rejects_injected_vertex_loop() -> None:
    """Self-verify that the AST gate catches a synthetic per-vertex Python fallback loop."""
    bad_snippet = (
        "def smooth_mesh(verts):\n"
        "    for i in range(len(verts)):\n"
        "        verts[i] = verts[i] * 0.5\n"
    )
    violations = _find_python_loops(bad_snippet)
    assert len(violations) == 1
    assert violations[0][1] == "For"
