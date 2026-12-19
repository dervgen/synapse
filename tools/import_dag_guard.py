#!/usr/bin/env python3
"""Import DAG guard — AST-based 5-Tier dependency and circular-dep scanner.

Scans all ``python/synapse/**/*.py`` and ``python/dervgen_serving/**/*.py``
files, builds a directed graph of ``synapse.<pkg>`` → ``synapse.<pkg>`` imports
(across ALL scopes — both module-level and local/lazy imports inside functions
and methods), runs Tarjan's SCC algorithm, and asserts:

  1. All SCCs are singletons (0 circular dependency cycles).
  2. No upward tier violation in the 5-tier architecture matrix
     (``tier[src] >= tier[dst]`` must hold for **every** import edge,
     including local/lazy function-body imports).
  3. Unidirectional package boundary: ``dervgen_serving`` may import
     ``synapse`` (and internal ``dervgen_serving`` modules without cycles),
     while ``synapse`` MUST NEVER import ``dervgen_serving``.

Tier Map::

    Tier 0: errors, telemetry, observability, fgpp, io, render_core, bridge
    Tier 1: style, metrics, models, orchestration
    Tier 2: adapters, audio_physio, composite, mocap, recon, refine, reverse, inspect, physics, couture, terrain
    Tier 3: bench, rsi, training, rl, morph
    Tier 4: pipeline, cli, viewer
    Downstream sidecar: python/dervgen_serving/ (depends unidirectionally on synapse)

Usage::

    python tools/import_dag_guard.py --check   # exit 0 if clean, 1 otherwise
    python tools/import_dag_guard.py            # print the DAG and violations
"""

from __future__ import annotations

import ast
import sys
from collections import defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# 5-Tier architecture map
# ---------------------------------------------------------------------------

TIER_MAP: dict[str, int] = {
    # Tier 0 — Foundation / zero-dep
    "errors": 0,
    "telemetry": 0,
    "observability": 0,
    "fgpp": 0,
    "render_core": 0,
    "bridge": 0,
    "io": 0,
    # Tier 1 — Shared services
    "style": 1,
    "metrics": 1,
    "models": 1,
    "orchestration": 1,
    # Tier 2 — Domain algorithms
    "adapters": 2,
    "audio_physio": 2,
    "composite": 2,
    "mocap": 2,
    "recon": 2,
    "refine": 2,
    "reverse": 2,
    "inspect": 2,
    "physics": 2,
    "couture": 2,
    "terrain": 2,
    # Tier 3 — Evaluation, training, generation & isolated legacy video shim
    "bench": 3,
    "rsi": 3,
    "training": 3,
    "rl": 3,
    "morph": 3,
    "video_legacy": 3,
    # Tier 4 — Entry points / orchestrators
    "pipeline": 4,
    "cli": 4,
    "viewer": 4,
}

# Packages prefixed with '_' (like _c_geometry) are private C extensions and
# are exempt from tier checks.
_PRIVATE_PREFIX = "_"

# Files allowed to use non-constant ``importlib.import_module(var)`` with an
# explicit ``# dag-guard: external-only`` annotation because they are dynamic
# external C++ extension loaders by design.
_DYNAMIC_IMPORT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "bridge/aether_bridge.py",
    }
)


# ---------------------------------------------------------------------------
# AST import visitor
# ---------------------------------------------------------------------------


def _extract_synapse_pkg(module_name: str) -> str | None:
    """Extract the top-level synapse sub-package from a dotted module name.

    >>> _extract_synapse_pkg("synapse.render_core.rasterizer")
    'render_core'
    >>> _extract_synapse_pkg("numpy")
    >>> _extract_synapse_pkg("synapse")
    """
    parts = module_name.split(".")
    if len(parts) >= 2 and parts[0] == "synapse":
        return parts[1]
    return None


def _resolve_relative_import(
    node_module: str | None,
    node_level: int,
    file_package: str,
) -> str | None:
    """Resolve a relative import to its absolute dotted module name.

    Args:
        node_module: The ``module`` field of ``ImportFrom`` AST node.
        node_level: Number of leading dots (0 = absolute, 1 = current pkg, etc.).
        file_package: The dotted package of the source file
            (e.g. ``synapse.bridge`` for ``synapse/bridge/backend.py``).

    Returns:
        Fully qualified module name or None if unresolvable.
    """
    if node_level == 0:
        return node_module

    parts = file_package.split(".")
    # Go up `level` packages
    if node_level > len(parts):
        return None
    base = ".".join(parts[: len(parts) - node_level + 1])
    if node_module:
        return f"{base}.{node_module}"
    return base


class _ImportVisitor(ast.NodeVisitor):
    """Collect all ``synapse.<pkg>`` imports from an AST.

    Distinguishes between module-level imports (``is_toplevel=True``)
    and lazy imports inside function/method/class bodies.  Both contribute
    to cycle detection, but only module-level imports are subject to
    tier enforcement.
    """

    def __init__(
        self,
        source_pkg: str,
        file_package: str = "",
        source_lines: list[str] | None = None,
        rel_posix: str = "",
    ) -> None:
        self.source_pkg = source_pkg
        self.file_package = file_package
        self._source_lines = source_lines or []
        self._rel_posix = rel_posix
        # All edges (for cycle detection)
        self.edges: set[tuple[str, str]] = set()
        # Only module-level edges (for tier enforcement)
        self.toplevel_edges: set[tuple[str, str]] = set()
        self.errors: list[str] = []
        self._scope_depth: int = 0  # 0 = module level

    def _has_inline_suppression(self, lineno: int) -> bool:
        """Check whether an allowlisted file line has ``dag-guard: external-only``.

        Non-allowlisted files cannot bypass dynamic import detection via inline comments.
        """
        if self._rel_posix not in _DYNAMIC_IMPORT_ALLOWLIST:
            return False
        if 1 <= lineno <= len(self._source_lines):
            return "dag-guard: external-only" in self._source_lines[lineno - 1]
        return False

    def _record(self, module_name: str | None) -> None:
        if module_name is None:
            return
        target_pkg = _extract_synapse_pkg(module_name)
        if target_pkg and target_pkg != self.source_pkg:
            edge = (self.source_pkg, target_pkg)
            self.edges.add(edge)
            if self._scope_depth == 0:
                self.toplevel_edges.add(edge)

    # Track function/method/class scope depth
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._scope_depth += 1
        self.generic_visit(node)
        self._scope_depth -= 1

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._scope_depth += 1
        self.generic_visit(node)
        self._scope_depth -= 1

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._record(alias.name)
            # Intercept bare `import synapse` in non-__init__.py modules
            # to prevent PEP 562 __getattr__ DAG bypass
            if alias.name == "synapse" and self.source_pkg != "__init__":
                self.errors.append(
                    f"Bare 'import synapse' at line {node.lineno} "
                    f"(bypasses DAG via PEP 562 __getattr__)"
                )
            if alias.name == "dervgen_serving" or alias.name.startswith("dervgen_serving."):
                scope_label = "top-level" if self._scope_depth == 0 else "local"
                self.errors.append(
                    f"Forbidden {scope_label} cross-package import '{alias.name}' at line {node.lineno} "
                    f"(synapse must not depend on downstream dervgen_serving)"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        # Resolve relative imports (node.level > 0) to absolute paths
        if node.level > 0:
            resolved = _resolve_relative_import(
                node.module,
                node.level,
                self.file_package,
            )
            if resolved:
                if resolved == "synapse" and node.names:
                    for alias in node.names:
                        self._record(f"synapse.{alias.name}")
                else:
                    self._record(resolved)
        elif node.module:
            if node.module == "dervgen_serving" or node.module.startswith("dervgen_serving."):
                scope_label = "top-level" if self._scope_depth == 0 else "local"
                self.errors.append(
                    f"Forbidden {scope_label} cross-package import 'from {node.module}' at line {node.lineno} "
                    f"(synapse must not depend on downstream dervgen_serving)"
                )
            if node.module == "synapse":
                for alias in node.names:
                    self._record(f"synapse.{alias.name}")
            else:
                self._record(node.module)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func = node.func
        module_name: str | None = None
        is_dynamic_non_constant = False

        # Detect builtins.__import__("x") — attribute-based __import__ bypass
        is_import_builtin = False
        if isinstance(func, ast.Attribute) and func.attr == "__import__":
            is_import_builtin = True

        if (isinstance(func, ast.Name) and func.id == "__import__") or is_import_builtin:
            # Check positional args
            if (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                module_name = node.args[0].value
            elif node.args:
                is_dynamic_non_constant = True
            # Also check name= keyword argument
            if module_name is None and not is_dynamic_non_constant:
                for kw in node.keywords:
                    if kw.arg == "name":
                        if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            module_name = kw.value.value
                        else:
                            is_dynamic_non_constant = True
                        break
        elif isinstance(func, ast.Name) and func.id == "import_module":
            if (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                val = node.args[0].value
                if val.startswith("."):
                    # Relative import_module(".x", pkg) — resolve via 2nd arg
                    pkg_arg: str | None = None
                    if (
                        len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                    ):
                        pkg_arg = node.args[1].value
                    else:
                        for kw in node.keywords:
                            if (
                                kw.arg == "package"
                                and isinstance(kw.value, ast.Constant)
                                and isinstance(kw.value.value, str)
                            ):
                                pkg_arg = kw.value.value
                                break
                    if pkg_arg is not None:
                        # Resolve: e.g. import_module(".fgpp", "synapse") -> "synapse.fgpp"
                        level = len(val) - len(val.lstrip("."))
                        rel_mod = val.lstrip(".")
                        parts = pkg_arg.split(".")
                        if level <= len(parts):
                            base = ".".join(parts[: len(parts) - level + 1])
                            module_name = f"{base}.{rel_mod}" if rel_mod else base
                        else:
                            is_dynamic_non_constant = True
                    else:
                        is_dynamic_non_constant = True
                else:
                    module_name = val
            elif node.args and isinstance(node.args[0], ast.JoinedStr):
                first_val = node.args[0].values[0] if node.args[0].values else None
                if isinstance(first_val, ast.Constant) and isinstance(first_val.value, str):
                    if first_val.value.startswith("synapse.") and self.source_pkg == "__init__":
                        # Known aggregator pattern in __init__.py — not a violation
                        pass
                    elif first_val.value.startswith("synapse."):
                        is_dynamic_non_constant = True
                    else:
                        is_dynamic_non_constant = True
                else:
                    is_dynamic_non_constant = True
            elif node.args:
                is_dynamic_non_constant = True
        elif isinstance(func, ast.Attribute) and func.attr == "import_module":
            if (
                node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                val = node.args[0].value
                if val.startswith("."):
                    # Relative import_module(".x", pkg) via attribute form
                    pkg_arg_attr: str | None = None
                    if (
                        len(node.args) >= 2
                        and isinstance(node.args[1], ast.Constant)
                        and isinstance(node.args[1].value, str)
                    ):
                        pkg_arg_attr = node.args[1].value
                    else:
                        for kw in node.keywords:
                            if (
                                kw.arg == "package"
                                and isinstance(kw.value, ast.Constant)
                                and isinstance(kw.value.value, str)
                            ):
                                pkg_arg_attr = kw.value.value
                                break
                    if pkg_arg_attr is not None:
                        level = len(val) - len(val.lstrip("."))
                        rel_mod = val.lstrip(".")
                        parts = pkg_arg_attr.split(".")
                        if level <= len(parts):
                            base = ".".join(parts[: len(parts) - level + 1])
                            module_name = f"{base}.{rel_mod}" if rel_mod else base
                        else:
                            is_dynamic_non_constant = True
                    else:
                        is_dynamic_non_constant = True
                else:
                    module_name = val
            elif node.args and isinstance(node.args[0], ast.JoinedStr):
                # f-string: extract constant prefix to see if it starts
                # with "synapse." (common pattern in __init__.py __getattr__)
                first_val = node.args[0].values[0] if node.args[0].values else None
                if isinstance(first_val, ast.Constant) and isinstance(first_val.value, str):
                    if first_val.value.startswith("synapse.") and self.source_pkg == "__init__":
                        # Known aggregator pattern in __init__.py — not a violation
                        pass
                    elif first_val.value.startswith("synapse."):
                        is_dynamic_non_constant = True
                    else:
                        is_dynamic_non_constant = True
                else:
                    is_dynamic_non_constant = True
            elif node.args:
                is_dynamic_non_constant = True

        if is_dynamic_non_constant and not self._has_inline_suppression(node.lineno):
            self.errors.append(f"Non-constant dynamic import at line {node.lineno}")

        if module_name is not None:
            if module_name == "dervgen_serving" or module_name.startswith("dervgen_serving."):
                scope_label = "top-level" if self._scope_depth == 0 else "local"
                self.errors.append(
                    f"Forbidden {scope_label} dynamic cross-package import '{module_name}' "
                    f"at line {node.lineno} (synapse must not depend on downstream dervgen_serving)"
                )
            self._record(module_name)
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# Scan all synapse files
# ---------------------------------------------------------------------------


def scan_import_dag(
    root: Path,
) -> tuple[set[tuple[str, str]], set[tuple[str, str]], dict[str, set[str]], list[str]]:
    """Scan ``root/python/synapse/`` and return (all_edges, toplevel_edges, pkg_files, errors).

    Returns
    -------
    all_edges:
        Set of (source_pkg, target_pkg) directed edges (all scopes).
    toplevel_edges:
        Set of (source_pkg, target_pkg) edges from module-level imports only.
    pkg_files:
        Mapping from package name to set of .py file paths (for diagnostics).
    errors:
        List of fatal error strings (SyntaxError, non-constant dynamic imports).
    """
    synapse_dir = root / "python" / "synapse"
    if not synapse_dir.is_dir():
        print(f"ERROR: {synapse_dir} does not exist", file=sys.stderr)
        sys.exit(2)

    all_edges: set[tuple[str, str]] = set()
    toplevel_edges: set[tuple[str, str]] = set()
    pkg_files: dict[str, set[str]] = defaultdict(set)
    all_errors: list[str] = []

    for py_file in sorted(synapse_dir.rglob("*.py")):
        rel = py_file.relative_to(synapse_dir)
        parts = rel.parts

        # Determine the source sub-package
        if len(parts) < 2:
            # synapse/__init__.py or top-level synapse module (e.g. synapse/errors.py)
            source_pkg = "__init__" if py_file.name == "__init__.py" else py_file.stem
        else:
            source_pkg = parts[0]

        pkg_files[source_pkg].add(str(rel))

        # Compute the dotted package path for relative import resolution
        file_package = "synapse." + ".".join(rel.parent.parts) if rel.parent.parts else "synapse"

        try:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
        except SyntaxError as exc:
            all_errors.append(f"SyntaxError in {rel}: {exc}")
            continue
        except UnicodeDecodeError as exc:
            all_errors.append(f"UnicodeDecodeError in {rel}: {exc} (UTF-8 required)")
            continue

        rel_posix = rel.as_posix()
        visitor = _ImportVisitor(
            source_pkg,
            file_package,
            source_lines=source.splitlines(),
            rel_posix=rel_posix,
        )
        visitor.visit(tree)
        all_edges.update(visitor.edges)
        toplevel_edges.update(visitor.toplevel_edges)
        for err in visitor.errors:
            all_errors.append(f"{rel}: {err}")

    # Also scan downstream python/dervgen_serving/ for syntax, UTF-8, and valid synapse imports
    serving_dir = root / "python" / "dervgen_serving"
    if serving_dir.is_dir():
        for py_file in sorted(serving_dir.rglob("*.py")):
            rel_s = py_file.relative_to(serving_dir)
            try:
                source = py_file.read_text(encoding="utf-8")
                tree = ast.parse(source, filename=str(py_file))
            except SyntaxError as exc:
                all_errors.append(f"dervgen_serving/{rel_s}: SyntaxError: {exc}")
                continue
            except UnicodeDecodeError as exc:
                all_errors.append(f"dervgen_serving/{rel_s}: UnicodeDecodeError: {exc}")
                continue
            for node in ast.walk(tree):
                imported_mods: list[str] = []
                if isinstance(node, ast.Import):
                    imported_mods.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported_mods.append(node.module)
                for mod_name in imported_mods:
                    syn_pkg = _extract_synapse_pkg(mod_name)
                    if (
                        syn_pkg
                        and not syn_pkg.startswith(_PRIVATE_PREFIX)
                        and syn_pkg not in TIER_MAP
                    ):
                        all_errors.append(
                            f"dervgen_serving/{rel_s}: imports unregistered synapse package {syn_pkg!r}"
                        )

    return all_edges, toplevel_edges, dict(pkg_files), all_errors


# ---------------------------------------------------------------------------
# Tarjan's SCC algorithm
# ---------------------------------------------------------------------------


def _tarjan_scc(
    vertices: set[str],
    edges: set[tuple[str, str]],
) -> list[list[str]]:
    """Run Tarjan's algorithm and return all SCCs (largest first)."""
    adj: dict[str, list[str]] = defaultdict(list)
    for u, v in edges:
        adj[u].append(v)

    index_counter = [0]
    stack: list[str] = []
    on_stack: set[str] = set()
    lowlink: dict[str, int] = {}
    index: dict[str, int] = {}
    result: list[list[str]] = []

    def strongconnect(v: str) -> None:
        index[v] = index_counter[0]
        lowlink[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack.add(v)

        for w in adj.get(v, []):
            if w not in index:
                strongconnect(w)
                lowlink[v] = min(lowlink[v], lowlink[w])
            elif w in on_stack:
                lowlink[v] = min(lowlink[v], index[w])

        if lowlink[v] == index[v]:
            component: list[str] = []
            while True:
                w = stack.pop()
                on_stack.discard(w)
                component.append(w)
                if w == v:
                    break
            result.append(sorted(component))

    for v in sorted(vertices):
        if v not in index:
            strongconnect(v)

    return sorted(result, key=lambda c: (-len(c), c))


# ---------------------------------------------------------------------------
# 5-Tier validation
# ---------------------------------------------------------------------------


def check_tier_violations(
    edges: set[tuple[str, str]],
) -> tuple[list[tuple[str, str, int, int]], list[str]]:
    """Check for upward tier violations across all import edges (including local scopes).

    Every import edge in Synapse must satisfy tier[src] >= tier[dst] with zero
    exemptions or upward bypasses.

    Returns:
        (tier_violations, unregistered_package_errors)
    """
    violations: list[tuple[str, str, int, int]] = []
    unregistered: list[str] = []

    for src, dst in sorted(edges):
        # Skip the top-level __init__ aggregator
        if src == "__init__" or dst == "__init__":
            continue
        # Skip private C extensions
        if src.startswith(_PRIVATE_PREFIX) or dst.startswith(_PRIVATE_PREFIX):
            continue

        src_tier = TIER_MAP.get(src)
        dst_tier = TIER_MAP.get(dst)

        if src_tier is None:
            unregistered.append(f"Source package {src!r} is not registered in TIER_MAP")
            continue
        if dst_tier is None:
            unregistered.append(f"Target package {dst!r} is not registered in TIER_MAP")
            continue

        if src_tier < dst_tier:
            violations.append((src, dst, src_tier, dst_tier))

    return violations, sorted(set(unregistered))


# ---------------------------------------------------------------------------
# Validation (public API)
# ---------------------------------------------------------------------------


def _scan_pkg_file_cycles(pkg_root: Path) -> list[list[str]]:
    """Run file-level Tarjan SCC over all runtime imports (excl. TYPE_CHECKING) in *pkg_root*."""
    if not pkg_root.is_dir():
        return []
    py_files: dict[str, Path] = {}
    for p in sorted(pkg_root.rglob("*.py")):
        rel = p.relative_to(pkg_root.parent).with_suffix("")
        parts = list(rel.parts)
        mod = ".".join(parts[:-1]) if parts[-1] == "__init__" else ".".join(parts)
        py_files[mod] = p

    edges: set[tuple[str, str]] = set()

    def _resolve(
        cur_mod: str,
        is_init: bool,
        module: str | None,
        level: int,
        names: list[str],
    ) -> list[str]:
        targets: list[str] = []
        if level > 0:
            cur_parts = cur_mod.split(".")
            base = cur_parts if is_init else cur_parts[:-1]
            up = level - 1
            base = base[: len(base) - up] if up > 0 else base
            prefix = ".".join(base)
            full = f"{prefix}.{module}" if module else prefix
        else:
            full = module or ""
        if full in py_files:
            targets.append(full)
        for nm in names:
            cand = f"{full}.{nm}" if full else nm
            if cand in py_files:
                targets.append(cand)
        return targets

    def _walk(node: ast.AST, cur_mod: str, is_init: bool) -> None:
        if isinstance(node, ast.If):
            test = node.test
            if (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
                isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
            ):
                return
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in py_files and alias.name != cur_mod:
                    edges.add((cur_mod, alias.name))
            return
        if isinstance(node, ast.ImportFrom):
            for tgt in _resolve(
                cur_mod, is_init, node.module, node.level, [a.name for a in node.names]
            ):
                if tgt != cur_mod:
                    edges.add((cur_mod, tgt))
            return
        for child in ast.iter_child_nodes(node):
            _walk(child, cur_mod, is_init)

    for mod, p in py_files.items():
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except (SyntaxError, UnicodeDecodeError):
            continue
        _walk(tree, mod, p.name == "__init__.py")

    sccs = _tarjan_scc(set(py_files.keys()), edges)
    return [sorted(scc) for scc in sccs if len(scc) > 1]


# ---------------------------------------------------------------------------
# PLAN-0239 AST Redlines (NEG-239-10)
# ---------------------------------------------------------------------------

_FORBIDDEN_SERVING_TRAIN_PKGS: frozenset[str] = frozenset({"training", "rl", "rsi"})

# True perceptual aesthetic judges that must never import software clay rasterizers.
# Note: inspect/model_evaluator.py & pipeline/recon_e2e_eval.py are CPU geometry/silhouette
# preview evaluators (not real PBR perceptual judges) and must not claim real PBR signoff.
_PERCEPTUAL_JUDGE_FILES: frozenset[str] = frozenset(
    {
        "inspect/jev_critic.py",
        "inspect/face_jev_critic.py",
        "metrics/image_quality.py",
        "metrics/face_texture.py",
        "pipeline/hybrid_3d_pipelines.py",
    }
)

_FORBIDDEN_SYNAPSE_STRING_LITERALS: tuple[tuple[str, str], ...] = (
    ("/api/v1/donor-templates/query", "direct asset-vault donor HTTP query (NEG-239-10)"),
    ("/api/v1/projects", "direct render-farm project HTTP submission (NEG-239-10)"),
    ("packages/mcp-server/dist/cli.js", "Node.js forgekit-mcp subprocess path (NEG-239-10)"),
    ("FORGEKIT_MCP_CLI", "Node.js forgekit-mcp env discovery (NEG-239-10)"),
)


_TOPIC04_PRODUCTION_STAGE_FILES: frozenset[str] = frozenset(
    {
        "pipeline/stages/blueprint.py",
        "pipeline/stages/core.py",
        "pipeline/stages/human_detail.py",
        "pipeline/stages/inspect.py",
        "pipeline/stages/recon.py",
        "pipeline/stages/refine.py",
        "pipeline/stages/workflow.py",
    }
)

_TOPIC04_PRODUCTION_PKGS: frozenset[str] = frozenset(
    {"recon", "mocap", "inspect", "terrain", "reverse"}
)


def _extract_imported_modules_incl_importlib(node: ast.AST) -> list[str]:
    mods: list[str] = []
    if isinstance(node, ast.Import):
        mods.extend(a.name for a in node.names)
    elif isinstance(node, ast.ImportFrom) and node.module:
        mods.append(node.module)
    elif isinstance(node, ast.Call):
        fn = node.func
        is_import_mod = (isinstance(fn, ast.Name) and fn.id == "import_module") or (
            isinstance(fn, ast.Attribute) and fn.attr == "import_module"
        )
        if (
            is_import_mod
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            mods.append(node.args[0].value)
    return mods


def check_plan0239_ast_redlines(root: Path) -> list[str]:
    """Enforce NEG-239-10 / Topic 04/08 AST isolation redlines across python/synapse and python/dervgen_serving."""
    redline_errors: list[str] = []
    synapse_root = root / "python" / "synapse"
    serving_root = root / "python" / "dervgen_serving"

    if (serving_root / "morph_http.py").exists():
        redline_errors.append(
            "NEG-239-10: python/dervgen_serving/morph_http.py must remain retired (moved to forgekit@0.29.1)."
        )

    # 1. dervgen_serving (Topic 04 production sidecar) MUST NEVER import synapse.{training,rl,rsi}
    if serving_root.is_dir():
        for py_path in sorted(serving_root.rglob("*.py")):
            try:
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            except (SyntaxError, UnicodeDecodeError):
                continue
            rel = py_path.relative_to(root).as_posix()
            for node in ast.walk(tree):
                for m in _extract_imported_modules_incl_importlib(node):
                    pkg = _extract_synapse_pkg(m)
                    if pkg in _FORBIDDEN_SERVING_TRAIN_PKGS:
                        redline_errors.append(
                            f"NEG-239-10 (Topic 04/08): {rel}:{getattr(node, 'lineno', 0)} "
                            f"imports forbidden training/RL package {m!r}."
                        )

    # 2. python/synapse: zero direct asset-vault/render-farm HTTP literals, zero Node.js MCP spawning,
    #    Topic 04/08 firewall across production modules, and perceptual judges never import clay rasterizers.
    if synapse_root.is_dir():
        for py_path in sorted(synapse_root.rglob("*.py")):
            try:
                tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            except (SyntaxError, UnicodeDecodeError):
                continue
            rel_syn = py_path.relative_to(synapse_root).as_posix()
            top_pkg = rel_syn.split("/", 1)[0]
            is_topic04_module = (
                rel_syn in ("pipeline/hybrid_3d_pipelines.py", "pipeline/bundle_worker.py")
                or rel_syn in _TOPIC04_PRODUCTION_STAGE_FILES
                or top_pkg in _TOPIC04_PRODUCTION_PKGS
            )
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for lit, reason in _FORBIDDEN_SYNAPSE_STRING_LITERALS:
                        if lit in node.value:
                            redline_errors.append(
                                f"NEG-239-10: python/synapse/{rel_syn}:{node.lineno} contains {lit!r} ({reason})."
                            )
                if is_topic04_module:
                    for mt4 in _extract_imported_modules_incl_importlib(node):
                        if _extract_synapse_pkg(mt4) in _FORBIDDEN_SERVING_TRAIN_PKGS:
                            redline_errors.append(
                                f"NEG-239-11 (Topic 04/08): python/synapse/{rel_syn}:{getattr(node, 'lineno', 0)} "
                                f"imports forbidden training/RL package {mt4!r}."
                            )
                if rel_syn in _PERCEPTUAL_JUDGE_FILES:
                    mods_j: list[str] = []
                    if isinstance(node, ast.Import):
                        mods_j.extend(a.name for a in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        mods_j.append(node.module)
                        for alias in node.names:
                            mods_j.append(f"{node.module}.{alias.name}")
                    for mj in mods_j:
                        if "render_core.rasterizer" in mj or "render_core.ortho_clay" in mj:
                            redline_errors.append(
                                f"NEG-239-10: perceptual judge python/synapse/{rel_syn}:{getattr(node, 'lineno', 0)} "
                                f"imports software clay rasterizer {mj!r}."
                            )

    # 3. PR-M106-01 (NEG-M106-01): synapse.reverse must never spawn host agent CLI subprocesses.
    reverse_dir = root / "python" / "synapse" / "reverse"
    if reverse_dir.is_dir():
        for py_file in sorted(reverse_dir.rglob("*.py")):
            if py_file.name == "__pycache__":
                continue
            try:
                src = py_file.read_text(encoding="utf-8")
                tree = ast.parse(src, filename=str(py_file))
            except (UnicodeDecodeError, SyntaxError):
                continue
            rel = py_file.relative_to(root).as_posix()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import) and any(
                    a.name == "subprocess" or a.name.startswith("subprocess.") for a in node.names
                ):
                    redline_errors.append(
                        f"NEG-M106-01: {rel}:{getattr(node, 'lineno', 0)} "
                        "imports forbidden 'subprocess' in Tier-2 synapse.reverse."
                    )
                elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
                    redline_errors.append(
                        f"NEG-M106-01: {rel}:{getattr(node, 'lineno', 0)} "
                        "imports from forbidden 'subprocess' in Tier-2 synapse.reverse."
                    )
    return redline_errors


def validate(
    root: Path,
) -> tuple[list[list[str]], list[tuple[str, str, int, int]], set[tuple[str, str]], list[str]]:
    """Validate the import DAG across all scopes.

    Returns
    -------
    cycles:
        List of SCCs with more than 1 member (circular dependencies).
    tier_violations:
        Edges (from any scope) that violate the 5-tier unidirectional rule.
    all_edges:
        Complete edge set for diagnostics (all scopes).
    errors:
        Fatal errors (SyntaxError, non-constant dynamic imports, unregistered packages).
    """
    all_edges, _toplevel_edges, pkg_files, errors = scan_import_dag(root)

    # Verify all discovered sub-packages in pkg_files are registered in TIER_MAP
    for pkg_name in sorted(pkg_files.keys()):
        if pkg_name == "__init__" or pkg_name.startswith(_PRIVATE_PREFIX):
            continue
        if pkg_name not in TIER_MAP:
            errors.append(
                f"Discovered sub-package {pkg_name!r} (files: {sorted(pkg_files[pkg_name])[:3]}) "
                f"is not registered in TIER_MAP"
            )

    all_pkgs = set()
    for u, v in all_edges:
        all_pkgs.add(u)
        all_pkgs.add(v)

    # Check for unregistered packages in TIER_MAP
    for pkg in sorted(all_pkgs):
        if pkg == "__init__" or pkg.startswith(_PRIVATE_PREFIX):
            continue
        if pkg not in TIER_MAP:
            errors.append(
                f"Package {pkg!r} is not registered in TIER_MAP (add it to TIER_MAP or mark as private)"
            )

    sccs = _tarjan_scc(all_pkgs, all_edges)
    cycles = [scc for scc in sccs if len(scc) > 1]
    cycles.extend(_scan_pkg_file_cycles(root / "python" / "synapse"))
    cycles.extend(_scan_pkg_file_cycles(root / "python" / "dervgen_serving"))
    tier_violations, unreg = check_tier_violations(all_edges)
    errors = errors + unreg + check_plan0239_ast_redlines(root)

    return cycles, tier_violations, all_edges, errors


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point for ``python tools/import_dag_guard.py [--check]``."""
    check_mode = "--check" in sys.argv

    # Find repo root: tools/import_dag_guard.py → repo root is parent of tools/
    script_dir = Path(__file__).resolve().parent
    root = script_dir.parent

    cycles, tier_violations, all_edges, errors = validate(root)

    if not check_mode:
        print("=== Import DAG Edges ===")
        for u, v in sorted(all_edges):
            print(f"  {u} → {v}")
        print()

    failed = False

    if errors:
        print(f"FAIL: {len(errors)} fatal error(s):")
        for err in errors:
            print(f"  {err}")
        failed = True

    if cycles:
        print(f"FAIL: {len(cycles)} circular dependency cycle(s) found:")
        for scc in cycles:
            print(f"  CYCLE: {' → '.join(scc)} → {scc[0]}")
        failed = True
    else:
        if not check_mode:
            print("OK: No circular dependencies found.")

    if tier_violations:
        print(
            f"FAIL: {len(tier_violations)} tier violation(s) "
            f"(upward cross-tier imports across all scopes):"
        )
        for src, dst, s_tier, d_tier in tier_violations:
            print(f"  {src} (T{s_tier}) → {dst} (T{d_tier})")
        failed = True
    else:
        if not check_mode:
            print("OK: No tier violations found.")

    if failed:
        sys.exit(1)
    else:
        if check_mode:
            print("OK: import DAG is clean.")
        sys.exit(0)


if __name__ == "__main__":
    main()
