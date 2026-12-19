#!/usr/bin/env python3
# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Repository-wide entropy, security, SPDX SSOT & baseline integrity AST guard (PR-M96-03 / NEG-V8-08).

Checks 4 invariant classes across the repository:
  1. **Security AST Guard** (``python/``):
     - Bans direct ``urllib.request.urlopen`` outside ``python/synapse/bridge/http_security.py``.
     - Bans unbounded ``zlib.decompress(...)`` (must use incremental ``zlib.decompressobj().decompress(..., max_bytes)``).
     - Bans ``allow_pickle=True`` on any ``np.load`` / loader call.
     - Bans ``subprocess.*(..., shell=True)`` and non-allowlisted ``shlex.split`` external command execution.
  2. **Single-SSOT SPDX Guard** (``python/``):
     - Bans redefining commercial SPDX license literal allowlists outside ``python/synapse/models/spdx.py``.
  3. **LOC Entropy Ratchet Guard** (``python/`` & ``scripts/``):
     - Enforces ``<= 800 LOC`` on all new/non-legacy ``python/`` modules and ``<= 300 LOC`` on ``scripts/``.
     - Prevents legacy monoliths listed in ``tools/loc_entropy_ratchet.json`` from growing by even 1 line.
  4. **Baseline Integrity Guard** (``benchmarks/*/baseline*.json``, ``data/baselines/**/*.json``):
     - Enforces strict RFC-8259 JSON (bans ``NaN``, ``Infinity``, ``-Infinity``).
     - Enforces ``provenance_tier ∈ {"Tier-S", "Tier-C", "Tier-G"}``.
     - Bans ``is_synthetic_fixture: true`` inside any ``Tier-G`` baseline or leaderboard ``real_overall_winner``.

Exit codes:
  - ``0``: All 4 guard suites passed.
  - ``10``: One or more hygiene/security/integrity violations detected.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_PROVENANCE_TIERS: frozenset[str] = frozenset({"Tier-S", "Tier-C", "Tier-G"})

_URLOPEN_ALLOWLIST: frozenset[str] = frozenset(
    {
        "python/synapse/bridge/http_security.py",
    }
)

_SHLEX_SPLIT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "python/dervgen_serving/_adapters/couture.py",
        "python/dervgen_serving/_studio/security.py",
        "python/dervgen_serving/hymotion_adapter.py",
        "python/synapse/mocap/motion_extract.py",
        "python/synapse/cli/_morph.py",
        "python/synapse/pipeline/stages/workflow.py",
    }
)

_SPDX_SSOT_FILE = "python/synapse/models/spdx.py"


@dataclass(frozen=True)
class HygieneViolation:
    """Single rule violation detected by the architecture hygiene guard."""

    rule_id: str
    path: str
    line: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "path": self.path,
            "line": self.line,
            "message": self.message,
        }


@dataclass
class GuardReport:
    """Aggregated outcome across all 4 architecture hygiene guards."""

    repo_root: str
    violations: list[HygieneViolation] = field(default_factory=list)
    scanned_python_files: int = 0
    scanned_script_files: int = 0
    scanned_baseline_files: int = 0

    def to_dict(self) -> dict[str, Any]:
        exit_code = 10 if self.violations else 0
        out: dict[str, Any] = {
            "schema_version": "1.0.0",
            "repo_root": self.repo_root,
            "status": "failed" if self.violations else "ok",
            "exit_code": exit_code,
            "summary": {
                "python_files": self.scanned_python_files,
                "script_files": self.scanned_script_files,
                "baseline_files": self.scanned_baseline_files,
                "violation_count": len(self.violations),
            },
            "violations": [v.to_dict() for v in self.violations],
        }
        if self.violations:
            out["agent_fix_hint"] = (
                "Fix all listed architecture/security/entropy/baseline violations before committing."
            )
        return out


def _dotted_call_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parent = _dotted_call_name(func.value)
        return f"{parent}.{func.attr}" if parent else func.attr
    return ""


_MECHANICAL_SPLIT_FILENAME_RE = re.compile(
    r"^(?:part_\d+|.*_(?:core|runner)_\d+|_v2a_stage\d+)\.py$"
)


def _scan_security_and_spdx(repo_root: Path, rel_path: str, src: str) -> list[HygieneViolation]:
    violations: list[HygieneViolation] = []
    if rel_path.startswith("python/") and _MECHANICAL_SPLIT_FILENAME_RE.match(Path(rel_path).name):
        violations.append(
            HygieneViolation(
                "ARCH-MECH-SPLIT",
                rel_path,
                1,
                f"Mechanical split filename '{Path(rel_path).name}' is banned under python/; use a domain-cohesive module name.",
            )
        )
    try:
        tree = ast.parse(src, filename=rel_path)
    except SyntaxError as exc:
        return [
            HygieneViolation(
                "SEC-SYNTAX",
                rel_path,
                int(exc.lineno or 1),
                f"Python syntax error: {exc.msg}",
            )
        ]

    # 0. Raw GLB / PNG magic constants outside canonical python/synapse/io/
    if rel_path.startswith("python/") and not rel_path.startswith("python/synapse/io/"):
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant):
                const_val = node.value
                if const_val == 0x46546C67 or const_val == b"glTF":
                    violations.append(
                        HygieneViolation(
                            "IO-RAW-CODEC",
                            rel_path,
                            node.lineno,
                            "Raw GLB magic literal outside python/synapse/io/; import GLB_MAGIC / GLB_MAGIC_BYTES from synapse.io.glb.",
                        )
                    )
                elif const_val == b"\x89PNG\r\n\x1a\n":
                    violations.append(
                        HygieneViolation(
                            "IO-RAW-CODEC",
                            rel_path,
                            node.lineno,
                            "Raw PNG signature literal outside python/synapse/io/; use encode_png_stdlib() / PNG_MAGIC from synapse.io.png.",
                        )
                    )

    urlopen_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = _dotted_call_name(node.func)
            # 1a. Direct urllib.request.urlopen / opener.open outside http_security.py
            if (
                fn in ("urlopen", "urllib.request.urlopen", "request.urlopen")
                and rel_path not in _URLOPEN_ALLOWLIST
            ):
                urlopen_lines.add(node.lineno)
                violations.append(
                    HygieneViolation(
                        "SEC-URLOPEN",
                        rel_path,
                        node.lineno,
                        f"Direct '{fn}' is banned outside {_SPDX_SSOT_FILE.replace('models/spdx.py', 'bridge/http_security.py')}; use safe_urlopen().",
                    )
                )
            if (
                fn == "opener.open" or fn.endswith("_opener.open") or fn == "build_opener"
            ) and rel_path not in _URLOPEN_ALLOWLIST:
                violations.append(
                    HygieneViolation(
                        "SEC-OPENER-OPEN",
                        rel_path,
                        node.lineno,
                        f"Direct '{fn}' bypasses pinned-IP SSRF protection; use safe_urlopen() from synapse.bridge.http_security.",
                    )
                )
            # 1b. Unbounded zlib.decompress
            if fn == "zlib.decompress":
                violations.append(
                    HygieneViolation(
                        "SEC-ZLIB-UNBOUNDED",
                        rel_path,
                        node.lineno,
                        "Unbounded 'zlib.decompress' is banned; use zlib.decompressobj().decompress(data, max_bytes + 1).",
                    )
                )
            # 1c. Raw pickle.load / pickle.loads and torch.load(..., weights_only=False)
            if fn in (
                "pickle.load",
                "pickle.loads",
                "_pickle.load",
                "_pickle.loads",
                "cPickle.load",
                "cPickle.loads",
            ):
                violations.append(
                    HygieneViolation(
                        "SEC-PICKLE",
                        rel_path,
                        node.lineno,
                        f"Direct '{fn}' is banned (remote code execution risk); use .npz/.json or a restricted Unpickler.",
                    )
                )
            if fn in ("torch.load", "torch_mod.load"):
                wo_kw = next((kw for kw in node.keywords if kw.arg == "weights_only"), None)
                if wo_kw is None or not (
                    isinstance(wo_kw.value, ast.Constant) and wo_kw.value.value is True
                ):
                    violations.append(
                        HygieneViolation(
                            "SEC-TORCH-LOAD",
                            rel_path,
                            node.lineno,
                            f"'{fn}' must explicitly pass weights_only=True to prevent pickle RCE.",
                        )
                    )
            # 1c. allow_pickle=True
            for kw in node.keywords:
                if (
                    kw.arg == "allow_pickle"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                ):
                    violations.append(
                        HygieneViolation(
                            "SEC-PICKLE",
                            rel_path,
                            node.lineno,
                            "'allow_pickle=True' is banned in production code.",
                        )
                    )
                if (
                    kw.arg == "shell"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    and fn.startswith(("subprocess.", "Popen", "run", "call", "check_"))
                ):
                    violations.append(
                        HygieneViolation(
                            "SEC-SUBPROCESS-SHELL",
                            rel_path,
                            node.lineno,
                            "subprocess call with 'shell=True' is banned.",
                        )
                    )
            # 1d. Non-allowlisted shlex.split
            if fn == "shlex.split" and rel_path not in _SHLEX_SPLIT_ALLOWLIST:
                violations.append(
                    HygieneViolation(
                        "SEC-SHLEX-SPLIT",
                        rel_path,
                        node.lineno,
                        f"Unsandboxed 'shlex.split' in '{rel_path}' is banned; pass argv lists explicitly.",
                    )
                )

        # 1e. Non-call references / value-passing of urllib.request.urlopen
        elif (
            rel_path not in _URLOPEN_ALLOWLIST
            and isinstance(node, ast.Attribute)
            and node.attr == "urlopen"
            and node.lineno not in urlopen_lines
        ):
            urlopen_lines.add(node.lineno)
            violations.append(
                HygieneViolation(
                    "SEC-URLOPEN",
                    rel_path,
                    node.lineno,
                    f"Reference to '{_dotted_call_name(node)}' is banned outside {_SPDX_SSOT_FILE.replace('models/spdx.py', 'bridge/http_security.py')}; use safe_urlopen().",
                )
            )
        elif (
            rel_path not in _URLOPEN_ALLOWLIST
            and isinstance(node, ast.ImportFrom)
            and node.module == "urllib.request"
            and any(alias.name == "urlopen" for alias in node.names)
            and node.lineno not in urlopen_lines
        ):
            urlopen_lines.add(node.lineno)
            violations.append(
                HygieneViolation(
                    "SEC-URLOPEN",
                    rel_path,
                    node.lineno,
                    "Importing 'urlopen' from urllib.request is banned outside python/synapse/bridge/http_security.py; use safe_urlopen().",
                )
            )

        # 2. Single-SSOT SPDX commercial allowlist guard
        if rel_path != _SPDX_SSOT_FILE and isinstance(node, (ast.Assign, ast.AnnAssign)):
            target_names: list[str] = []
            val: ast.expr | None
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        target_names.append(tgt.id)
                val = node.value
            else:
                if isinstance(node.target, ast.Name):
                    target_names.append(node.target.id)
                val = node.value
            for name in target_names:
                upper = name.upper()
                if (
                    "COMMERCIAL" in upper
                    and ("SPDX" in upper or "LICENSE" in upper)
                    and "NON_COMMERCIAL" not in upper
                    and val is not None
                    and _contains_spdx_literal_set(val)
                ):
                    violations.append(
                        HygieneViolation(
                            "SSOT-SPDX",
                            rel_path,
                            node.lineno,
                            f"Redefining commercial SPDX allowlist '{name}' outside {_SPDX_SSOT_FILE} is banned; import COMMERCIAL_SPDX_ALLOWLIST from synapse.models.spdx.",
                        )
                    )

    return violations


def _contains_spdx_literal_set(expr: ast.expr) -> bool:
    """Return True if *expr* constructs a literal set/frozenset containing SPDX license IDs."""
    spdx_tokens = {"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause", "CC0-1.0", "CC-BY-4.0"}
    literals: set[str] = set()
    for sub in ast.walk(expr):
        if (
            isinstance(sub, ast.Constant)
            and isinstance(sub.value, str)
            and sub.value in spdx_tokens
        ):
            literals.add(sub.value)
    return len(literals) >= 2


def _check_loc_entropy(
    repo_root: Path,
    ratchet_path: Path,
) -> tuple[list[HygieneViolation], int, int]:
    violations: list[HygieneViolation] = []
    if ratchet_path.is_file():
        ratchet = json.loads(ratchet_path.read_text(encoding="utf-8"))
    else:
        ratchet = {
            "python_loc_cap": 800,
            "scripts_loc_cap": 300,
            "python_legacy_ceilings": {},
            "scripts_legacy_ceilings": {},
        }

    py_cap = int(ratchet.get("python_loc_cap", 800))
    sc_cap = int(ratchet.get("scripts_loc_cap", 300))
    py_legacy: dict[str, int] = dict(ratchet.get("python_legacy_ceilings", {}))
    sc_legacy: dict[str, int] = dict(ratchet.get("scripts_legacy_ceilings", {}))

    py_count = 0
    py_dir = repo_root / "python"
    if py_dir.is_dir():
        for p in sorted(py_dir.rglob("*.py")):
            py_count += 1
            rel = p.relative_to(repo_root).as_posix()
            loc = len(p.read_text(encoding="utf-8").splitlines())
            ceiling = py_legacy.get(rel, py_cap)
            if loc > ceiling:
                violations.append(
                    HygieneViolation(
                        "ENTROPY-LOC-PY",
                        rel,
                        loc,
                        f"Python file exceeds LOC ceiling ({loc} > {ceiling}); split module into <= {py_cap} LOC units.",
                    )
                )

    sc_count = 0
    sc_dir = repo_root / "scripts"
    if sc_dir.is_dir():
        for p in sorted(sc_dir.rglob("*.py")):
            sc_count += 1
            rel = p.relative_to(repo_root).as_posix()
            loc = len(p.read_text(encoding="utf-8").splitlines())
            ceiling = sc_legacy.get(rel, sc_cap)
            if loc > ceiling:
                violations.append(
                    HygieneViolation(
                        "ENTROPY-LOC-SCRIPT",
                        rel,
                        loc,
                        f"Script exceeds LOC ceiling ({loc} > {ceiling}); sink logic into python/synapse and keep scripts <= {sc_cap} LOC.",
                    )
                )

    # One-way auto-tightening slack check: legacy ratchet ceilings may only move downward.
    for section_key, legacy_map, cap in (
        ("python_legacy_ceilings", py_legacy, py_cap),
        ("scripts_legacy_ceilings", sc_legacy, sc_cap),
    ):
        for rel, ceil in sorted(legacy_map.items()):
            target = repo_root / rel
            if not target.is_file():
                violations.append(
                    HygieneViolation(
                        "ENTROPY-RATCHET-SLACK",
                        rel,
                        1,
                        f"Stale {section_key} entry for deleted file '{rel}'; run --tighten-ratchet.",
                    )
                )
                continue
            actual_loc = len(target.read_text(encoding="utf-8").splitlines())
            if actual_loc <= cap:
                violations.append(
                    HygieneViolation(
                        "ENTROPY-RATCHET-SLACK",
                        rel,
                        actual_loc,
                        f"File is now <= {cap} LOC ({actual_loc}); remove '{rel}' from {section_key} via --tighten-ratchet.",
                    )
                )
            elif ceil - actual_loc >= 10:
                violations.append(
                    HygieneViolation(
                        "ENTROPY-RATCHET-SLACK",
                        rel,
                        actual_loc,
                        f"Ratchet ceiling has {ceil - actual_loc} LOC slack ({actual_loc} vs {ceil}); tighten via --tighten-ratchet.",
                    )
                )

    return violations, py_count, sc_count


def tighten_ratchet(
    *,
    repo_root: Path | None = None,
    ratchet_path: Path | None = None,
) -> dict[str, Any]:
    """One-way tighten ``loc_entropy_ratchet.json`` ceilings to actual LOC and drop files <= cap."""
    root = repo_root.resolve() if repo_root is not None else _REPO_ROOT
    rpath = (
        ratchet_path if ratchet_path is not None else (root / "tools" / "loc_entropy_ratchet.json")
    )
    data: dict[str, Any] = json.loads(rpath.read_text(encoding="utf-8"))
    py_cap = int(data.get("python_loc_cap", 800))
    sc_cap = int(data.get("scripts_loc_cap", 300))

    for key, cap in (("python_legacy_ceilings", py_cap), ("scripts_legacy_ceilings", sc_cap)):
        updated: dict[str, int] = {}
        for rel, ceil in sorted(data.get(key, {}).items()):
            p = root / rel
            if not p.is_file():
                continue
            loc = len(p.read_text(encoding="utf-8").splitlines())
            if loc > cap:
                updated[rel] = min(int(ceil), loc)
        data[key] = updated

    rpath.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return data


def _reject_non_rfc8259(token: str) -> Any:
    raise ValueError(f"Non-RFC-8259 JSON constant forbidden: {token!r}")


def _check_baselines(repo_root: Path) -> tuple[list[HygieneViolation], int]:
    violations: list[HygieneViolation] = []
    candidates: list[Path] = []
    bm_dir = repo_root / "benchmarks"
    if bm_dir.is_dir():
        candidates.extend(sorted(bm_dir.glob("*/baseline*.json")))
    db_dir = repo_root / "data" / "baselines"
    if db_dir.is_dir():
        candidates.extend(sorted(db_dir.rglob("*.json")))
    dm_dir = repo_root / "data" / "manifests"
    if dm_dir.is_dir():
        candidates.extend(sorted(dm_dir.glob("*report*.json")))
        candidates.extend(sorted(dm_dir.glob("*status*.json")))

    seen: set[Path] = set()
    unique_files: list[Path] = []
    for p in candidates:
        rp = p.resolve()
        if rp not in seen:
            seen.add(rp)
            unique_files.append(p)

    for bp in unique_files:
        rel = bp.relative_to(repo_root).as_posix()
        try:
            data = json.loads(
                bp.read_text(encoding="utf-8"),
                parse_constant=_reject_non_rfc8259,
            )
        except Exception as exc:
            violations.append(
                HygieneViolation(
                    "BASELINE-RFC8259",
                    rel,
                    1,
                    f"Strict RFC-8259 JSON parse failed (NaN/Infinity or syntax error): {exc}",
                )
            )
            continue

        if not isinstance(data, dict):
            violations.append(
                HygieneViolation(
                    "BASELINE-SCHEMA",
                    rel,
                    1,
                    "Baseline JSON root must be a JSON object.",
                )
            )
            continue

        tier = data.get("provenance_tier")
        if tier not in VALID_PROVENANCE_TIERS:
            violations.append(
                HygieneViolation(
                    "BASELINE-PROVENANCE-TIER",
                    rel,
                    1,
                    f"Missing or invalid provenance_tier={tier!r}; must be one of {sorted(VALID_PROVENANCE_TIERS)}.",
                )
            )

        is_synth = bool(data.get("is_synthetic_fixture", False))
        if tier == "Tier-G" and is_synth:
            violations.append(
                HygieneViolation(
                    "BASELINE-TIER-G-SYNTHETIC",
                    rel,
                    1,
                    "Tier-G baseline MUST NOT set is_synthetic_fixture=true.",
                )
            )
        if is_synth and data.get("real_overall_winner"):
            violations.append(
                HygieneViolation(
                    "BASELINE-SYNTHETIC-WINNER",
                    rel,
                    1,
                    "Synthetic fixture baseline MUST NOT claim a 'real_overall_winner'.",
                )
            )

    return violations, len(unique_files)


def run_hygiene_guard(
    *,
    repo_root: Path | None = None,
    ratchet_path: Path | None = None,
) -> tuple[int, dict[str, Any]]:
    """Run all 4 architecture hygiene guards against *repo_root*."""
    root = repo_root.resolve() if repo_root is not None else _REPO_ROOT
    ratchet = (
        ratchet_path if ratchet_path is not None else (root / "tools" / "loc_entropy_ratchet.json")
    )

    report = GuardReport(repo_root=str(root))

    for scan_root in (root / "python", root / "scripts", root / "tools"):
        if scan_root.is_dir():
            for p in sorted(scan_root.rglob("*.py")):
                rel = p.relative_to(root).as_posix()
                if rel == "tools/architecture_hygiene_guard.py":
                    continue
                report.violations.extend(
                    _scan_security_and_spdx(root, rel, p.read_text(encoding="utf-8"))
                )

    loc_v, py_cnt, sc_cnt = _check_loc_entropy(root, ratchet)
    report.violations.extend(loc_v)
    report.scanned_python_files = py_cnt
    report.scanned_script_files = sc_cnt

    base_v, base_cnt = _check_baselines(root)
    report.violations.extend(base_v)
    report.scanned_baseline_files = base_cnt

    payload = report.to_dict()
    return int(payload["exit_code"]), payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="architecture_hygiene_guard",
        description="Enforce Synapse v8 security AST, SPDX SSOT, LOC entropy, and baseline integrity invariants.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        default=False,
        help="Exit non-zero (10) if any violation is detected (default behavior).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Repository root to scan (default: auto-detected synapse root).",
    )
    parser.add_argument(
        "--tighten-ratchet",
        action="store_true",
        default=False,
        help="One-way tighten tools/loc_entropy_ratchet.json ceilings to current LOC and exit 0.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit pure JSON report to stdout.",
    )
    args = parser.parse_args(argv)
    if args.tighten_ratchet:
        tighten_ratchet(repo_root=args.repo_root)
        return 0
    code, payload = run_hygiene_guard(repo_root=args.repo_root)
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        s = payload["summary"]
        print(
            f"[architecture_hygiene_guard] status={payload['status']} "
            f"python={s['python_files']} scripts={s['script_files']} "
            f"baselines={s['baseline_files']} violations={s['violation_count']}"
        )
        for v in payload["violations"][:30]:
            print(f"  [{v['rule_id']}] {v['path']}:{v['line']} — {v['message']}")
    return code


if __name__ == "__main__":
    sys.exit(main())
