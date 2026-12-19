# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for PR-M96-03 (NEG-V8-08): tools/architecture_hygiene_guard.py."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from tools.architecture_hygiene_guard import run_hygiene_guard

_REPO_ROOT = Path(__file__).resolve().parent.parent


def test_real_repo_passes_hygiene_guard() -> None:
    code, payload = run_hygiene_guard(repo_root=_REPO_ROOT)
    assert code == 0, f"Unexpected violations: {payload['violations']}"
    assert payload["status"] == "ok"
    assert payload["summary"]["python_files"] > 200
    assert payload["summary"]["baseline_files"] >= 10


def test_security_ast_guard_catches_urlopen_zlib_pickle_and_shlex(tmp_path: Path) -> None:
    bad_py = tmp_path / "python" / "synapse" / "bad_mod.py"
    bad_py.parent.mkdir(parents=True, exist_ok=True)
    bad_py.write_text(
        "import shlex, urllib.request, zlib, numpy as np\n"
        "urllib.request.urlopen('http://example.com')\n"
        "zlib.decompress(b'abc')\n"
        "np.load('a.npy', allow_pickle=True)\n"
        "shlex.split('rm -rf /')\n",
        encoding="utf-8",
    )
    code, payload = run_hygiene_guard(repo_root=tmp_path)
    assert code == 10
    rule_ids = {v["rule_id"] for v in payload["violations"]}
    assert {"SEC-URLOPEN", "SEC-ZLIB-UNBOUNDED", "SEC-PICKLE", "SEC-SHLEX-SPLIT"} <= rule_ids


def test_security_ast_guard_catches_urlopen_value_passing_and_tools_dir(tmp_path: Path) -> None:
    val_pass = tmp_path / "python" / "synapse" / "val_pass.py"
    val_pass.parent.mkdir(parents=True, exist_ok=True)
    val_pass.write_text(
        "import urllib.request\n"
        "def fetch(fn=urllib.request.urlopen):\n"
        "    return fn('https://example.com')\n",
        encoding="utf-8",
    )
    tool_py = tmp_path / "tools" / "sync_bad.py"
    tool_py.parent.mkdir(parents=True, exist_ok=True)
    tool_py.write_text(
        "from urllib.request import urlopen\n"
        "def dl():\n"
        "    return urlopen('https://example.com')\n",
        encoding="utf-8",
    )
    code, payload = run_hygiene_guard(repo_root=tmp_path)
    assert code == 10
    urlopen_paths = {v["path"] for v in payload["violations"] if v["rule_id"] == "SEC-URLOPEN"}
    assert "python/synapse/val_pass.py" in urlopen_paths
    assert "tools/sync_bad.py" in urlopen_paths


def test_spdx_ssot_guard_catches_duplicate_allowlist(tmp_path: Path) -> None:
    dup_py = tmp_path / "python" / "synapse" / "dup_spdx.py"
    dup_py.parent.mkdir(parents=True, exist_ok=True)
    dup_py.write_text(
        'COMMERCIAL_SPDX_SET = frozenset({"Apache-2.0", "MIT", "BSD-3-Clause"})\n',
        encoding="utf-8",
    )
    code, payload = run_hygiene_guard(repo_root=tmp_path)
    assert code == 10
    assert any(v["rule_id"] == "SSOT-SPDX" for v in payload["violations"])


def test_loc_entropy_guard_blocks_new_monolith(tmp_path: Path) -> None:
    big_py = tmp_path / "python" / "synapse" / "too_big.py"
    big_py.parent.mkdir(parents=True, exist_ok=True)
    big_py.write_text("x = 1\n" * 805, encoding="utf-8")
    big_sc = tmp_path / "scripts" / "too_big_script.py"
    big_sc.parent.mkdir(parents=True, exist_ok=True)
    big_sc.write_text("y = 2\n" * 305, encoding="utf-8")

    code, payload = run_hygiene_guard(repo_root=tmp_path)
    assert code == 10
    rule_ids = {v["rule_id"] for v in payload["violations"]}
    assert "ENTROPY-LOC-PY" in rule_ids
    assert "ENTROPY-LOC-SCRIPT" in rule_ids


def test_baseline_integrity_guard_rejects_nan_missing_tier_and_synthetic_tier_g(
    tmp_path: Path,
) -> None:
    b1 = tmp_path / "benchmarks" / "a" / "baseline_nan.json"
    b1.parent.mkdir(parents=True, exist_ok=True)
    b1.write_text('{"provenance_tier": "Tier-S", "score": NaN}\n', encoding="utf-8")

    b2 = tmp_path / "benchmarks" / "b" / "baseline_notier.json"
    b2.parent.mkdir(parents=True, exist_ok=True)
    b2.write_text('{"score": 1.0}\n', encoding="utf-8")

    b3 = tmp_path / "data" / "baselines" / "bad_tier_g.json"
    b3.parent.mkdir(parents=True, exist_ok=True)
    b3.write_text(
        json.dumps(
            {
                "provenance_tier": "Tier-G",
                "is_synthetic_fixture": True,
                "real_overall_winner": "fake",
            }
        ),
        encoding="utf-8",
    )

    code, payload = run_hygiene_guard(repo_root=tmp_path)
    assert code == 10
    rule_ids = {v["rule_id"] for v in payload["violations"]}
    assert "BASELINE-RFC8259" in rule_ids
    assert "BASELINE-PROVENANCE-TIER" in rule_ids
    assert "BASELINE-TIER-G-SYNTHETIC" in rule_ids
    assert "BASELINE-SYNTHETIC-WINNER" in rule_ids


def test_cli_json_flag_emits_pure_json() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "tools" / "architecture_hygiene_guard.py"),
            "--check",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["status"] == "ok"
    assert parsed["exit_code"] == 0


def test_neg_m104_03_justfile_frozen_and_doc_link_gate(tmp_path: Path) -> None:
    """NEG-M104-03: justfile enforces --frozen, doc/decontam checks, scripts mypy, and pre-pr."""
    just_text = (_REPO_ROOT / "justfile").read_text(encoding="utf-8")
    assert "scripts/check_doc_links.py" in just_text
    assert "scripts/verify_decontam_lock.py" in just_text
    assert "mypy --strict python/synapse python/dervgen_serving tools/ scripts/" in just_text
    assert "pre-pr: py-lint py-typecheck" in just_text
    for lineno, line in enumerate(just_text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("uv run "):
            assert "--frozen" in stripped, f"justfile:{lineno} missing --frozen: {stripped}"

    good_md = tmp_path / "good.md"
    target_md = tmp_path / "target.md"
    target_md.write_text("# Target\n", encoding="utf-8")
    good_md.write_text("See [target](target.md).\n", encoding="utf-8")
    ok_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "check_doc_links.py"),
            "--root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ok_proc.returncode == 0, ok_proc.stdout + ok_proc.stderr

    bad_md = tmp_path / "bad.md"
    bad_md.write_text("Broken [missing](does_not_exist.md).\n", encoding="utf-8")
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "check_doc_links.py"),
            "--root",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 1, bad_proc.stdout + bad_proc.stderr
    assert "does_not_exist.md" in bad_proc.stdout
