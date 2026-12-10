# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M99-04 (NEG-M99-04) regression tests: dev_preview_viewer retirement, ratchet auto-tightening, wgp CLI & split."""

from __future__ import annotations

import ast
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from synapse.cli import main_synapse
from synapse.cli._generate import _get_dev_launch_viewer
from synapse.errors import ContractValidationError

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m99_04_dev_preview_viewer_retired_and_fails_closed() -> None:
    """scripts/dev_preview_viewer.py is deleted and _get_dev_launch_viewer fails closed."""
    assert not (REPO_ROOT / "scripts" / "dev_preview_viewer.py").exists()
    with pytest.raises(ContractValidationError, match="retired"):
        _get_dev_launch_viewer()


def test_neg_m99_04_ratchet_slack_guard_and_auto_tighten(tmp_path: Path) -> None:
    """architecture_hygiene_guard flags stale/slack ratchet entries and tighten_ratchet closes them."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import architecture_hygiene_guard as ahg

    py_dir = tmp_path / "python" / "synapse"
    py_dir.mkdir(parents=True)
    small = py_dir / "small.py"
    small.write_text("x = 1\n" * 50, encoding="utf-8")
    big = py_dir / "big.py"
    big.write_text("x = 1\n" * 820, encoding="utf-8")

    ratchet = tmp_path / "tools" / "loc_entropy_ratchet.json"
    ratchet.parent.mkdir(parents=True)
    ratchet.write_text(
        json.dumps(
            {
                "schema_version": "1.0.0",
                "python_loc_cap": 800,
                "scripts_loc_cap": 300,
                "python_legacy_ceilings": {
                    "python/synapse/small.py": 850,
                    "python/synapse/big.py": 900,
                    "python/synapse/deleted.py": 850,
                },
                "scripts_legacy_ceilings": {},
            }
        ),
        encoding="utf-8",
    )

    code, payload = ahg.run_hygiene_guard(repo_root=tmp_path, ratchet_path=ratchet)
    assert code != 0
    slack_rules = [v for v in payload["violations"] if v["rule_id"] == "ENTROPY-RATCHET-SLACK"]
    assert len(slack_rules) == 3

    # Tighten ratchet -> drops small.py (<=800) and deleted.py, tightens big.py 900 -> 820
    tightened = ahg.tighten_ratchet(repo_root=tmp_path, ratchet_path=ratchet)
    assert tightened["python_legacy_ceilings"] == {"python/synapse/big.py": 820}

    code_after, payload_after = ahg.run_hygiene_guard(repo_root=tmp_path, ratchet_path=ratchet)
    assert code_after == 0, payload_after


def test_neg_m99_04_live_route_step_decomposed_under_350_loc_per_fn() -> None:
    """_execute_live_route_step must be split so no function in _mcp_live_route_step.py exceeds 350 LOC."""
    src = (REPO_ROOT / "python" / "synapse" / "morph" / "_mcp_live_route_step.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            span = (node.end_lineno or node.lineno) - node.lineno + 1
            assert span <= 350, f"{node.name} is {span} LOC (expected <= 350)"


def test_neg_m99_04_canonical_synapse_bench_wgp_cli() -> None:
    """synapse bench --json wgp --suite blueprint --mode fast executes via canonical CLI."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = main_synapse(["bench", "--json", "wgp", "--suite", "blueprint", "--mode", "fast"])
    assert rc == 0, buf.getvalue()
    payload = json.loads(buf.getvalue())
    assert payload["status"] == "ok"
    assert payload["domain"] == "wgp"
    assert payload["suite"] == "blueprint"
