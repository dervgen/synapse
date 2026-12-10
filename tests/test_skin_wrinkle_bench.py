# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for SYN-RFC-0079 PR-SW06: SkinWrinkleBench-v1 & NEG-SW05 Fitzpatrick parity."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any


def _load_bench_module() -> Any:
    mod_path = (
        Path(__file__).resolve().parents[1] / "benchmarks" / "skin_wrinkle_bench" / "evaluate.py"
    )
    spec = importlib.util.spec_from_file_location("skin_wrinkle_bench_evaluate", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_skin_wrinkle_bench_fast_passes_all_6_cases_and_writes_markdown_dashboard(
    tmp_path: Path,
) -> None:
    mod = _load_bench_module()
    summary = mod.run_skin_wrinkle_bench(output_dir=tmp_path / "bench_out", mode="fast")

    assert summary["passed"] is True
    assert summary["exit_code"] == 0
    assert summary["case_count"] == 6
    assert summary["cases_passed"] == 6
    assert summary["neg_sw05_fitzpatrick_passed"] is True
    assert summary["fitzpatrick_delta_e_spread"] <= 1.5

    dashboard = Path(summary["dashboard_path"])
    assert dashboard.is_file()
    md_text = dashboard.read_text(encoding="utf-8")
    assert "SkinWrinkleBench-v1 Evaluation Dashboard" in md_text
    assert "SW03_hand_l_fitzpatrick_V_VI" in md_text


def test_neg_sw05_fitzpatrick_parity_fails_on_deep_skin_bias() -> None:
    mod = _load_bench_module()
    cls = mod.SkinWrinkleCaseOutcome
    skewed = [
        cls("c1", "hand", "I-II", True, True, 6.0, 40.0, 1.1, 0.01, 1.6, ()),
        cls("c2", "hand", "III-IV", True, True, 6.0, 40.0, 1.4, 0.01, 1.6, ()),
        cls("c3", "hand", "V-VI", True, True, 6.0, 40.0, 3.6, 0.01, 1.6, ()),
    ]
    ok, spread, _ = mod.evaluate_fitzpatrick_parity(skewed, max_spread=1.5)
    assert ok is False
    assert spread > 2.0
