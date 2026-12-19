# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Unit tests for ``scripts/check_doc_links.py``."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any


def _load_module() -> Any:
    script = Path(__file__).resolve().parent.parent / "scripts" / "check_doc_links.py"
    spec = importlib.util.spec_from_file_location("check_doc_links_under_test", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_scan_valid_links_and_ignored_external_targets(tmp_path: Path) -> None:
    mod = _load_module()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "target.md").write_text("# Target\n", encoding="utf-8")
    (docs / "index.md").write_text(
        "\n".join(
            [
                "[ok](target.md)",
                "[anchor](target.md#section)",
                "[local-anchor](#top)",
                "[web](https://example.com)",
                "[mail](mailto:dev@example.com)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    count, broken = mod.scan_broken_doc_links(tmp_path)
    assert count == 2
    assert broken == []
    assert mod.main(["--root", str(tmp_path)]) == 0


def test_scan_detects_broken_relative_link_and_skips_ignored_dirs(tmp_path: Path) -> None:
    mod = _load_module()
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "broken.md").write_text("[missing](does_not_exist.md)\n", encoding="utf-8")

    ignored = tmp_path / "node_modules" / "pkg"
    ignored.mkdir(parents=True)
    (ignored / "README.md").write_text("[bad](nope.md)\n", encoding="utf-8")

    count, broken = mod.scan_broken_doc_links(tmp_path)
    assert count == 1
    assert len(broken) == 1
    assert "docs/broken.md: does_not_exist.md" in broken[0]
    assert mod.main(["--root", str(tmp_path)]) == 1
