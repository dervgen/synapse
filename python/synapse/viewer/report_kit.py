# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tier-4 viewer re-export of :mod:`synapse.io.report_kit`."""

from __future__ import annotations

from synapse.io.report_kit import (
    DEFAULT_DARK_CSS,
    escape_html,
    png_bytes_data_uri,
    png_data_uri,
    render_html_document,
    render_markdown_table,
    render_status_badge,
)

__all__ = [
    "DEFAULT_DARK_CSS",
    "escape_html",
    "png_bytes_data_uri",
    "png_data_uri",
    "render_html_document",
    "render_markdown_table",
    "render_status_badge",
]
