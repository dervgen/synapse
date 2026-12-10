# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Zero-CDN shared HTML & Markdown report builder primitives (Tier-1/2 SSOT).

Consolidates common base64 PNG embedding, HTML escaping, status badges,
dark-theme engineering report shells, and Markdown table builders shared
across ``synapse.bench`` and ``synapse.viewer``.
"""

from __future__ import annotations

import base64
import html
from collections.abc import Sequence

import numpy as np

from synapse.io.png import encode_png_stdlib

__all__ = [
    "DEFAULT_DARK_CSS",
    "escape_html",
    "png_bytes_data_uri",
    "png_data_uri",
    "render_html_document",
    "render_markdown_table",
    "render_status_badge",
]

DEFAULT_DARK_CSS: str = """
body {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  background: #0f172a;
  color: #e2e8f0;
  margin: 0;
  padding: 24px;
  line-height: 1.5;
}
h1, h2, h3 { color: #f8fafc; margin-top: 0; }
.card {
  background: #1e293b;
  border: 1px solid #334155;
  border-radius: 10px;
  padding: 16px;
  margin-bottom: 16px;
}
.badge {
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 600;
}
.badge-pass { background: #064e3b; color: #6ee7b7; }
.badge-fail { background: #7f1d1d; color: #fca5a5; }
.badge-warn { background: #78350f; color: #fcd34d; }
table { width: 100%; border-collapse: collapse; margin-top: 8px; }
th, td {
  border-bottom: 1px solid #334155;
  padding: 8px 10px;
  text-align: left;
  font-size: 13px;
}
th { color: #94a3b8; font-weight: 600; }
""".strip()


def escape_html(text: object) -> str:
    """HTML-escape *text* safely for zero-XSS inline report rendering."""
    return html.escape(str(text), quote=True)


def png_bytes_data_uri(png_bytes: bytes) -> str:
    """Wrap raw PNG bytes into a zero-CDN ``data:image/png;base64,...`` URI."""
    b64 = base64.b64encode(png_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}"


def png_data_uri(image_u8: np.ndarray) -> str:
    """Encode an ``[H, W]`` / ``[H, W, 3|4]`` uint8 array into an inline PNG data URI."""
    return png_bytes_data_uri(encode_png_stdlib(image_u8))


def render_status_badge(label: str, *, state: str = "pass") -> str:
    """Render an escaped inline HTML status badge (``pass`` | ``fail`` | ``warn``)."""
    cls = {
        "pass": "badge-pass",
        "fail": "badge-fail",
        "warn": "badge-warn",
    }.get(state, "badge-warn")
    return f'<span class="badge {cls}">{escape_html(label)}</span>'


def render_html_document(
    title: str,
    body_html: str,
    *,
    extra_css: str = "",
    lang: str = "en",
    head_extra: str = "",
    use_default_css: bool = True,
) -> str:
    """Wrap *body_html* in a self-contained zero-CDN HTML5 document."""
    if use_default_css:
        css = DEFAULT_DARK_CSS if not extra_css else f"{DEFAULT_DARK_CSS}\n{extra_css}"
    else:
        css = extra_css
    head_parts = [
        '<meta charset="utf-8">',
        f"<title>{escape_html(title)}</title>",
    ]
    if head_extra:
        head_parts.append(head_extra)
    if css:
        head_parts.append(f"<style>\n{css}\n</style>")
    head_block = "\n".join(head_parts)
    return (
        "<!DOCTYPE html>\n"
        f'<html lang="{escape_html(lang)}">\n'
        "<head>\n"
        f"{head_block}\n"
        "</head>\n"
        "<body>\n"
        f"{body_html}\n"
        "</body>\n"
        "</html>\n"
    )


def render_markdown_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
) -> str:
    """Render a GFM Markdown table from *headers* and *rows*."""
    hdr = "| " + " | ".join(str(h) for h in headers) + " |"
    sep = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = [
        "| " + " | ".join(str(cell).replace("|", "\\|").replace("\n", " ") for cell in row) + " |"
        for row in rows
    ]
    return "\n".join([hdr, sep, *body])
