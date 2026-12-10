# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PR-M99-02 (NEG-M99-02) regression tests: shared IO, rasterizer, report_kit, and http_json."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from synapse.bridge.http_json import resolve_gemini_api_key
from synapse.io.glb import GLB_MAGIC, GLB_MAGIC_BYTES, pack_glb_chunks, parse_glb_chunks_bytes
from synapse.io.png import PNG_MAGIC, encode_png_stdlib, write_png_stdlib
from synapse.io.report_kit import (
    png_data_uri,
    render_html_document,
    render_markdown_table,
    render_status_badge,
)
from synapse.render_core.rasterizer import rasterize_ortho_normal_diagnostic

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_neg_m99_02_hygiene_guard_bans_raw_glb_and_png_magic_outside_io() -> None:
    """IO-RAW-CODEC must flag 0x46546C67, b'glTF', and PNG signature outside python/synapse/io/."""
    tools_dir = str(REPO_ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import architecture_hygiene_guard as ahg

    for bad_src in (
        "MAGIC = 0x46546C67\n",
        "HDR = b'glTF'\n",
        "SIG = b'\\x89PNG\\r\\n\\x1a\\n'\n",
    ):
        v = ahg._scan_security_and_spdx(REPO_ROOT, "python/synapse/bench/fake.py", bad_src)
        assert any(item.rule_id == "IO-RAW-CODEC" for item in v), (bad_src, v)

    # Allowed inside python/synapse/io/
    ok_v = ahg._scan_security_and_spdx(
        REPO_ROOT, "python/synapse/io/glb.py", "MAGIC = 0x46546C67\n"
    )
    assert not any(item.rule_id == "IO-RAW-CODEC" for item in ok_v)


def test_neg_m99_02_shared_io_png_glb_report_kit_and_rasterizer(tmp_path: Path) -> None:
    """Shared PNG (gray/RGB/RGBA), GLB, report_kit, http_json creds, and ortho normal rasterizer."""
    gray = np.full((8, 8), 128, dtype=np.uint8)
    rgb = np.full((8, 8, 3), 200, dtype=np.uint8)
    rgba = np.full((8, 8, 4), 255, dtype=np.uint8)
    for arr in (gray, rgb, rgba):
        raw = encode_png_stdlib(arr)
        assert raw.startswith(PNG_MAGIC)
    out_png = write_png_stdlib(tmp_path / "gray.png", gray)
    assert out_png.is_file() and out_png.read_bytes().startswith(PNG_MAGIC)

    glb = pack_glb_chunks({"asset": {"version": "2.0"}}, b"\x01\x02\x03\x04")
    assert glb[:4] == GLB_MAGIC_BYTES and GLB_MAGIC == 0x46546C67
    doc, bin_buf = parse_glb_chunks_bytes(glb)
    assert doc["asset"]["version"] == "2.0" and bin_buf == b"\x01\x02\x03\x04"

    uri = png_data_uri(rgb)
    assert uri.startswith("data:image/png;base64,")
    badge = render_status_badge("<script>alert(1)</script>", state="fail")
    assert "<script>" not in badge and "&lt;script&gt;" in badge
    html_doc = render_html_document("Test <Report>", badge)
    assert "<!DOCTYPE html>" in html_doc and "<title>Test &lt;Report&gt;</title>" in html_doc
    html_zh = render_html_document(
        "Test",
        badge,
        lang="zh-CN",
        head_extra='<meta name="viewport" content="width=device-width">',
        use_default_css=False,
        extra_css="body{margin:0}",
    )
    assert '<html lang="zh-CN">' in html_zh and "body{margin:0}" in html_zh
    assert "http://" not in html_doc and "https://" not in html_doc
    md = render_markdown_table(["Model", "Status"], [["WC01", "PASS"]])
    assert "| WC01 | PASS |" in md

    cred = resolve_gemini_api_key(environ={"GOOGLE_API_KEY": "AIzaSySecretKey1234"})
    assert cred.is_present and cred.source_env == "GOOGLE_API_KEY"
    assert "AIzaSySecretKey1234" not in repr(cred)

    # Single outward-facing triangle facing +Z (azimuth=0, elevation=0 -> fwd=[0,0,1])
    verts = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]], dtype=np.float64)
    faces = np.array([[0, 1, 2]], dtype=np.int64)
    img_front = rasterize_ortho_normal_diagnostic(
        verts, faces, azimuth_deg=0.0, elevation_deg=0.0, grid_size=32
    )
    assert int(img_front[:, :, 1].max()) > int(img_front[:, :, 0].max())
