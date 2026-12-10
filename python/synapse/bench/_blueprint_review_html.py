# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pure-NumPy 6-view preview rasterizer & zero-CDN HTML review dashboard (SYN-RFC-0077 PR-BP13A)."""

from __future__ import annotations

import base64
import html
import json
import math
from typing import Any

import numpy as np

from synapse.io.png import encode_png_stdlib

RUBRIC_DESCRIPTIONS: tuple[tuple[str, str, str], ...] = (
    (
        "R1_blueprint_fidelity",
        "源图规范度",
        "正交消隐无背面透视线干扰，4K Contact Sheet 格序正确、无严重跨格跳变，4色布线色槽纯净。",
    ),
    (
        "R2_silhouette_and_proportion",
        "剪影与比例一致度",
        "3D 产出 6 视角投影与原正交线框吻合，无扁平坍缩或比例拉伸（参考 ortho_silhouette_iou >= 0.88）。",
    ),
    (
        "R3_cavity_and_micro_separation",
        "内腔/镂空/五指分离度",
        "杯腔、支架槽孔、鞋腔与手部五指指缝清晰通透、无粘连或实心填充。",
    ),
    (
        "R4_surface_smoothness",
        "无 Z 轴阶梯抖动",
        "512 层插值表面过渡自然，无明显水平阶梯纹、煎饼锯齿或局部破洞。",
    ),
    (
        "R5_topology_and_seam_quality",
        "布线与接口焊缝质量",
        "折痕与循环边走向合理、无非流形褶皱；组装件肩/腕/颈焊缝光滑连续无错位裂痕（2-流形率 100%）。",
    ),
    (
        "R6_hair_and_slot_isolation",
        "头发与分件隔离合规",
        "独立头发无穿入颅骨、无浮空断层、未与皮肤发生错误布尔合并（无发单件可标 not_applicable）。",
    ),
)

_VIEW_BASES: dict[
    str, tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]
] = {
    # (right_u, up_v, forward_depth)
    "front": ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "back": ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, -1.0)),
    "left": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)),
    "right": ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
    "top": ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
}


def _iso_basis() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yaw = math.radians(38.0)
    pitch = math.radians(24.0)
    fwd = np.array(
        [math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)],
        dtype=np.float64,
    )
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-12)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(world_up, fwd)
    right = right / max(float(np.linalg.norm(right)), 1e-12)
    up = np.cross(fwd, right)
    return right, up, fwd


def _get_view_basis(view: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if view == "iso":
        return _iso_basis()
    u, v, d = _VIEW_BASES.get(view, _VIEW_BASES["front"])
    return (
        np.asarray(u, dtype=np.float64),
        np.asarray(v, dtype=np.float64),
        np.asarray(d, dtype=np.float64),
    )


def render_mesh_ortho_preview_png(
    vertices: np.ndarray,
    faces: np.ndarray,
    *,
    view: str = "front",
    size: int = 200,
) -> bytes:
    """Render a fast pure-NumPy shaded orthographic PNG thumbnail of a triangle mesh."""
    canvas = np.full((size, size, 3), (24, 26, 32), dtype=np.uint8)
    # Subtle technical crosshair
    mid = size // 2
    canvas[mid, :, :] = (38, 42, 54)
    canvas[:, mid, :] = (38, 42, 54)

    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if len(verts) == 0 or len(tris) == 0:
        return encode_png_stdlib(canvas)

    u_ax, v_ax, d_ax = _get_view_basis(view)
    center = 0.5 * (np.min(verts, axis=0) + np.max(verts, axis=0))
    rel = verts - center[None, :]
    proj_u = rel @ u_ax
    proj_v = rel @ v_ax
    proj_d = rel @ d_ax

    max_half = max(
        float(np.max(np.abs(proj_u))),
        float(np.max(np.abs(proj_v))),
        1e-6,
    )
    margin = float(size) * 0.10
    scale = (float(size) - 2.0 * margin) / (2.0 * max_half)
    px = (proj_u * scale) + (float(size) * 0.5)
    py = (float(size) * 0.5) - (proj_v * scale)

    p0 = verts[tris[:, 0]]
    p1 = verts[tris[:, 1]]
    p2 = verts[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn_norm = np.linalg.norm(fn, axis=1, keepdims=True)
    fn_unit = fn / np.maximum(fn_norm, 1e-12)
    # Key light slightly offset from camera forward for clear form shading
    light_dir = 0.78 * d_ax + 0.45 * v_ax + 0.42 * u_ax
    light_dir = light_dir / max(float(np.linalg.norm(light_dir)), 1e-12)
    ndotl = np.abs(fn_unit @ light_dir)
    shade = np.clip(0.24 + 0.76 * ndotl, 0.2, 1.0)
    base_rgb = np.stack(
        [
            np.clip(118.0 * shade + 24.0, 0, 255),
            np.clip(142.0 * shade + 34.0, 0, 255),
            np.clip(238.0 * shade + 12.0, 0, 255),
        ],
        axis=1,
    ).astype(np.uint8)

    tri_x = px[tris]  # (F, 3)
    tri_y = py[tris]
    tri_d = proj_d[tris]
    mean_d = np.mean(tri_d, axis=1)

    zbuf = np.full((size, size), -1e18, dtype=np.float64)

    span_x = np.max(tri_x, axis=1) - np.min(tri_x, axis=1)
    span_y = np.max(tri_y, axis=1) - np.min(tri_y, axis=1)
    max_span = np.maximum(span_x, span_y)

    # 1. Fast back-to-front vectorized barycentric splat for small triangles (<= 3.0 px span)
    #    Interleaves all 10 barycentric samples *per triangle* so nearer triangles always overwrite
    #    farther ones cleanly with zero pinhole stippling.
    small_mask = max_span <= 3.0
    if np.any(small_mask):
        order = np.argsort(mean_d[small_mask])
        s_idx = np.flatnonzero(small_mask)[order]
        sx = tri_x[s_idx]  # (N, 3)
        sy = tri_y[s_idx]
        sd = tri_d[s_idx]
        sc = base_rgb[s_idx]

        # 10 barycentric weights on the 4-level triangle lattice (u, v in {0, 1/3, 2/3, 1})
        bary = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [2.0 / 3.0, 1.0 / 3.0, 0.0],
                [1.0 / 3.0, 2.0 / 3.0, 0.0],
                [0.0, 2.0 / 3.0, 1.0 / 3.0],
                [0.0, 1.0 / 3.0, 2.0 / 3.0],
                [2.0 / 3.0, 0.0, 1.0 / 3.0],
                [1.0 / 3.0, 0.0, 2.0 / 3.0],
                [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            ],
            dtype=np.float64,
        )  # (10, 3)
        sample_x = (sx @ bary.T).reshape(-1)
        sample_y = (sy @ bary.T).reshape(-1)
        sample_d = (sd @ bary.T).reshape(-1)
        sample_c = np.repeat(sc, bary.shape[0], axis=0)

        ix = np.clip(np.rint(sample_x).astype(np.int64), 0, size - 1)
        iy = np.clip(np.rint(sample_y).astype(np.int64), 0, size - 1)
        canvas[iy, ix] = sample_c
        zbuf[iy, ix] = np.maximum(zbuf[iy, ix], sample_d)

    # 2. Exact barycentric rasterization for medium/large triangles (> 3.0 px span)
    large_idx = np.flatnonzero(~small_mask)
    if len(large_idx) > 30000:
        large_idx = large_idx[np.argsort(mean_d[large_idx])[-30000:]]
    else:
        large_idx = large_idx[np.argsort(mean_d[large_idx])]
    for fi in large_idx:
        x0, x1, x2 = float(tri_x[fi, 0]), float(tri_x[fi, 1]), float(tri_x[fi, 2])
        y0, y1, y2 = float(tri_y[fi, 0]), float(tri_y[fi, 1]), float(tri_y[fi, 2])
        min_x = max(0, math.floor(min(x0, x1, x2)))
        max_x = min(size - 1, math.ceil(max(x0, x1, x2)))
        min_y = max(0, math.floor(min(y0, y1, y2)))
        max_y = min(size - 1, math.ceil(max(y0, y1, y2)))
        if max_x < min_x or max_y < min_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        gx, gy = np.meshgrid(
            np.arange(min_x, max_x + 1, dtype=np.float64),
            np.arange(min_y, max_y + 1, dtype=np.float64),
        )
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue
        z_tri = w0 * tri_d[fi, 0] + w1 * tri_d[fi, 1] + w2 * tri_d[fi, 2]
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        upd = inside & (z_tri > sub_z)
        if np.any(upd):
            sub_z[upd] = z_tri[upd]
            canvas[min_y : max_y + 1, min_x : max_x + 1][upd] = base_rgb[fi]

    return encode_png_stdlib(canvas)


def render_slice_montage_png(
    slice_masks: list[np.ndarray],
    *,
    max_tiles: int = 8,
    tile_size: int = 96,
) -> bytes:
    """Render up to ``max_tiles`` evenly sampled 2D cross-section masks into one horizontal strip."""
    if not slice_masks:
        blank = np.full((tile_size, tile_size, 3), (24, 26, 32), dtype=np.uint8)
        return encode_png_stdlib(blank)

    k = min(len(slice_masks), max(1, max_tiles))
    indices = np.linspace(0, len(slice_masks) - 1, k).round().astype(int).tolist()
    gap = 6
    out_w = k * tile_size + (k + 1) * gap
    out_h = tile_size + 2 * gap
    canvas = np.full((out_h, out_w, 3), (15, 17, 23), dtype=np.uint8)

    for ti, idx in enumerate(indices):
        m = np.asarray(slice_masks[idx], dtype=bool)
        mh, mw = m.shape[:2]
        ys = np.linspace(0, max(mh - 1, 0), tile_size).round().astype(int)
        xs = np.linspace(0, max(mw - 1, 0), tile_size).round().astype(int)
        resized = m[np.ix_(ys, xs)]
        tile = np.full((tile_size, tile_size, 3), (24, 26, 32), dtype=np.uint8)
        tile[resized] = (99, 102, 241)
        # Highlight boundary contour pixels
        eroded = (
            np.roll(resized, 1, axis=0)
            & np.roll(resized, -1, axis=0)
            & np.roll(resized, 1, axis=1)
            & np.roll(resized, -1, axis=1)
        )
        edge = resized & (~eroded)
        tile[edge] = (241, 245, 249)
        x0 = gap + ti * (tile_size + gap)
        canvas[gap : gap + tile_size, x0 : x0 + tile_size] = tile

    return encode_png_stdlib(canvas)


def _b64_png(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def render_blueprint_review_html(
    *,
    slot_id: str,
    is_assembly: bool,
    input_pack_sha256: str,
    reference_mesh_sha256: str,
    simhash64_2d: str,
    glb_relpath: str,
    auto_metrics: dict[str, Any],
    view_pngs: dict[str, bytes],
    slice_montage_png: bytes,
    manifest_hint_path: str = "benchmarks/blueprint_bench/manifest_v1.json",
) -> str:
    """Generate a zero-CDN self-contained HTML dashboard for human Rubric sign-off (PR-BP13A)."""
    esc_slot = html.escape(slot_id)
    esc_pack_sha = html.escape(input_pack_sha256)
    esc_mesh_sha = html.escape(reference_mesh_sha256)
    esc_simhash = html.escape(simhash64_2d)
    esc_glb = html.escape(glb_relpath)
    esc_manifest = html.escape(manifest_hint_path)

    view_cards = []
    for v_name in ("front", "back", "left", "right", "top", "iso"):
        if v_name in view_pngs:
            src = _b64_png(view_pngs[v_name])
            view_cards.append(
                f'<div class="card"><div class="card-title">{v_name.upper()}</div>'
                f'<img src="{src}" alt="{esc_slot} {v_name} preview" /></div>'
            )

    metric_rows = []
    for k, v in auto_metrics.items():
        val_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
        metric_rows.append(
            f"<tr><td><code>{html.escape(str(k))}</code></td>"
            f"<td><code>{html.escape(val_str)}</code></td></tr>"
        )

    rubric_rows = []
    for item_id, title_zh, desc_zh in RUBRIC_DESCRIPTIONS:
        na_opt = (
            '<option value="not_applicable">not_applicable</option>'
            if item_id == "R6_hair_and_slot_isolation"
            else ""
        )
        rubric_rows.append(
            f"<tr><td><code>{item_id}</code></td><td><strong>{title_zh}</strong><br/>"
            f'<span class="muted">{desc_zh}</span></td>'
            f'<td><select class="rubric-sel" data-item="{item_id}">'
            f'<option value="pass">pass</option><option value="fail">fail</option>{na_opt}'
            "</select></td></tr>"
        )

    slice_uri = _b64_png(slice_montage_png)
    mode_badge = "MULTI-PART ASSEMBLY" if is_assembly else "SINGLE PART"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>BlueprintBench-v1 Review · {esc_slot}</title>
<style>
  :root {{
    --bg: #0f1117; --panel: #181a20; --border: #2a2f3d;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #6366f1; --ok: #10b981;
  }}
  body {{ margin: 0; padding: 20px; background: var(--bg); color: var(--text);
         font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
  h1, h2 {{ margin: 0 0 12px 0; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px;
            background: rgba(99,102,241,0.2); color: #a5b4fc; border: 1px solid var(--accent); }}
  .panel {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
            padding: 16px; margin-bottom: 16px; }}
  .grid-6 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }}
  .card {{ background: #12141a; border: 1px solid var(--border); border-radius: 8px; padding: 8px; text-align: center; }}
  .card-title {{ font-size: 11px; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 6px; }}
  .card img {{ width: 100%; max-width: 200px; border-radius: 4px; display: block; margin: 0 auto; }}
  .slice-strip {{ width: 100%; overflow-x: auto; }}
  .slice-strip img {{ max-width: 100%; border-radius: 6px; border: 1px solid var(--border); }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); vertical-align: top; }}
  th {{ color: var(--muted); font-weight: 600; }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: #c7d2fe; }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  select, input {{ background: #0f1117; color: var(--text); border: 1px solid var(--border);
                   border-radius: 6px; padding: 6px 8px; font-size: 13px; }}
  pre {{ background: #0b0d12; border: 1px solid var(--border); border-radius: 8px; padding: 12px;
         overflow-x: auto; font-size: 12px; color: #86efac; }}
</style>
</head>
<body>
  <div class="panel">
    <h1>BlueprintBench-v1 人工核查看板 · <code>{esc_slot}</code> <span class="badge">{mode_badge}</span></h1>
    <p class="muted">SYN-RFC-0077 · NEG-BP09 人工签核前置审计 · training_allowed=false (Zero-CDN Self-Contained HTML)</p>
    <table>
      <tr><th>字段</th><th>确定性指纹 / 路径</th></tr>
      <tr><td><code>input_pack_sha256</code></td><td><code>{esc_pack_sha}</code></td></tr>
      <tr><td><code>reference_mesh_sha256</code></td><td><code>{esc_mesh_sha}</code></td></tr>
      <tr><td><code>simhash64_2d</code></td><td><code>{esc_simhash}</code></td></tr>
      <tr><td><code>generated_glb</code></td><td><code>{esc_glb}</code></td></tr>
    </table>
  </div>

  <div class="panel">
    <h2>1. 六视角 3D 产出预览 (Front / Back / Left / Right / Top / 3/4 Iso)</h2>
    <div class="grid-6">{"".join(view_cards)}</div>
  </div>

  <div class="panel">
    <h2>2. 关键横截面切片抽样条带</h2>
    <div class="slice-strip"><img src="{slice_uri}" alt="Cross-section slice montage" /></div>
  </div>

  <div class="panel">
    <h2>3. 自动几何与拓扑预检指标</h2>
    <table><tr><th>指标</th><th>值</th></tr>{"".join(metric_rows)}</table>
  </div>

  <div class="panel">
    <h2>4. 6 项人工核查 Rubric 签核清单 (NEG-BP09)</h2>
    <table>
      <tr><th>条目</th><th>核查标准</th><th>判定</th></tr>
      {"".join(rubric_rows)}
    </table>
    <p style="margin-top:12px;">
      审核人：<input id="reviewer" value="yanglei" />
      备注：<input id="notes" value="verified in review dashboard" style="width:280px;" />
    </p>
    <pre id="cli-cmd"></pre>
  </div>

<script>
(function() {{
  function updateCmd() {{
    var sels = document.querySelectorAll('.rubric-sel');
    var rubric = {{}};
    var anyFail = false;
    sels.forEach(function(el) {{
      rubric[el.getAttribute('data-item')] = el.value;
      if (el.value === 'fail') anyFail = true;
    }});
    var rev = document.getElementById('reviewer').value || 'reviewer';
    var notes = document.getElementById('notes').value || '';
    var rjson = JSON.stringify(rubric);
    var cmd = anyFail
      ? "synapse recon blueprint curate reject {esc_slot} --manifest {esc_manifest} --reviewer " + JSON.stringify(rev) + " --status needs_regen --notes " + JSON.stringify(notes)
      : "synapse recon blueprint curate approve {esc_slot} --manifest {esc_manifest} --reviewer " + JSON.stringify(rev) + " --bundle-dir . --rubric-json '" + rjson + "' --notes " + JSON.stringify(notes);
    document.getElementById('cli-cmd').textContent = cmd;
  }}
  document.querySelectorAll('.rubric-sel, #reviewer, #notes').forEach(function(el) {{
    el.addEventListener('change', updateCmd);
    el.addEventListener('input', updateCmd);
  }});
  updateCmd();
}})();
</script>
</body>
</html>
"""


def render_blueprint_review_markdown(
    *,
    slot_id: str,
    is_assembly: bool,
    input_pack_sha256: str,
    reference_mesh_sha256: str,
    simhash64_2d: str,
    glb_relpath: str,
    auto_metrics: dict[str, Any],
    view_relpaths: dict[str, str],
    slice_montage_relpath: str,
    manifest_hint_path: str = "benchmarks/blueprint_bench/manifest_v1.json",
    input_image_relpaths: dict[str, str] | None = None,
) -> str:
    """Render an Antigravity-native Markdown review report with embedded PNG preview links."""
    mode_badge = "MULTI-PART ASSEMBLY" if is_assembly else "SINGLE PART"
    r6_flag = "" if is_assembly else " --r6-na"

    lines: list[str] = [
        f"# BlueprintBench-v1 人工核查报告 · `{slot_id}` ({mode_badge})",
        "",
        "> **规范**：`SYN-RFC-0077` · **`NEG-BP09` 人工签核前置审计** · `training_allowed=false`  ",
        "> 本文档为原生 Markdown 格式，可直接在 Antigravity / VS Code / GitHub 预览全部 6 视角渲染与切片条带。",
        "",
        "## 0. 资产指纹与产出路径",
        "",
        "| 字段 | 确定性指纹 / 相对路径 |",
        "| :--- | :--- |",
        f"| `slot_id` | `{slot_id}` |",
        f"| `mode` | `{mode_badge}` |",
        f"| `input_pack_sha256` | `{input_pack_sha256}` |",
        f"| `reference_mesh_sha256` | `{reference_mesh_sha256}` |",
        f"| `simhash64_2d` | `{simhash64_2d}` |",
        f"| `generated_glb` | `{glb_relpath}` |",
        "",
    ]

    if input_image_relpaths:
        lines.extend(
            [
                "## 1. Nano Banana 3 原始输入蓝图",
                "",
                "| " + " | ".join(input_image_relpaths.keys()) + " |",
                "| " + " | ".join(":---:" for _ in input_image_relpaths) + " |",
                "| " + " | ".join(f"![{k}]({p})" for k, p in input_image_relpaths.items()) + " |",
                "",
            ]
        )

    sec_offset = 1 if input_image_relpaths else 0
    row1 = ("front", "back", "left")
    row2 = ("right", "top", "iso")
    lines.extend(
        [
            f"## {1 + sec_offset}. 六视角 3D 产出预览 (Front / Back / Left / Right / Top / 3/4 Iso)",
            "",
            "| Front | Back | Left |",
            "| :---: | :---: | :---: |",
            "| "
            + " | ".join(f"![{v}]({view_relpaths[v]})" if v in view_relpaths else "—" for v in row1)
            + " |",
            "",
            "| Right | Top | 3/4 Iso |",
            "| :---: | :---: | :---: |",
            "| "
            + " | ".join(f"![{v}]({view_relpaths[v]})" if v in view_relpaths else "—" for v in row2)
            + " |",
            "",
            f"## {2 + sec_offset}. 关键横截面切片抽样条带",
            "",
            f"![Cross-section slice montage]({slice_montage_relpath})",
            "",
            f"## {3 + sec_offset}. 自动几何与拓扑预检指标",
            "",
            "| 指标 | 实测值 |",
            "| :--- | :--- |",
        ]
    )

    for k, v in auto_metrics.items():
        val_str = json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else str(v)
        lines.append(f"| `{k}` | `{val_str}` |")

    lines.extend(
        [
            "",
            f"## {4 + sec_offset}. 6 项人工核查 Rubric 签核清单 (`NEG-BP09`)",
            "",
        ]
    )
    for item_id, title_zh, desc_zh in RUBRIC_DESCRIPTIONS:
        lines.append(f"- [ ] **`{item_id}` · {title_zh}**：{desc_zh}")

    lines.extend(
        [
            "",
            f"## {5 + sec_offset}. 人工签收 / 驳回 CLI 命令",
            "",
            "```bash",
            "# 核查通过 → 锁定 SHA256/SimHash64 入库黄金测试集：",
            f"uv run synapse recon blueprint curate approve {slot_id} \\",
            f"  --manifest {manifest_hint_path} \\",
            "  --bundle-dir . \\",
            f"  --reviewer <your_name> --pass-all{r6_flag} \\",
            '  --notes "verified in review_dashboard.md"',
            "",
            "# 发现源图漂移/阶梯/粘连 → 驳回并标记重绘：",
            f"uv run synapse recon blueprint curate reject {slot_id} \\",
            f"  --manifest {manifest_hint_path} \\",
            "  --reviewer <your_name> --status needs_regen \\",
            '  --notes "<describe defect found in R1..R6>"',
            "```",
            "",
        ]
    )
    return "\n".join(lines)
